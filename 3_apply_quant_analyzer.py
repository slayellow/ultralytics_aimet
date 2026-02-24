#!/usr/bin/env python3
"""Per-layer quantization sensitivity analysis using AIMET QuantAnalyzer for YOLO."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.modules.head import Detect

from aimet_friendly import build_aimet_compatible_detection_model
from aimet_utils import build_calibration_loader, resolve_device

from aimet_torch.model_preparer import prepare_model
from aimet_torch.batch_norm_fold import fold_all_batch_norms
from aimet_torch.cross_layer_equalization import equalize_model
from aimet_torch.common.defs import QuantScheme, CallbackFunc
from aimet_torch.quant_analyzer import QuantAnalyzer
from aimet_torch.quantsim import QuantizationSimModel

# python 3_apply_quant_analyzer.py \
#   --weights runs/visdrone_pipeline/yolov8s_visdrone_e60/weights/best.pt \
#   --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0 \
#   --scheme post_training_tf_enhanced --param-bw 8 --output-bw 8 \
#   --calib-max-images 64 --output-dir results/quant_analyzer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="YOLO Per-Layer Quantization Analysis (QuantAnalyzer)")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO .pt checkpoint")
    parser.add_argument("--data", type=str, default="scripts/VisDrone_local.yaml", help="Dataset yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=4, help="Validation batch size")
    parser.add_argument("--device", type=str, default="0", help="Device (cpu, 0, ...)")

    # Quantization config
    parser.add_argument("--scheme", type=str, default="post_training_tf_enhanced",
                        choices=["min_max", "post_training_tf_enhanced"],
                        help="Quantization scheme")
    parser.add_argument("--param-bw", type=int, default=8, help="Parameter (weight) bitwidth")
    parser.add_argument("--output-bw", type=int, default=8, help="Output (activation) bitwidth")
    parser.add_argument("--quant-config", type=str, default=None,
                        help="AIMET QuantSim config file or preset (e.g. htp_v73). None=default.")

    # Calibration
    parser.add_argument("--calib-split", type=str, default="train", help="Calibration data split")
    parser.add_argument("--calib-batch", type=int, default=4, help="Calibration batch size")
    parser.add_argument("--calib-max-images", type=int, default=64, help="Max calibration images")

    # AIMET pre-processing (applied before QuantAnalyzer)
    parser.add_argument("--use-bn-folding", action="store_true", help="Apply Batch Norm Folding before analysis")
    parser.add_argument("--use-cle", action="store_true", help="Apply Cross Layer Equalization before analysis")

    # Output
    parser.add_argument("--output-dir", type=str, default="results/quant_analyzer",
                        help="Output directory for QuantAnalyzer results")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Unlabeled DataLoader wrapper for MSE analysis
# ---------------------------------------------------------------------------
class UnlabeledDataset(Dataset):
    """Wraps a dataset that returns (tensor, label) to yield only tensor."""

    def __init__(self, base_dataset: Dataset):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> torch.Tensor:
        item = self.base_dataset[index]
        if isinstance(item, (tuple, list)):
            return item[0]
        return item


# ---------------------------------------------------------------------------
# Detect-head inference wrapper (reused from 2_analyze_quant_sensitivity.py)
# ---------------------------------------------------------------------------
class QuantDetectWrapper(nn.Module):
    """Inference-only wrapper: FX graph model → Detect head → detection output."""

    def __init__(self, graph_model: nn.Module, detect_head: Detect, base_model: nn.Module):
        super().__init__()
        self.graph_model = graph_model
        self.detect_head = detect_head
        self.nc = int(detect_head.nc)
        self.reg_max = int(detect_head.reg_max)
        self.box_ch = self.reg_max * 4
        self.names = dict(getattr(base_model, "names", {i: str(i) for i in range(self.nc)}))
        self.stride = detect_head.stride.clone().detach()
        self.yaml = dict(getattr(base_model, "yaml", {"channels": 3}))
        self.end2end = False
        self.args = get_cfg(overrides={"task": "detect"})
        self._inference_expects_dict: bool | None = None

    def fuse(self, verbose: bool = True):
        _ = verbose
        return self

    @staticmethod
    def _to_feats(raw_outs: Any) -> list[torch.Tensor]:
        return [raw_outs] if isinstance(raw_outs, torch.Tensor) else list(raw_outs)

    def _to_pred_dict(self, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        bs = feats[0].shape[0]
        boxes = torch.cat([f[:, :self.box_ch].reshape(bs, self.box_ch, -1) for f in feats], dim=-1)
        scores = torch.cat([f[:, self.box_ch:].reshape(bs, self.nc, -1) for f in feats], dim=-1)
        return {"boxes": boxes, "scores": scores, "feats": feats}

    def _run_inference(self, feats: list[torch.Tensor]) -> torch.Tensor:
        if self._inference_expects_dict is None:
            pred_dict = self._to_pred_dict(feats)
            try:
                out = self.detect_head._inference(pred_dict)
                self._inference_expects_dict = True
                return out
            except Exception:
                out = self.detect_head._inference(feats)
                self._inference_expects_dict = False
                return out
        if self._inference_expects_dict:
            return self.detect_head._inference(self._to_pred_dict(feats))
        return self.detect_head._inference(feats)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        _ = args, kwargs
        raw = self.graph_model(x)
        feats = self._to_feats(raw)
        return self._run_inference(feats)


# ---------------------------------------------------------------------------
# mAP50 evaluator
# ---------------------------------------------------------------------------
def _create_val_args(data: str, imgsz: int, batch: int, device: str) -> dict[str, Any]:
    return {
        "model": "yolo11n.pt",
        "data": data,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "task": "detect",
        "split": "val",
        "plots": False,
        "save_json": False,
        "save_txt": False,
    }


def evaluate_map50(model: nn.Module, data: str, imgsz: int, batch: int,
                   device: str) -> float:
    """Run DetectionValidator and return mAP50."""
    validator = DetectionValidator(args=_create_val_args(data, imgsz, batch, device))
    stats = validator(model=model)
    return float(stats["metrics/mAP50(B)"])


# ---------------------------------------------------------------------------
# Export quantization config (from SR script pattern)
# ---------------------------------------------------------------------------
def export_quant_config(sim: QuantizationSimModel, output_dir: str):
    """Export per-layer quantizer placement info as JSON and text."""
    config_list = []
    txt_lines = []

    for name, module in sim.model.named_modules():
        if name == "":
            continue

        layer_info: dict[str, Any] = {"name": name, "module_type": type(module).__name__}
        has_quantizer = False

        # param_quantizers
        if hasattr(module, "param_quantizers") and module.param_quantizers:
            param_q = {}
            for k, v in module.param_quantizers.items():
                param_q[k] = str(v) if v is not None else "None"
            layer_info["param_quantizers"] = param_q
            has_quantizer = True
        else:
            layer_info["param_quantizers"] = "None"

        # input_quantizers
        if hasattr(module, "input_quantizers") and module.input_quantizers:
            input_q = {}
            for i, v in enumerate(module.input_quantizers):
                input_q[str(i)] = str(v) if v is not None else "None"
            layer_info["input_quantizers"] = input_q
            has_quantizer = True
        else:
            layer_info["input_quantizers"] = "None"

        # output_quantizers
        if hasattr(module, "output_quantizers") and module.output_quantizers:
            output_q = {}
            for i, v in enumerate(module.output_quantizers):
                output_q[str(i)] = str(v) if v is not None else "None"
            layer_info["output_quantizers"] = output_q
            has_quantizer = True
        else:
            layer_info["output_quantizers"] = "None"

        if has_quantizer or "Quantized" in type(module).__name__:
            config_list.append(layer_info)

            txt_lines.append(f"Layer: {name} ({type(module).__name__})")
            for section in ("param_quantizers", "input_quantizers", "output_quantizers"):
                val = layer_info[section]
                if isinstance(val, dict):
                    txt_lines.append(f"  ({section}):")
                    for k, v in val.items():
                        txt_lines.append(f"    ({k}): {v}")
                else:
                    txt_lines.append(f"  ({section}): {val}")
            txt_lines.append("-" * 50)

    json_path = os.path.join(output_dir, "quant_layer_config.json")
    with open(json_path, "w") as f:
        json.dump(config_list, f, indent=2)

    txt_path = os.path.join(output_dir, "quant_layer_config.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(txt_lines))

    print(f"  Quantization config exported ({len(config_list)} quantized layers)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = get_args()
    device = resolve_device(args.device)
    device_str = str(device)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Using device: {device}")

    # ── 1. FP32 Baseline ──────────────────────────────────────────────────
    print(f"\nLoading model: {args.weights}")
    yolo_model = YOLO(args.weights)

    print(f"\n>> FP32 Baseline Evaluation ({args.data}, imgsz={args.imgsz})...")
    metrics = yolo_model.val(
        data=args.data, imgsz=args.imgsz, batch=args.batch,
        device=args.device, split="val", plots=False,
        save_json=False, save_txt=False,
    )
    if hasattr(metrics, "box") and hasattr(metrics.box, "map50"):
        fp32_map50 = float(metrics.box.map50)
    else:
        fp32_map50 = float(metrics.results_dict["metrics/mAP50(B)"])
    print(f"\n  FP32 Baseline mAP50 = {fp32_map50:.6f}")

    # ── 2. AIMET Model Preparation ────────────────────────────────────────
    print("\n>> Preparing AIMET-compatible model...")
    base_model = yolo_model.model.to(device).eval()
    seed_model = YOLO(args.weights).model
    compat_model = build_aimet_compatible_detection_model(seed_model=seed_model, verbose=False).to(device).eval()
    trace_wrapper = compat_model.to_aimet_trace_wrapper().eval()
    prepared = prepare_model(trace_wrapper).to(device).eval()

    dummy_input = torch.randn(1, 3, args.imgsz, args.imgsz).to(device)

    if args.use_bn_folding:
        fold_all_batch_norms(prepared, input_shapes=(1, 3, args.imgsz, args.imgsz), dummy_input=dummy_input)
        print("  BN Folding applied")
    if args.use_cle:
        equalize_model(prepared, input_shapes=(1, 3, args.imgsz, args.imgsz), dummy_input=dummy_input)
        print("  Cross Layer Equalization applied")

    # ── 3. Calibration Loader ─────────────────────────────────────────────
    print("\n>> Building calibration loader...")
    calib_loader, calib_images = build_calibration_loader(
        data_yaml=args.data,
        split=args.calib_split,
        imgsz=args.imgsz,
        batch_size=args.calib_batch,
        max_images=args.calib_max_images,
    )
    print(f"  Calibration images: {len(calib_images)}")

    # Unlabeled loader for MSE analysis (yields tensors only, no labels)
    unlabeled_dataset = UnlabeledDataset(calib_loader.dataset)
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=args.calib_batch,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    # ── 4. Export Default Quant Config ────────────────────────────────────
    print("\n>> Exporting default quantization config...")
    quant_scheme = getattr(QuantScheme, args.scheme)
    sim_for_config = QuantizationSimModel(
        deepcopy(prepared), dummy_input=dummy_input,
        quant_scheme=quant_scheme,
        default_param_bw=args.param_bw,
        default_output_bw=args.output_bw,
        config_file=args.quant_config,
    )
    export_quant_config(sim_for_config, args.output_dir)
    del sim_for_config
    torch.cuda.empty_cache()

    # ── 5. Define Callbacks ───────────────────────────────────────────────
    # forward_pass_callback: called as func(model, calib_loader) for calibration
    def _forward_pass_fn(model: nn.Module, loader: DataLoader):
        model.eval()
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(loader):
                images = images.to(device)
                model(images)

    forward_pass_cb = CallbackFunc(_forward_pass_fn, calib_loader)

    # eval_callback: called as func(model, args) → returns scalar float (mAP50)
    # QuantAnalyzer passes the FX graph model (or sim.model) directly.
    # We wrap it with QuantDetectWrapper to connect to Detect head for mAP50.
    def _eval_fn(model: nn.Module, _unused_args):
        wrapper = QuantDetectWrapper(
            graph_model=model,
            detect_head=base_model.model[-1],
            base_model=base_model,
        ).to(device).eval()
        score = evaluate_map50(wrapper, args.data, args.imgsz, args.batch, device_str)
        del wrapper
        return score

    eval_cb = CallbackFunc(_eval_fn, None)

    # ── 6. Run QuantAnalyzer ──────────────────────────────────────────────
    print(f"\n>> Initializing QuantAnalyzer...")
    print(f"   Scheme: {args.scheme}, Param BW: {args.param_bw}, Output BW: {args.output_bw}")

    analyzer = QuantAnalyzer(
        model=prepared,
        dummy_input=dummy_input,
        forward_pass_callback=forward_pass_cb,
        eval_callback=eval_cb,
    )

    # Enable per-layer MSE loss analysis
    num_mse_batches = len(unlabeled_loader)
    print(f"   Enabling per-layer MSE loss analysis ({num_mse_batches} batches)")
    analyzer.enable_per_layer_mse_loss(unlabeled_loader, num_batches=num_mse_batches)

    print(f"\n>> Running QuantAnalyzer.analyze()...")
    print(f"   Results will be saved to: {os.path.abspath(args.output_dir)}")
    print("   This performs:")
    print("     1) Model sensitivity to weight/activation quantization")
    print("     2) Per-layer analysis (enable each quant wrapper)")
    print("     3) Per-layer analysis (disable each quant wrapper)")
    print("     4) Per-layer encoding min-max ranges")
    if args.scheme == "post_training_tf_enhanced":
        print("     5) Per-layer statistics histogram (PDF)")
    print("     6) Per-layer MSE loss")
    print()

    analyzer.analyze(
        quant_scheme=quant_scheme,
        default_param_bw=args.param_bw,
        default_output_bw=args.output_bw,
        config_file=args.quant_config,
        results_dir=args.output_dir,
    )

    print(f"\n{'=' * 70}")
    print(f"  QuantAnalyzer complete!")
    print(f"  FP32 Baseline mAP50 = {fp32_map50:.6f}")
    print(f"  Results: {os.path.abspath(args.output_dir)}")
    print(f"{'=' * 70}")

    # ── 7. Print Module Names ─────────────────────────────────────────────
    print(f"\n{'Module Name':<50} | {'Type':<25} | {'Params':>10}")
    print("=" * 90)
    for name, module in base_model.named_modules():
        if len(list(module.children())) == 0:
            n_params = sum(p.numel() for p in module.parameters())
            print(f"{name:<50} | {module.__class__.__name__:<25} | {n_params:>10,}")
    print("=" * 90)


if __name__ == "__main__":
    main()
