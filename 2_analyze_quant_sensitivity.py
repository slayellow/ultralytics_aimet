#!/usr/bin/env python3
"""Analyze YOLO quantization sensitivity across QuantScheme × Bitwidth × DataType."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import csv
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.modules.head import Detect

from aimet_friendly import build_aimet_compatible_detection_model
from aimet_utils import build_calibration_loader, make_forward_pass_callback, resolve_device

from aimet_torch.model_preparer import prepare_model
from aimet_torch.batch_norm_fold import fold_all_batch_norms
from aimet_torch.cross_layer_equalization import equalize_model
from aimet_torch.common.defs import QuantScheme, QuantizationDataType
from aimet_torch.quantsim import QuantizationSimModel

# python 2_analyze_quant_sensitivity.py \
#   --weights runs/visdrone_pipeline/yolov8s_visdrone_e60/weights/best.pt \
#   --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0 \
#   --calib-max-images 64 --use-bn-folding \
#   --output-dir results/quant_sensitivity


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Analyze YOLO Quantization Sensitivity")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO .pt checkpoint")
    parser.add_argument("--data", type=str, default="scripts/VisDrone_local.yaml", help="Dataset yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=4, help="Validation batch size")
    parser.add_argument("--device", type=str, default="0", help="Device (cpu, 0, ...)")

    # Calibration
    parser.add_argument("--calib-split", type=str, default="train", help="Calibration data split")
    parser.add_argument("--calib-batch", type=int, default=4, help="Calibration batch size")
    parser.add_argument("--calib-max-images", type=int, default=64, help="Max calibration images")
    parser.add_argument("--calib-batches", type=int, default=0,
                        help="Max batches for compute_encodings (0=all)")

    # AIMET pre-processing
    parser.add_argument("--use-bn-folding", action="store_true", help="Apply Batch Norm Folding")
    parser.add_argument("--use-cle", action="store_true", help="Apply Cross Layer Equalization")

    # QuantSim
    parser.add_argument("--quant-config", type=str, default=None,
                        help="AIMET QuantSim config file or preset (e.g. htp_v73). None=default.")

    # Output
    parser.add_argument("--output-dir", type=str, default="results/quant_sensitivity",
                        help="Output directory for CSV and plots")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Detect-head inference wrapper for quantized FX graph
# ---------------------------------------------------------------------------
class QuantDetectWrapper(nn.Module):
    """Lightweight inference-only wrapper: FX graph → Detect head → detection output."""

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
# mAP50 evaluator (validator reuse)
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


def warmup_validator(data: str, imgsz: int, batch: int, device: str,
                     model: nn.Module) -> DetectionValidator:
    """Run one full validation pass to populate dataloader cache, return warm validator."""
    validator = DetectionValidator(args=_create_val_args(data, imgsz, batch, device))
    validator(model=model)  # first call: builds AutoBackend + dataloader + dataset cache
    return validator


def evaluate_map50(model: nn.Module, data: str, imgsz: int, batch: int,
                   device: str) -> float:
    """Run DetectionValidator on model and return mAP50 (fresh validator each call but fast)."""
    validator = DetectionValidator(args=_create_val_args(data, imgsz, batch, device))
    stats = validator(model=model)
    return float(stats["metrics/mAP50(B)"])


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def visualize_results(results: list[dict], fp32_map50: float, output_dir: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Visualization] matplotlib not installed — skipping plot.")
        return

    valid = [r for r in results if isinstance(r["map50"], (float, int))]
    if not valid:
        return

    groups: dict[str, dict[str, list]] = {}
    for r in valid:
        key = f"{r['scheme']}_{r['data_type']}"
        if key not in groups:
            groups[key] = {"bw": [], "map50": []}
        groups[key]["bw"].append(r["output_bw"])
        groups[key]["map50"].append(r["map50"])

    plt.figure(figsize=(10, 6))
    for key, data in groups.items():
        pairs = sorted(zip(data["bw"], data["map50"]))
        bw = [p[0] for p in pairs]
        val = [p[1] for p in pairs]
        plt.plot(bw, val, marker="o", label=key)

    plt.axhline(y=fp32_map50, color="r", linestyle="--", label=f"FP32 baseline ({fp32_map50:.4f})")
    plt.title("Quantization Sensitivity: mAP50 vs Output Bitwidth")
    plt.xlabel("Output Bitwidth")
    plt.ylabel("mAP50")
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sensitivity_map50.png"), dpi=150)
    plt.close()
    print(f"[Visualization] Plot saved to {output_dir}/sensitivity_map50.png")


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
        print("  ✓ Batch Norm Folding applied")
    if args.use_cle:
        equalize_model(prepared, input_shapes=(1, 3, args.imgsz, args.imgsz), dummy_input=dummy_input)
        print("  ✓ Cross Layer Equalization applied")

    # ── 3. Calibration Loader ─────────────────────────────────────────────
    print("\n>> Building calibration loader...")
    calib_loader, calib_images = build_calibration_loader(
        data_yaml=args.data,
        split=args.calib_split,
        imgsz=args.imgsz,
        batch_size=args.calib_batch,
        max_images=args.calib_max_images,
    )
    forward_pass_cb = make_forward_pass_callback(
        calib_loader, device, max_batches=args.calib_batches
    )
    print(f"  Calibration images: {len(calib_images)}")

    # ── 4. Sensitivity Analysis Loop ──────────────────────────────────────
    print("\n>> Starting Sensitivity Analysis...")

    schemes = [
        QuantScheme.min_max,
        QuantScheme.post_training_tf_enhanced,
    ]
    output_bws = [4, 8, 16]
    param_bws = [4, 8, 16]
    data_types = [QuantizationDataType.int, QuantizationDataType.float]

    analysis_results: list[dict[str, Any]] = []

    for scheme in schemes:
        for obw in output_bws:
            for pbw in param_bws:
                for dt in data_types:
                    # Skip invalid combinations
                    if dt == QuantizationDataType.float:
                        if obw not in (16,) or pbw not in (16,):
                            continue
                    if dt == QuantizationDataType.int:
                        if obw not in (4, 8, 16) or pbw not in (4, 8, 16):
                            continue

                    label = f"{scheme.name}|{dt.name}|W{pbw}A{obw}"
                    try:
                        sim = QuantizationSimModel(
                            model=deepcopy(prepared),
                            dummy_input=dummy_input,
                            quant_scheme=scheme,
                            default_output_bw=obw,
                            default_param_bw=pbw,
                            in_place=False,
                            config_file=args.quant_config,
                            default_data_type=dt,
                        )

                        sim.compute_encodings(
                            forward_pass_callback=forward_pass_cb,
                            forward_pass_callback_args=None,
                        )

                        # Wrap quantized graph for detection evaluation
                        quant_wrapper = QuantDetectWrapper(
                            graph_model=sim.model,
                            detect_head=base_model.model[-1],
                            base_model=base_model,
                        ).to(device).eval()

                        map50 = evaluate_map50(quant_wrapper, args.data, args.imgsz,
                                                args.batch, device_str)

                        analysis_results.append({
                            "scheme": scheme.name,
                            "output_bw": obw,
                            "param_bw": pbw,
                            "data_type": dt.name,
                            "map50": map50,
                        })
                        print(f"  [{label}] mAP50: {map50:.6f}")

                        del sim, quant_wrapper
                        torch.cuda.empty_cache()

                    except Exception as e:
                        analysis_results.append({
                            "scheme": scheme.name,
                            "output_bw": obw,
                            "param_bw": pbw,
                            "data_type": dt.name,
                            "map50": "Failed",
                        })
                        print(f"  [{label}] FAILED: {e}")

    # ── 5. Summary Table ──────────────────────────────────────────────────
    valid_results = [r for r in analysis_results if isinstance(r["map50"], (float, int))]
    failed_results = [r for r in analysis_results if not isinstance(r["map50"], (float, int))]
    valid_results.sort(key=lambda x: (x["output_bw"], x["param_bw"]), reverse=True)

    print(f"\n{'=' * 100}")
    print("   [Quantization Sensitivity Summary]")
    print(f"{'=' * 100}")
    print(f"{'Data Type':<12} | {'Scheme':<30} | {'Output BW':<10} | {'Param BW':<10} | {'mAP50':<10}")
    print("-" * 100)
    print(f"{'Float32':<12} | {'None':<30} | {'32':<10} | {'32':<10} | {fp32_map50:<10.6f}")

    for r in valid_results:
        print(f"{r['data_type']:<12} | {r['scheme']:<30} | {r['output_bw']:<10} | {r['param_bw']:<10} | {r['map50']:<10.6f}")

    if failed_results:
        print("-" * 100)
        print("Failed Configurations:")
        for r in failed_results:
            print(f"{r['data_type']:<12} | {r['scheme']:<30} | {r['output_bw']:<10} | {r['param_bw']:<10} | {'Failed':<10}")
    print("=" * 100)

    # ── 6. Save CSV ───────────────────────────────────────────────────────
    csv_path = os.path.join(args.output_dir, "sensitivity_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scheme", "output_bw", "param_bw", "data_type", "map50"])
        writer.writeheader()
        # FP32 row
        writer.writerow({"scheme": "None", "output_bw": 32, "param_bw": 32, "data_type": "float32", "map50": fp32_map50})
        for r in analysis_results:
            writer.writerow(r)
    print(f"\nCSV saved: {csv_path}")

    # ── 7. Visualize ──────────────────────────────────────────────────────
    visualize_results(analysis_results, fp32_map50, args.output_dir)

    # ── 8. Print Module Names ─────────────────────────────────────────────
    print(f"\n{'Module Name':<50} | {'Type':<25} | {'Params':>10}")
    print("=" * 90)
    for name, module in base_model.named_modules():
        if len(list(module.children())) == 0:
            n_params = sum(p.numel() for p in module.parameters())
            print(f"{name:<50} | {module.__class__.__name__:<25} | {n_params:>10,}")
    print("=" * 90)


if __name__ == "__main__":
    main()
