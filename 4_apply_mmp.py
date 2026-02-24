#!/usr/bin/env python3
"""Manual Mixed Precision (MMP) for YOLO – per-layer bitwidth override."""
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
from aimet_torch.common.defs import QuantScheme
from aimet_torch.quantsim import QuantizationSimModel

# ── Example 1: Baseline only (no MMP, no export) ──
# python 4_apply_mmp.py \
#   --weights runs/visdrone_pipeline/yolov8s_visdrone_e60/weights/best.pt \
#   --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0 \
#   --scheme post_training_tf_enhanced --param-bw 8 --output-bw 8 \
#   --calib-max-images 64 --output-dir results/mmp
#
# ── Example 2: MMP JSON + Export (encoding files) ──
# python 4_apply_mmp.py \
#   --weights runs/visdrone_pipeline/yolov8s_visdrone_e60/weights/best.pt \
#   --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0 \
#   --scheme post_training_tf_enhanced --param-bw 8 --output-bw 8 \
#   --mmp-config configs/mmp_yolo.json \
#   --calib-max-images 64 --export --output-dir results/mmp


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="YOLO Manual Mixed Precision (MMP)")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO .pt checkpoint")
    parser.add_argument("--data", type=str, default="scripts/VisDrone_local.yaml", help="Dataset yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=4, help="Validation batch size")
    parser.add_argument("--device", type=str, default="0", help="Device (cpu, 0, ...)")

    # Quantization defaults
    parser.add_argument("--scheme", type=str, default="post_training_tf_enhanced",
                        choices=["min_max", "post_training_tf_enhanced"],
                        help="Quantization scheme")
    parser.add_argument("--param-bw", type=int, default=8, help="Default parameter (weight) bitwidth")
    parser.add_argument("--output-bw", type=int, default=8, help="Default output (activation) bitwidth")
    parser.add_argument("--quant-config", type=str, default=None,
                        help="AIMET QuantSim config preset (e.g. htp_v73). None=default.")

    # MMP
    parser.add_argument("--mmp-config", type=str, default=None,
                        help="Path to MMP JSON config file. None=skip MMP, only run baseline quant.")

    # Calibration
    parser.add_argument("--calib-split", type=str, default="train", help="Calibration data split")
    parser.add_argument("--calib-batch", type=int, default=4, help="Calibration batch size")
    parser.add_argument("--calib-max-images", type=int, default=64, help="Max calibration images")
    parser.add_argument("--calib-batches", type=int, default=0,
                        help="Max batches for compute_encodings (0=all)")

    # AIMET pre-processing
    parser.add_argument("--use-bn-folding", action="store_true", help="Apply Batch Norm Folding")
    parser.add_argument("--use-cle", action="store_true", help="Apply Cross Layer Equalization")

    # Export
    parser.add_argument("--export", action="store_true", help="Export quantized model (ONNX + encodings)")
    parser.add_argument("--export-prefix", type=str, default="mmp_model", help="Export filename prefix")

    # Output
    parser.add_argument("--output-dir", type=str, default="results/mmp",
                        help="Output directory for results")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Detect-head inference wrapper (same as script 2/3)
# ---------------------------------------------------------------------------
class QuantDetectWrapper(nn.Module):
    """Inference-only wrapper: FX graph → Detect head → detection output."""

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
# MMP JSON application
# ---------------------------------------------------------------------------
def apply_mmp_from_json(sim: QuantizationSimModel, config_path: str) -> int:
    """
    Apply Manual Mixed Precision settings from a JSON config.

    JSON format:
    {
        "layers": {
            "model.model.0.conv": {"input_bw": 8, "output_bw": 8, "param_bw": 8},
            "model.model.2.cv1.conv": {"output_bw": 4, "param_bw": 4}
        }
    }

    Returns the number of layers successfully modified.
    """
    if not config_path or not os.path.exists(config_path):
        print(f"  [MMP] Config not found: {config_path}")
        return 0

    print(f"\n  [MMP] Loading config: {config_path}")
    with open(config_path, "r") as f:
        mmp_config = json.load(f)

    layers_config = mmp_config.get("layers", {})
    applied = 0

    for layer_name, settings in layers_config.items():
        # Traverse nested attribute path (e.g. "model.model.2.cv1.conv")
        module = None
        try:
            parts = layer_name.split(".")
            module = sim.model
            for part in parts:
                if part.isdigit():
                    module = module[int(part)]
                else:
                    module = getattr(module, part)
        except (AttributeError, IndexError, TypeError):
            print(f"  [MMP] WARNING: module '{layer_name}' not found — skipped")
            continue

        changes: list[str] = []

        # Output bitwidth
        if "output_bw" in settings:
            bw = settings["output_bw"]
            if hasattr(module, "output_quantizers") and module.output_quantizers:
                for i, q in enumerate(module.output_quantizers):
                    if q is not None:
                        q.bitwidth = bw
                        changes.append(f"output[{i}]={bw}")

        # Input bitwidth
        if "input_bw" in settings:
            bw = settings["input_bw"]
            if hasattr(module, "input_quantizers") and module.input_quantizers:
                for i, q in enumerate(module.input_quantizers):
                    if q is not None:
                        q.bitwidth = bw
                        changes.append(f"input[{i}]={bw}")

        # Param bitwidth (weight & bias)
        if "param_bw" in settings:
            bw = settings["param_bw"]
            if hasattr(module, "param_quantizers") and module.param_quantizers:
                for key in ("weight", "bias"):
                    if key in module.param_quantizers and module.param_quantizers[key] is not None:
                        module.param_quantizers[key].bitwidth = bw
                        changes.append(f"param.{key}={bw}")

        if changes:
            applied += 1
            print(f"  [MMP] {layer_name}: {', '.join(changes)}")
        else:
            print(f"  [MMP] {layer_name}: no quantizers found (leaf module may not be wrapped)")

    print(f"  [MMP] Applied to {applied}/{len(layers_config)} layers\n")
    return applied


# ---------------------------------------------------------------------------
# Print quantizer summary for sim model
# ---------------------------------------------------------------------------
def print_quantizer_summary(sim: QuantizationSimModel, output_path: str | None = None):
    """Print per-layer quantizer bitwidth info and optionally save to file."""
    lines: list[str] = []
    header = f"{'Module Name':<60} | {'Type':<22} | {'Input BW':<10} | {'Output BW':<10} | {'Param BW':<10}"
    sep = "-" * len(header)
    lines.append(sep)
    lines.append(header)
    lines.append(sep)

    for name, module in sim.model.named_modules():
        if not name:
            continue

        has_quantizer = False
        input_bw = "-"
        output_bw = "-"
        param_bw = "-"

        if hasattr(module, "input_quantizers") and module.input_quantizers:
            bws = [str(q.bitwidth) if q is not None else "-" for q in module.input_quantizers]
            input_bw = "/".join(bws)
            has_quantizer = True

        if hasattr(module, "output_quantizers") and module.output_quantizers:
            bws = [str(q.bitwidth) if q is not None else "-" for q in module.output_quantizers]
            output_bw = "/".join(bws)
            has_quantizer = True

        if hasattr(module, "param_quantizers") and module.param_quantizers:
            bws = []
            for key in ("weight", "bias"):
                if key in module.param_quantizers and module.param_quantizers[key] is not None:
                    bws.append(f"{key[0]}:{module.param_quantizers[key].bitwidth}")
            if bws:
                param_bw = " ".join(bws)
                has_quantizer = True

        if has_quantizer:
            lines.append(f"{name:<60} | {type(module).__name__:<22} | {input_bw:<10} | {output_bw:<10} | {param_bw:<10}")

    lines.append(sep)
    text = "\n".join(lines)
    print(text)

    if output_path:
        with open(output_path, "w") as f:
            f.write(text)
        print(f"\n  Quantizer summary saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = get_args()
    device = resolve_device(args.device)
    device_str = str(device)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Using device: {device}")

    # =====================================================================
    # [Step 1] FP32 Baseline
    # =====================================================================
    print(f"\nLoading model: {args.weights}")
    yolo_model = YOLO(args.weights)

    print(f"\n{'='*60}")
    print(f" [Step 1] FP32 Baseline Evaluation")
    print(f"{'='*60}")
    metrics = yolo_model.val(
        data=args.data, imgsz=args.imgsz, batch=args.batch,
        device=args.device, split="val", plots=False,
        save_json=False, save_txt=False,
    )
    if hasattr(metrics, "box") and hasattr(metrics.box, "map50"):
        fp32_map50 = float(metrics.box.map50)
    else:
        fp32_map50 = float(metrics.results_dict["metrics/mAP50(B)"])
    print(f"\n  FP32 mAP50 = {fp32_map50:.6f}")

    # =====================================================================
    # [Step 2] AIMET Model Preparation
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 2] AIMET Model Preparation")
    print(f"{'='*60}")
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

    # =====================================================================
    # [Step 3] Calibration Loader
    # =====================================================================
    print(f"\n>> Building calibration loader...")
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

    # =====================================================================
    # [Step 4] QuantizationSimModel (Baseline)
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 3] Baseline Quantized Model (W{args.param_bw}A{args.output_bw})")
    print(f"{'='*60}")
    quant_scheme = getattr(QuantScheme, args.scheme)

    sim = QuantizationSimModel(
        model=deepcopy(prepared),
        dummy_input=dummy_input,
        quant_scheme=quant_scheme,
        default_output_bw=args.output_bw,
        default_param_bw=args.param_bw,
        config_file=args.quant_config,
    )

    # Compute encodings (1st calibration)
    print(f"  Computing encodings (scheme={args.scheme})...")
    sim.compute_encodings(forward_pass_callback=forward_pass_cb, forward_pass_callback_args=None)

    # Evaluate baseline quantized model
    print(f"  Evaluating baseline W{args.param_bw}A{args.output_bw}...")
    quant_wrapper = QuantDetectWrapper(
        graph_model=sim.model,
        detect_head=base_model.model[-1],
        base_model=base_model,
    ).to(device).eval()

    base_map50 = evaluate_map50(quant_wrapper, args.data, args.imgsz, args.batch, device_str)
    print(f"\n  Baseline W{args.param_bw}A{args.output_bw} mAP50 = {base_map50:.6f}")
    print(f"  Drop from FP32: {base_map50 - fp32_map50:+.6f}")
    del quant_wrapper

    # Print quantizer layout before MMP
    print(f"\n>> Quantizer layout (before MMP):")
    print_quantizer_summary(sim, os.path.join(args.output_dir, "quantizer_summary_before_mmp.txt"))

    # =====================================================================
    # [Step 5] Apply MMP (if config provided)
    # =====================================================================
    mmp_map50 = None
    if args.mmp_config:
        print(f"\n{'='*60}")
        print(f" [Step 4] Apply Manual Mixed Precision (MMP)")
        print(f"{'='*60}")

        n_applied = apply_mmp_from_json(sim, args.mmp_config)

        if n_applied > 0:
            # Re-compute encodings (2nd calibration) for MMP-modified layers
            print("  Re-computing encodings (MMP applied)...")
            sim.compute_encodings(forward_pass_callback=forward_pass_cb, forward_pass_callback_args=None)

            # Evaluate MMP model
            print(f"  Evaluating MMP model...")
            quant_wrapper = QuantDetectWrapper(
                graph_model=sim.model,
                detect_head=base_model.model[-1],
                base_model=base_model,
            ).to(device).eval()

            mmp_map50 = evaluate_map50(quant_wrapper, args.data, args.imgsz, args.batch, device_str)
            print(f"\n  MMP mAP50 = {mmp_map50:.6f}")
            print(f"  Improvement from baseline: {mmp_map50 - base_map50:+.6f}")
            print(f"  Drop from FP32: {mmp_map50 - fp32_map50:+.6f}")
            del quant_wrapper

            # Print quantizer layout after MMP
            print(f"\n>> Quantizer layout (after MMP):")
            print_quantizer_summary(sim, os.path.join(args.output_dir, "quantizer_summary_after_mmp.txt"))
        else:
            print("  No layers were modified. Skipping re-evaluation.")
    else:
        print(f"\n  [Info] No --mmp-config provided. Only baseline quantization evaluated.")

    # =====================================================================
    # [Step 6] Export (optional)
    # =====================================================================
    if args.export:
        print(f"\n{'='*60}")
        print(f" [Step 5] Exporting Quantized Model")
        print(f"{'='*60}")
        export_dir = os.path.join(args.output_dir, "export")
        os.makedirs(export_dir, exist_ok=True)

        # Disable torch.save of FX graph model (pickle fails on FX modules).
        # Only export ONNX + encoding files.
        import aimet_torch._base.quantsim as _qs_base
        _orig_flag = _qs_base._SAVE_TORCH_MODEL_DURING_EXPORT
        _qs_base._SAVE_TORCH_MODEL_DURING_EXPORT = False
        try:
            sim.export(path=export_dir, filename_prefix=args.export_prefix, dummy_input=dummy_input.cpu())
        finally:
            _qs_base._SAVE_TORCH_MODEL_DURING_EXPORT = _orig_flag
        print(f"  Exported to: {export_dir}/")
        # List exported files
        for f in sorted(os.listdir(export_dir)):
            fpath = os.path.join(export_dir, f)
            size_kb = os.path.getsize(fpath) / 1024
            print(f"    {f} ({size_kb:.1f} KB)")

    # =====================================================================
    # Final Summary
    # =====================================================================
    print(f"\n{'#'*60}")
    print(f"                   FINAL SUMMARY")
    print(f"{'#'*60}")
    print(f"  1. FP32 mAP50                 : {fp32_map50:.6f}")
    print(f"  2. Baseline W{args.param_bw}A{args.output_bw} mAP50       : {base_map50:.6f}  ({base_map50 - fp32_map50:+.6f})")
    if mmp_map50 is not None:
        print(f"  3. MMP W{args.param_bw}A{args.output_bw} mAP50          : {mmp_map50:.6f}  ({mmp_map50 - fp32_map50:+.6f})")
        print(f"  ────────────────────────────────────────────────")
        print(f"  Recovery via MMP              : {mmp_map50 - base_map50:+.6f}")
    print(f"{'#'*60}")

    # Save summary JSON
    summary = {
        "weights": args.weights,
        "scheme": args.scheme,
        "default_param_bw": args.param_bw,
        "default_output_bw": args.output_bw,
        "mmp_config": args.mmp_config,
        "fp32_map50": fp32_map50,
        "baseline_map50": base_map50,
        "mmp_map50": mmp_map50,
        "recovery": (mmp_map50 - base_map50) if mmp_map50 is not None else None,
    }
    summary_path = os.path.join(args.output_dir, "mmp_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved: {summary_path}")

    # ── Print all module names for reference ──────────────────────────────
    print(f"\n{'='*90}")
    print(f" QuantSim Module Names (for MMP JSON config reference)")
    print(f"{'='*90}")
    print(f"{'Module Name':<60} | {'Type':<25}")
    print("-" * 90)
    for name, module in sim.model.named_modules():
        if name and len(list(module.children())) == 0:
            print(f"{name:<60} | {type(module).__name__:<25}")
    print("=" * 90)


if __name__ == "__main__":
    main()
