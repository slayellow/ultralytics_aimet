#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aimet_friendly import build_aimet_compatible_detection_model


class DetectTraceWrapper(nn.Module):
    """Return fixed detect logits tuple for AIMET prepare_model tracing."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    @staticmethod
    def _resolve_from(from_spec: Any, x: torch.Tensor, cached: list[torch.Tensor | None]) -> Any:
        if isinstance(from_spec, int):
            return x if from_spec == -1 else cached[from_spec]
        return [x if j == -1 else cached[j] for j in from_spec]

    def _forward_to_head_inputs(self, x: torch.Tensor) -> list[torch.Tensor]:
        cached: list[torch.Tensor | None] = []
        for m in self.model.model[:-1]:
            layer_input = x if m.f == -1 else self._resolve_from(m.f, x, cached)
            x = m(layer_input)
            cached.append(x if m.i in self.model.save else None)

        head = self.model.model[-1]
        if head.f == -1:
            return [x]
        head_inputs = self._resolve_from(head.f, x, cached)
        return head_inputs if isinstance(head_inputs, list) else [head_inputs]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feats = self._forward_to_head_inputs(x)
        head = self.model.model[-1]
        if not hasattr(head, "cv2") or not hasattr(head, "cv3"):
            raise RuntimeError(f"Unsupported detect head type for tracing: {type(head).__name__}")

        outputs: list[torch.Tensor] = []
        for i in range(min(len(feats), len(head.cv2), len(head.cv3))):
            p_box = head.cv2[i](feats[i])
            p_cls = head.cv3[i](feats[i])
            outputs.append(torch.cat((p_box, p_cls), 1).contiguous())
        return tuple(outputs)


# Example:
# python aimet/2_convert_validate_compare.py --weights runs/visdrone_pipeline/baseline_e10/weights/best.pt --data scripts/VisDrone_local.yaml --imgsz 640 --batch 16 --device 0
# python aimet/2_convert_validate_compare.py --weights runs/visdrone_pipeline/baseline_e10/weights/best.pt --data scripts/VisDrone_local.yaml --imgsz 640 --batch 8 --device cpu --sample-image /path/to/image.jpg
def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Convert YOLO model to AIMET-friendly structure and compare validation/inference outputs."
    )
    parser.add_argument("--weights", required=True, help="Path to trained YOLO .pt")
    parser.add_argument("--data", required=True, help="Dataset yaml for validation")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Validation batch size")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, 0, cuda:0")
    parser.add_argument("--sample-image", default="", help="Optional image path for single-image prediction compare")
    parser.add_argument("--conf", type=float, default=0.25, help="Prediction confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="Prediction IoU threshold")
    parser.add_argument("--project", default=str(root / "runs" / "aimet" / "convert_compare"), help="Output project")
    parser.add_argument("--name", default="aimet_friendly_compare", help="Run name")
    return parser.parse_args()


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _to_torch_device(device_str: str) -> torch.device:
    if device_str.isdigit():
        return torch.device(f"cuda:{device_str}")
    return torch.device(device_str)


def _extract_map50(metrics_obj: Any) -> float:
    if hasattr(metrics_obj, "box") and hasattr(metrics_obj.box, "map50"):
        return float(metrics_obj.box.map50)
    results_dict = getattr(metrics_obj, "results_dict", None)
    if isinstance(results_dict, dict) and "metrics/mAP50(B)" in results_dict:
        return float(results_dict["metrics/mAP50(B)"])
    if isinstance(metrics_obj, dict) and "metrics/mAP50(B)" in metrics_obj:
        return float(metrics_obj["metrics/mAP50(B)"])
    raise RuntimeError("Failed to extract mAP50 from validation results.")


def _compare_trace_outputs(base_model: nn.Module, compat_model: nn.Module, imgsz: int, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(0)
    x = torch.randn(1, 3, imgsz, imgsz, device=device)
    base_trace = DetectTraceWrapper(base_model).to(device).eval()
    compat_trace = DetectTraceWrapper(compat_model).to(device).eval()
    with torch.no_grad():
        out_base = base_trace(x)
        out_compat = compat_trace(x)

    details = []
    for i, (a, b) in enumerate(zip(out_base, out_compat)):
        diff = (a - b).abs()
        details.append(
            {
                "level": i,
                "shape": list(a.shape),
                "max_abs": float(diff.max().item()),
                "mean_abs": float(diff.mean().item()),
            }
        )
    return {
        "levels": details,
        "global_max_abs": max(d["max_abs"] for d in details) if details else 0.0,
        "global_mean_abs": sum(d["mean_abs"] for d in details) / max(len(details), 1),
    }


def _try_prepare_status(model: nn.Module, imgsz: int, device: torch.device) -> dict[str, Any]:
    status: dict[str, Any] = {
        "prepare_ok": False,
        "prepare_error": "",
        "validator_ok": None,
        "validator_error": "",
    }
    try:
        from aimet_torch.model_preparer import prepare_model
    except Exception as exc:
        status["prepare_error"] = f"aimet_torch.model_preparer import failed: {exc}"
        return status

    wrapped = DetectTraceWrapper(model).to(device).eval()
    dummy = torch.randn(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        _ = wrapped(dummy)

    try:
        prepared = prepare_model(wrapped)
        status["prepare_ok"] = True
    except Exception as exc:
        status["prepare_error"] = str(exc)
        return status

    validator_cls = None
    for mod_name in ("aimet_torch.model_validator.model_validator", "aimet_torch.model_validator"):
        try:
            mod = __import__(mod_name, fromlist=["ModelValidator"])
            validator_cls = getattr(mod, "ModelValidator", None)
            if validator_cls is not None:
                break
        except Exception:
            continue

    if validator_cls is None:
        status["validator_ok"] = None
        status["validator_error"] = "ModelValidator not available in this AIMET build"
        return status

    try:
        ok = validator_cls.validate_model(prepared, dummy)
        status["validator_ok"] = bool(ok)
    except TypeError:
        try:
            ok = validator_cls.validate_model(model=prepared, model_input=dummy)
            status["validator_ok"] = bool(ok)
        except Exception as exc:
            status["validator_ok"] = False
            status["validator_error"] = str(exc)
    except Exception as exc:
        status["validator_ok"] = False
        status["validator_error"] = str(exc)
    return status


def _save_friendly_checkpoint(model: nn.Module, out_path: Path, meta: dict[str, Any]) -> None:
    ckpt = {
        "model": deepcopy(model).half().cpu(),
        "ema": None,
        "train_args": meta,
    }
    torch.save(ckpt, out_path)


def _predict_summary(yolo: YOLO, image_path: str, imgsz: int, conf: float, iou: float, device: str) -> dict[str, Any]:
    results = yolo.predict(
        source=image_path,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        save=False,
        verbose=False,
        device=device,
    )
    r = results[0]
    num_boxes = int(len(r.boxes)) if r.boxes is not None else 0
    conf_mean = float(r.boxes.conf.mean().item()) if num_boxes > 0 else 0.0
    conf_max = float(r.boxes.conf.max().item()) if num_boxes > 0 else 0.0
    return {
        "num_boxes": num_boxes,
        "conf_mean": conf_mean,
        "conf_max": conf_max,
    }


def main() -> None:
    args = parse_args()
    selected_device = _auto_device() if args.device == "auto" else args.device
    device = _to_torch_device(selected_device)

    out_dir = Path(args.project).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading baseline model: {args.weights}")
    baseline_yolo = YOLO(args.weights)
    baseline_model = baseline_yolo.model.to(device).eval()

    print("Building AIMET-friendly model...")
    compat_model = build_aimet_compatible_detection_model(seed_model=baseline_model, verbose=False).to(device).eval()

    print("Comparing raw trace outputs (baseline vs friendly)...")
    raw_diff = _compare_trace_outputs(baseline_model, compat_model, args.imgsz, device)

    print("Running AIMET prepare_model checks...")
    baseline_prepare = _try_prepare_status(baseline_model, args.imgsz, device)
    friendly_prepare = _try_prepare_status(compat_model, args.imgsz, device)

    friendly_ckpt_path = out_dir / "aimet_friendly_model.pt"
    _save_friendly_checkpoint(
        compat_model,
        friendly_ckpt_path,
        meta={"task": "detect", "data": args.data, "imgsz": args.imgsz, "device": str(selected_device)},
    )
    print(f"Saved AIMET-friendly checkpoint: {friendly_ckpt_path}")

    print("Running validation compare...")
    val_kwargs = {
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": selected_device,
        "split": "val",
        "plots": False,
        "save_json": False,
        "save_txt": False,
    }
    baseline_metrics = baseline_yolo.val(**val_kwargs)
    friendly_yolo = YOLO(str(friendly_ckpt_path))
    friendly_metrics = friendly_yolo.val(**val_kwargs)

    baseline_map50 = _extract_map50(baseline_metrics)
    friendly_map50 = _extract_map50(friendly_metrics)

    inference_compare: dict[str, Any] = {}
    if args.sample_image:
        img_path = Path(args.sample_image).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"--sample-image not found: {img_path}")
        print(f"Running sample inference compare: {img_path}")
        base_pred = _predict_summary(baseline_yolo, str(img_path), args.imgsz, args.conf, args.iou, selected_device)
        friendly_pred = _predict_summary(friendly_yolo, str(img_path), args.imgsz, args.conf, args.iou, selected_device)
        inference_compare = {
            "image": str(img_path),
            "baseline": base_pred,
            "aimet_friendly": friendly_pred,
            "delta_num_boxes": friendly_pred["num_boxes"] - base_pred["num_boxes"],
            "delta_conf_mean": friendly_pred["conf_mean"] - base_pred["conf_mean"],
        }

    summary = {
        "weights": str(Path(args.weights).resolve()),
        "friendly_checkpoint": str(friendly_ckpt_path),
        "device": selected_device,
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "baseline_prepare": baseline_prepare,
        "friendly_prepare": friendly_prepare,
        "raw_trace_diff": raw_diff,
        "baseline_map50": baseline_map50,
        "aimet_friendly_map50": friendly_map50,
        "map50_delta": friendly_map50 - baseline_map50,
        "inference_compare": inference_compare,
    }

    summary_path = out_dir / "convert_compare_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nSummary")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
