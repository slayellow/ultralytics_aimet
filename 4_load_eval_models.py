#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect import DetectionValidator

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aimet_friendly import build_aimet_compatible_detection_model
from aimet_utils import resolve_device


# Example:
# python aimet/4_load_eval_models.py --prune-summary runs/aimet/prune_finetune/yolo11n_visdrone_prune50/prune_finetune_summary.json --data scripts/VisDrone_local.yaml --device 0 --batch 16
# python aimet/4_load_eval_models.py --prune-summary runs/aimet/prune_finetune/yolo11n_visdrone_prune50/prune_finetune_summary.json --data scripts/VisDrone_local.yaml --device cpu --batch 4 --val-override fraction=0.01

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load artifacts from 3_prune_finetune.py and evaluate mAP50 for baseline/friendly/pruned/finetuned models."
    )
    parser.add_argument("--prune-summary", required=True, help="Path to prune_finetune_summary.json")
    parser.add_argument("--baseline-weights", default="", help="Optional override for baseline weight path")
    parser.add_argument("--pruned-model", default="", help="Optional override for pruned full model path")
    parser.add_argument("--finetuned-model", default="", help="Optional override for finetuned full model path")
    parser.add_argument("--data", default="scripts/VisDrone_local.yaml", help="Dataset yaml path")
    parser.add_argument("--imgsz", type=int, default=320, help="Validation image size")
    parser.add_argument("--batch", type=int, default=4, help="Validation batch size")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, 0, cuda:0")
    parser.add_argument("--output", default="", help="Optional output summary json path")
    parser.add_argument(
        "--val-overrides-json",
        default="",
        help="JSON string or JSON file path with extra kwargs for validation calls.",
    )
    parser.add_argument(
        "--val-override",
        action="append",
        default=[],
        help="Repeatable key=value override for validation calls.",
    )
    return parser.parse_args()


def _extract_map50(metrics_obj: Any) -> float:
    if hasattr(metrics_obj, "box") and hasattr(metrics_obj.box, "map50"):
        return float(metrics_obj.box.map50)
    results_dict = getattr(metrics_obj, "results_dict", None)
    if isinstance(results_dict, dict) and "metrics/mAP50(B)" in results_dict:
        return float(results_dict["metrics/mAP50(B)"])
    if isinstance(metrics_obj, dict) and "metrics/mAP50(B)" in metrics_obj:
        return float(metrics_obj["metrics/mAP50(B)"])
    raise RuntimeError("Failed to extract mAP50 from validation results.")


def _parse_override_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        low = raw.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in {"none", "null"}:
            return None
        return raw


def _parse_kv_overrides(items: list[str], label: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid {label} override '{item}'. Use key=value format.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid {label} override '{item}'. Empty key is not allowed.")
        out[key] = _parse_override_value(raw_val.strip())
    return out


def _load_json_overrides(raw: str, label: str) -> dict[str, Any]:
    if not raw:
        return {}
    p = Path(raw)
    text = p.read_text() if p.exists() else raw
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} overrides must be a JSON object.")
    return parsed


def _collect_overrides(raw_json: str, kv_items: list[str], label: str) -> dict[str, Any]:
    out = _load_json_overrides(raw_json, label)
    out.update(_parse_kv_overrides(kv_items, label))
    return out


def _load_full_model(path: Path, device: torch.device) -> nn.Module:
    kwargs = {"map_location": device}
    if path.name.endswith("_jit.pt"):
        return torch.jit.load(str(path), map_location=device).eval()
    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)
    except Exception:
        return torch.jit.load(str(path), map_location=device).eval()


class LoadedPrunedDetectWrapper(nn.Module):
    """Inference wrapper for loaded pruned/finetuned graph models."""

    def __init__(self, graph_model: nn.Module, detect_head: nn.Module, base_model_for_meta: nn.Module):
        super().__init__()
        self.graph_model = graph_model
        self.detect_head = detect_head
        self.nc = int(detect_head.nc)
        self.reg_max = int(detect_head.reg_max)
        self.box_ch = self.reg_max * 4
        self.names = dict(getattr(base_model_for_meta, "names", {i: str(i) for i in range(self.nc)}))
        self.stride = detect_head.stride.clone().detach()
        self.yaml = dict(getattr(base_model_for_meta, "yaml", {"channels": 3}))
        self.end2end = False
        self.args = get_cfg(overrides={"task": "detect"})
        self._inference_expects_dict: bool | None = None

    def fuse(self, verbose: bool = True):
        _ = verbose
        return self

    # DetectionValidator/AutoBackend toggles requires_grad on model.parameters().
    # TorchScript-loaded graph parameters can be non-leaf tensors, so expose only detect-head parameters.
    def parameters(self, recurse: bool = True):
        return self.detect_head.parameters(recurse=recurse)

    def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
        return self.detect_head.named_parameters(
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )

    @staticmethod
    def _to_feats(raw_outs: Any) -> list[torch.Tensor]:
        if isinstance(raw_outs, torch.Tensor):
            return [raw_outs]
        return list(raw_outs)

    def _to_pred_dict(self, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        bs = feats[0].shape[0]
        boxes = torch.cat([f[:, : self.box_ch].view(bs, self.box_ch, -1) for f in feats], dim=-1)
        scores = torch.cat([f[:, self.box_ch :].view(bs, self.nc, -1) for f in feats], dim=-1)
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

    def forward(self, x, *args, **kwargs):
        _ = args, kwargs
        raw = self.graph_model(x)
        feats = self._to_feats(raw)
        return self._run_inference(feats)


def _evaluate_weight_map50(
    weight_path: Path,
    data: str,
    imgsz: int,
    batch: int,
    workers: int,
    device: str,
    extra_val_kwargs: dict[str, Any] | None = None,
) -> float:
    model = YOLO(str(weight_path))
    val_kwargs: dict[str, Any] = {
        "data": data,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "device": device,
        "split": "val",
        "plots": False,
        "save_json": False,
        "save_txt": False,
    }
    if extra_val_kwargs:
        val_kwargs.update(extra_val_kwargs)
    metrics = model.val(**val_kwargs)
    return _extract_map50(metrics)


def _evaluate_wrapper_map50(
    model: nn.Module,
    data: str,
    imgsz: int,
    batch: int,
    workers: int,
    device: str,
    extra_val_kwargs: dict[str, Any] | None = None,
) -> float:
    val_args: dict[str, Any] = {
        "model": "yolo11n.pt",
        "data": data,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "device": device,
        "task": "detect",
        "split": "val",
        "plots": False,
        "save_json": False,
        "save_txt": False,
        "save_hybrid": False,
    }
    if extra_val_kwargs:
        val_args.update(extra_val_kwargs)
    validator = DetectionValidator(args=val_args)
    stats = validator(model=model)
    return float(stats["metrics/mAP50(B)"])


def _evaluate_wrapper_map50_copy(
    model: nn.Module,
    data: str,
    imgsz: int,
    batch: int,
    workers: int,
    device: torch.device,
    extra_val_kwargs: dict[str, Any] | None = None,
) -> float:
    eval_copy = deepcopy(model).to(device).eval()
    score = _evaluate_wrapper_map50(
        model=eval_copy,
        data=data,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=str(device),
        extra_val_kwargs=extra_val_kwargs,
    )
    del eval_copy
    return score


def _resolve_path(path_like: str, label: str) -> Path:
    p = Path(path_like).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"{label} not found: {p}")
    return p


def _delta(current: float | None, reference: float | None) -> float | None:
    if current is None or reference is None:
        return None
    return float(current - reference)


def main() -> None:
    args = parse_args()
    val_overrides = _collect_overrides(args.val_overrides_json, args.val_override, "val")

    summary_path = _resolve_path(args.prune_summary, "--prune-summary")
    prune_summary = json.loads(summary_path.read_text())

    baseline_weight_str = args.baseline_weights or prune_summary.get("baseline_weight", "")
    if not baseline_weight_str:
        raise ValueError("Baseline weight path is missing. Provide --baseline-weights or include baseline_weight in summary.")
    baseline_weight = _resolve_path(baseline_weight_str, "baseline weight")

    pruned_model_str = args.pruned_model or prune_summary.get("pruned_full_model", "")
    finetuned_model_str = args.finetuned_model or prune_summary.get("finetuned_full_model", "")

    data = args.data or prune_summary.get("data", "scripts/VisDrone_local.yaml")
    device = resolve_device(args.device)
    if device.type == "mps":
        print("MPS detected. Using CPU for stable model load/eval.")
        device = torch.device("cpu")

    print(f"Summary: {summary_path}")
    print(f"Baseline weight: {baseline_weight}")
    print(f"Device: {device}")

    baseline_map50 = _evaluate_weight_map50(
        weight_path=baseline_weight,
        data=data,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=str(device),
        extra_val_kwargs=val_overrides,
    )
    print(f"Baseline YOLO mAP50: {baseline_map50:.6f}")

    base_yolo = YOLO(str(baseline_weight))
    base_model = base_yolo.model.to(device).eval()
    seed_model = YOLO(str(baseline_weight)).model
    friendly_model = build_aimet_compatible_detection_model(seed_model=seed_model, verbose=False).to(device).eval()
    friendly_map50 = _evaluate_wrapper_map50_copy(
        model=friendly_model,
        data=data,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        extra_val_kwargs=val_overrides,
    )
    print(f"AIMET-friendly mAP50: {friendly_map50:.6f}")

    pruned_map50: float | None = None
    pruned_error = ""
    if pruned_model_str:
        try:
            pruned_path = _resolve_path(pruned_model_str, "pruned full model")
            pruned_graph = _load_full_model(pruned_path, device=device).to(device).eval()
            pruned_wrapper = LoadedPrunedDetectWrapper(pruned_graph, deepcopy(base_model.model[-1]), base_model).to(device).eval()
            pruned_map50 = _evaluate_wrapper_map50_copy(
                model=pruned_wrapper,
                data=data,
                imgsz=args.imgsz,
                batch=args.batch,
                workers=args.workers,
                device=device,
                extra_val_kwargs=val_overrides,
            )
            print(f"Pruned loaded mAP50: {pruned_map50:.6f}")
        except Exception as exc:
            pruned_error = f"{type(exc).__name__}: {exc}"
            print(f"Pruned model load/eval failed: {pruned_error}")
    else:
        pruned_error = "Missing pruned model path in args/summary"

    finetuned_map50: float | None = None
    finetuned_error = ""
    if finetuned_model_str:
        try:
            finetuned_path = _resolve_path(finetuned_model_str, "finetuned full model")
            finetuned_graph = _load_full_model(finetuned_path, device=device).to(device).eval()
            finetuned_wrapper = LoadedPrunedDetectWrapper(
                finetuned_graph,
                deepcopy(base_model.model[-1]),
                base_model,
            ).to(device).eval()
            finetuned_map50 = _evaluate_wrapper_map50_copy(
                model=finetuned_wrapper,
                data=data,
                imgsz=args.imgsz,
                batch=args.batch,
                workers=args.workers,
                device=device,
                extra_val_kwargs=val_overrides,
            )
            print(f"Finetuned loaded mAP50: {finetuned_map50:.6f}")
        except Exception as exc:
            finetuned_error = f"{type(exc).__name__}: {exc}"
            print(f"Finetuned model load/eval failed: {finetuned_error}")
    else:
        finetuned_error = "Missing finetuned model path in args/summary"

    ref_baseline = prune_summary.get("baseline_map50")
    ref_friendly = prune_summary.get("aimet_friendly_model_map50")
    ref_pruned = prune_summary.get("pruned_map50")
    ref_finetuned = prune_summary.get("finetuned_map50")

    result = {
        "prune_summary": str(summary_path),
        "baseline_weight": str(baseline_weight),
        "pruned_model": pruned_model_str,
        "finetuned_model": finetuned_model_str,
        "data": data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": str(device),
        "val_overrides": val_overrides,
        "loaded_map50": {
            "baseline_yolo": baseline_map50,
            "aimet_friendly": friendly_map50,
            "pruned_loaded": pruned_map50,
            "finetuned_loaded": finetuned_map50,
        },
        "load_errors": {
            "pruned": pruned_error,
            "finetuned": finetuned_error,
        },
        "reference_map50_from_prune_summary": {
            "baseline_yolo": ref_baseline,
            "aimet_friendly": ref_friendly,
            "pruned": ref_pruned,
            "finetuned": ref_finetuned,
        },
        "delta_vs_reference": {
            "baseline_yolo": _delta(baseline_map50, ref_baseline),
            "aimet_friendly": _delta(friendly_map50, ref_friendly),
            "pruned": _delta(pruned_map50, ref_pruned),
            "finetuned": _delta(finetuned_map50, ref_finetuned),
        },
    }

    output_path = Path(args.output).expanduser().resolve() if args.output else (summary_path.parent / "load_eval_summary.json")
    output_path.write_text(json.dumps(result, indent=2))

    print("\nLoad/Eval summary")
    print(json.dumps(result, indent=2))
    print(f"Saved summary: {output_path}")


if __name__ == "__main__":
    main()
