#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


# Example:
# python aimet/1_train_yolo.py --model yolo11n.pt --data scripts/VisDrone_local.yaml --epochs 3 --imgsz 640 --batch 16 --device 0
# python aimet/1_train_yolo.py --model yolo11n.pt --data scripts/VisDrone_local.yaml --epochs 3 --imgsz 640 --batch 8 --accelerate --grad-accum-steps 4
def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train YOLO model and report baseline mAP50.")
    parser.add_argument("--model", default="yolo11n.pt", help="Model checkpoint or yaml.")
    parser.add_argument("--data", default="scripts/VisDrone_local.yaml", help="Dataset yaml.")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=320, help="Input image size.")
    parser.add_argument("--batch", type=int, default=4, help="Train batch size.")
    parser.add_argument("--val-batch", type=int, default=4, help="Validation batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--device", default="auto", help="Training device. e.g. auto, cpu, 0, 0,1")
    parser.add_argument("--project", default=str(root / "runs" / "visdrone_pipeline"), help="Project directory.")
    parser.add_argument("--name", default="baseline_e10", help="Run name.")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience.")
    parser.add_argument("--cache", action="store_true", help="Enable dataset caching.")
    parser.add_argument("--seed", type=int, default=0, help="Training seed.")
    parser.add_argument("--accelerate", action="store_true", help="Enable accelerate runtime metadata.")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps. Sets nbs=batch*steps unless nbs is overridden explicitly.",
    )
    parser.add_argument("--no-amp", action="store_false", dest="amp", help="Disable AMP.")
    parser.set_defaults(amp=True)

    parser.add_argument(
        "--train-overrides-json",
        default="",
        help="JSON string or JSON file path with extra kwargs for model.train(...).",
    )
    parser.add_argument(
        "--train-override",
        action="append",
        default=[],
        help="Repeatable key=value override for model.train(...), e.g. --train-override lr0=0.01",
    )
    parser.add_argument(
        "--val-overrides-json",
        default="",
        help="JSON string or JSON file path with extra kwargs for model.val(...).",
    )
    parser.add_argument(
        "--val-override",
        action="append",
        default=[],
        help="Repeatable key=value override for model.val(...), e.g. --val-override conf=0.001",
    )
    return parser.parse_args()


def _extract_map50(metrics_obj: Any) -> float:
    if hasattr(metrics_obj, "box") and hasattr(metrics_obj.box, "map50"):
        return float(metrics_obj.box.map50)
    results_dict = getattr(metrics_obj, "results_dict", None)
    if isinstance(results_dict, dict) and "metrics/mAP50(B)" in results_dict:
        return float(results_dict["metrics/mAP50(B)"])
    raise RuntimeError("Failed to extract mAP50 from validation results.")


def _select_weight_path(run_dir: Path) -> Path:
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        return best
    last = run_dir / "weights" / "last.pt"
    if last.exists():
        return last
    raise FileNotFoundError(f"No weight file found under {run_dir / 'weights'}")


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


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _setup_accelerate(args: argparse.Namespace) -> tuple[Any | None, str]:
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1")

    selected_device = _auto_device() if args.device == "auto" else args.device
    if not args.accelerate:
        return None, selected_device

    try:
        from accelerate import Accelerator
    except Exception as exc:
        raise RuntimeError("accelerate is not installed. Install with: python -m pip install accelerate") from exc

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum_steps,
        cpu=selected_device.startswith("cpu"),
    )
    if accelerator.num_processes != 1:
        raise RuntimeError(
            "This script expects single-process launch. Use: accelerate launch --num_processes 1 <script> ..."
        )
    return accelerator, selected_device


def main() -> None:
    args = parse_args()
    accelerator, selected_device = _setup_accelerate(args)
    train_overrides = _collect_overrides(args.train_overrides_json, args.train_override, "train")
    val_overrides = _collect_overrides(args.val_overrides_json, args.val_override, "val")

    print("Starting baseline training...")
    model = YOLO(args.model)
    train_kwargs: dict[str, Any] = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": selected_device,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "cache": args.cache,
        "seed": args.seed,
        "pretrained": True,
        "amp": args.amp,
    }
    if args.grad_accum_steps > 1 and "nbs" not in train_overrides:
        train_kwargs["nbs"] = args.batch * args.grad_accum_steps
    train_kwargs.update(train_overrides)

    if accelerator is not None:
        print("\nAccelerate runtime:")
        print(f"  device: {accelerator.device}")
        print(f"  num_processes: {accelerator.num_processes}")
        print(f"  grad_accum_steps: {accelerator.gradient_accumulation_steps}")
        print(f"  effective_batch(target): {args.batch * args.grad_accum_steps}")

    train_results = model.train(**train_kwargs)

    run_dir = Path(train_results.save_dir)
    weight_path = _select_weight_path(run_dir)
    print(f"Training done. weight={weight_path}")

    print("Running baseline validation...")
    val_model = YOLO(str(weight_path))
    val_kwargs: dict[str, Any] = {
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.val_batch,
        "workers": args.workers,
        "device": selected_device,
        "split": "val",
        "plots": False,
        "save_json": False,
        "save_txt": False,
    }
    val_kwargs.update(val_overrides)
    val_results = val_model.val(**val_kwargs)
    baseline_map50 = _extract_map50(val_results)

    summary = {
        "run_dir": str(run_dir),
        "weight": str(weight_path),
        "baseline_map50": baseline_map50,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": selected_device,
        "data": args.data,
        "train_overrides": train_overrides,
        "val_overrides": val_overrides,
        "accelerate": bool(accelerator is not None),
        "grad_accum_steps": args.grad_accum_steps,
        "amp": args.amp,
    }
    summary_path = run_dir / "baseline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\nBaseline summary")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
