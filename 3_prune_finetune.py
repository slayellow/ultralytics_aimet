#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import SGD

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prune_core import (  # noqa: E402
    _compress_with_auto_patch,
    _patch_cost_calculator_output_shape_fallback,
    _patch_downsample_expected_in_channels,
    _patch_downsample_index_dtype,
    _patch_known_winnow_ops,
    _patch_mask_propagator_shape_guard,
    _patch_null_connectivity_assert_fallback,
    _patch_reduce_tensor_index_dtype,
    _patch_skip_mask_index_fallback,
    _patch_split_mask_shape_fallback,
    _save_pruned_artifacts,
    _score_from_outputs,
    _set_aimet_log_level,
)
from aimet_utils import build_calibration_loader, resolve_device  # noqa: E402
from aimet_torch.common.defs import GreedySelectionParameters  # noqa: E402
from aimet_torch.defs import ChannelPruningParameters, ModuleCompRatioPair  # noqa: E402
from aimet_torch.model_preparer import prepare_model  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator  # noqa: E402
from ultralytics.nn.modules.conv import Conv as UltralyticsConv  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402
from aimet_friendly import build_aimet_compatible_detection_model  # noqa: E402


# Example:
# python aimet/3_prune_finetune.py --baseline-weights runs/visdrone_pipeline/baseline_e10/weights/best.pt --data scripts/VisDrone_local.yaml --device 0 --prune-mode auto --target-comp-ratio 0.5 --finetune-epochs 3 --accelerate --grad-accum-steps 4
# python aimet/3_prune_finetune.py --baseline-weights runs/visdrone_pipeline/baseline_e10/weights/best.pt --data scripts/VisDrone_local.yaml --device cpu --prune-mode manual --prune-modules model.model.3.conv --prune-comp-ratio 0.5 --finetune-epochs 1
def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="AIMET-friendly conversion + channel pruning + finetuning pipeline.")
    parser.add_argument("--baseline-summary", default="", help="Path to baseline_summary.json from training script.")
    parser.add_argument("--baseline-weights", default="", help="Path to baseline best.pt.")
    parser.add_argument("--data", default="scripts/VisDrone_local.yaml", help="Dataset yaml.")
    parser.add_argument("--imgsz", type=int, default=320, help="Image size.")
    parser.add_argument("--batch", type=int, default=4, help="Train batch size for finetuning.")
    parser.add_argument("--val-batch", type=int, default=4, help="Validation batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--device", default="auto", help="Device (auto, cpu, cuda:0, ...).")
    parser.add_argument("--accelerate", action="store_true", help="Enable accelerate for finetuning loop.")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps for finetuning.",
    )
    parser.add_argument(
        "--accelerate-mixed-precision",
        choices=("no", "fp16", "bf16"),
        default="no",
        help="Accelerate mixed precision mode (finetuning loop only).",
    )
    parser.add_argument(
        "--val-overrides-json",
        default="",
        help="JSON string or JSON file path with extra kwargs for all validation calls.",
    )
    parser.add_argument(
        "--val-override",
        action="append",
        default=[],
        help="Repeatable key=value override for validation calls.",
    )
    parser.add_argument(
        "--trainer-overrides-json",
        default="",
        help="JSON string or JSON file path with extra overrides for DetectionTrainer(...).",
    )
    parser.add_argument(
        "--trainer-override",
        action="append",
        default=[],
        help="Repeatable key=value override for DetectionTrainer(...).",
    )

    parser.add_argument(
        "--prune-mode",
        choices=("auto", "manual"),
        default="auto",
        help="Pruning mode. auto=greedy target compression search, manual=explicit Conv2d targets.",
    )
    parser.add_argument(
        "--target-comp-ratio",
        type=float,
        default=0.5,
        help="Target compression ratio for auto pruning mode.",
    )
    parser.add_argument("--num-candidates", type=int, default=4, help="Greedy candidate count for auto pruning mode.")
    parser.add_argument(
        "--auto-fallback-candidates",
        type=int,
        default=4,
        help=(
            "If auto pruning fails with channel-mismatch during candidate search, retry once with this "
            "candidate count. Set to 0 to disable retry."
        ),
    )
    parser.add_argument(
        "--auto-ignore-regex",
        default="",
        help="Regex for Conv2d names to ignore in auto mode (in addition to first Conv2d).",
    )
    parser.add_argument(
        "--auto-safe-conv-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Auto mode safety gate: keep only structurally simple top-level Conv layers as prune candidates "
            "and ignore all other Conv2d modules."
        ),
    )
    parser.add_argument(
        "--prune-modules",
        default="model.model.3.conv",
        help="Comma-separated prepared Conv2d names for manual pruning mode.",
    )
    parser.add_argument(
        "--prune-comp-ratio",
        type=float,
        default=0.5,
        help="Compression ratio used for each module in manual pruning mode.",
    )
    parser.add_argument("--calib-split", default="train", help="Calibration split.")
    parser.add_argument("--calib-batch", type=int, default=2, help="Calibration dataloader batch.")
    parser.add_argument("--calib-max-images", type=int, default=64, help="Max calibration images.")
    parser.add_argument("--num-reconstruction-samples", type=int, default=256, help="AIMET reconstruction samples.")
    parser.add_argument("--max-op-patch-retries", type=int, default=8, help="Auto op patch retries.")
    parser.add_argument(
        "--aimet-log-level",
        choices=("debug", "info", "warning", "error", "critical", "off"),
        default="error",
        help="AIMET logger verbosity.",
    )

    parser.add_argument("--finetune-epochs", type=int, default=3, help="Finetuning epochs.")
    parser.add_argument("--finetune-lr", type=float, default=1e-3, help="Finetuning learning rate.")
    parser.add_argument("--finetune-momentum", type=float, default=0.937, help="Finetuning SGD momentum.")
    parser.add_argument("--finetune-weight-decay", type=float, default=5e-4, help="Finetuning weight decay.")
    parser.add_argument(
        "--finetune-min-epochs",
        type=int,
        default=1,
        help="Minimum finetune epochs before early-stop by target mAP50 drop.",
    )
    parser.add_argument(
        "--target-map50-drop",
        type=float,
        default=0.01,
        help="Stop finetuning when baseline_map50 - current_map50 <= this value.",
    )
    parser.add_argument("--log-interval", type=int, default=200, help="Step logging interval during finetuning.")

    parser.add_argument(
        "--output-dir",
        default=str(root / "runs" / "aimet" / "prune_finetune"),
        help="Output directory.",
    )
    parser.add_argument("--name", default="yolo11n_visdrone_prune50", help="Output run name.")
    return parser.parse_args()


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


def _setup_accelerate(args: argparse.Namespace) -> Any | None:
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1")

    if not args.accelerate:
        return None

    try:
        from accelerate import Accelerator
    except Exception as exc:
        raise RuntimeError("accelerate is not installed. Install with: python -m pip install accelerate") from exc

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum_steps,
        mixed_precision=args.accelerate_mixed_precision,
        cpu=str(args.device).startswith("cpu"),
    )
    if accelerator.num_processes != 1:
        raise RuntimeError(
            "This script expects single-process launch. Use: accelerate launch --num_processes 1 <script> ..."
        )
    return accelerator


def _extract_map50(metrics_obj: Any) -> float:
    if hasattr(metrics_obj, "box") and hasattr(metrics_obj.box, "map50"):
        return float(metrics_obj.box.map50)
    results_dict = getattr(metrics_obj, "results_dict", None)
    if isinstance(results_dict, dict) and "metrics/mAP50(B)" in results_dict:
        return float(results_dict["metrics/mAP50(B)"])
    raise RuntimeError("Failed to extract mAP50 from metrics object.")


def _resolve_baseline_weight(args: argparse.Namespace) -> Path:
    if args.baseline_weights:
        p = Path(args.baseline_weights).resolve()
        if not p.exists():
            raise FileNotFoundError(f"--baseline-weights not found: {p}")
        return p
    if args.baseline_summary:
        summary_path = Path(args.baseline_summary).resolve()
        if not summary_path.exists():
            raise FileNotFoundError(f"--baseline-summary not found: {summary_path}")
        info = json.loads(summary_path.read_text())
        p = Path(info["weight"]).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Weight path in summary not found: {p}")
        return p
    raise ValueError("Provide either --baseline-weights or --baseline-summary.")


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


class PrunedDetectWrapper(nn.Module):
    """Wrapper around AIMET-pruned graph model to provide detection inference + training loss."""

    def __init__(self, graph_model: nn.Module, detect_head: nn.Module, base_model_for_loss: nn.Module):
        super().__init__()
        self.graph_model = graph_model
        self.detect_head = detect_head
        self.nc = int(detect_head.nc)
        self.reg_max = int(detect_head.reg_max)
        self.box_ch = self.reg_max * 4
        self.names = dict(getattr(base_model_for_loss, "names", {i: str(i) for i in range(self.nc)}))
        self.stride = detect_head.stride.clone().detach()
        self.yaml = dict(getattr(base_model_for_loss, "yaml", {"channels": 3}))
        self.end2end = False
        self.args = get_cfg(overrides={"task": "detect"})
        self._inference_expects_dict: bool | None = None
        self._loss_expects_dict: bool | None = None

        # Build detection loss with default YOLO hyperparameters (box/cls/dfl gains).
        old_args = getattr(base_model_for_loss, "args", None)
        base_model_for_loss.args = self.args
        self.criterion = v8DetectionLoss(base_model_for_loss)
        if old_args is not None:
            base_model_for_loss.args = old_args

    def fuse(self, verbose: bool = True):
        _ = verbose
        return self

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

    def _run_loss(self, feats: list[torch.Tensor], batch: dict[str, torch.Tensor]):
        if self._loss_expects_dict is None:
            pred_dict = self._to_pred_dict(feats)
            try:
                out = self.criterion(pred_dict, batch)
                self._loss_expects_dict = True
                return out
            except Exception:
                out = self.criterion(feats, batch)
                self._loss_expects_dict = False
                return out

        if self._loss_expects_dict:
            return self.criterion(self._to_pred_dict(feats), batch)
        return self.criterion(feats, batch)

    def forward(self, x, *args, **kwargs):
        _ = args, kwargs
        if isinstance(x, dict):
            return self.loss(x)
        raw = self.graph_model(x)
        feats = self._to_feats(raw)
        return self._run_inference(feats)

    def loss(self, batch: dict[str, torch.Tensor], preds=None):
        _ = preds
        raw = self.graph_model(batch["img"])
        feats = self._to_feats(raw)
        return self._run_loss(feats, batch)


def _evaluate_wrapper_map50(
    model: nn.Module,
    data: str,
    imgsz: int,
    batch: int,
    device: str,
    extra_val_kwargs: dict[str, Any] | None = None,
) -> float:
    val_args: dict[str, Any] = {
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
    device: torch.device,
    extra_val_kwargs: dict[str, Any] | None = None,
) -> float:
    # Avoid validator side effects on the train-time model by validating a deep-copied instance.
    eval_copy = deepcopy(model).to(device).eval()
    score = _evaluate_wrapper_map50(
        model=eval_copy,
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=str(device),
        extra_val_kwargs=extra_val_kwargs,
    )
    del eval_copy
    return score


def _preprocess_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device, non_blocking=False)
    batch["img"] = batch["img"].float() / 255.0
    return batch


def _unpack_loss_output(out: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(out, (tuple, list)):
        loss = out[0]
        loss_items = out[1] if len(out) > 1 else loss.detach()
    else:
        loss = out
        loss_items = loss.detach()
    if isinstance(loss, torch.Tensor) and loss.ndim > 0:
        loss = loss.sum()
    return loss, loss_items


def _build_train_loader(
    data: str,
    imgsz: int,
    batch: int,
    workers: int,
    device: str,
    ref_model: nn.Module,
    trainer_overrides: dict[str, Any] | None = None,
):
    overrides: dict[str, Any] = {
        "model": "yolo11n.pt",
        "data": data,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "device": device,
        "epochs": 1,
        "val": False,
        "save": False,
        "plots": False,
        "project": "runs/tmp",
        "name": "aimet_finetune_loader",
    }
    if trainer_overrides:
        overrides.update(trainer_overrides)

    trainer = DetectionTrainer(overrides=overrides)
    trainer.model = ref_model
    return trainer.get_dataloader(trainer.data["train"], batch_size=batch, rank=-1, mode="train")


def _find_first_conv2d(module: nn.Module) -> tuple[str | None, nn.Conv2d | None]:
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d):
            return name, child
    return None, None


def _is_channel_mismatch_runtime(exc: Exception) -> bool:
    text = str(exc)
    return (
        isinstance(exc, RuntimeError)
        and "Given groups=" in text
        and "expected input" in text
        and "to have" in text
        and "channels" in text
    )


def _build_aimet_models_from_weight(
    weight: Path,
    device: torch.device,
) -> tuple[nn.Module, nn.Module, nn.Module]:
    """Build base YOLO model, AIMET-friendly wrapper model, and prepared FX graph."""
    base_model = YOLO(str(weight)).model.to(device).eval()
    seed_model = YOLO(str(weight)).model
    compat_model = build_aimet_compatible_detection_model(seed_model=seed_model, verbose=False).to(device).eval()
    trace_wrapper = compat_model.to_aimet_trace_wrapper().eval()
    prepared = prepare_model(trace_wrapper).to(device).eval()
    return base_model, compat_model, prepared


def _build_auto_ignore_modules(
    prepared: nn.Module,
    base_model: nn.Module,
    auto_ignore_regex: str = "",
    auto_safe_conv_only: bool = True,
) -> list[nn.Conv2d]:
    modules_to_ignore: list[nn.Conv2d] = []
    safe_allowed_names: set[str] = set()

    if auto_safe_conv_only:
        # Keep only top-level Conv layers whose outputs are consumed by exactly the next layer (no branch/fusion).
        layers = list(base_model.model)
        save = set(getattr(base_model, "save", []))
        consumers: dict[int, list[int]] = {i: [] for i in range(len(layers))}

        def _src_indices(i: int, f: Any) -> list[int]:
            if isinstance(f, int):
                if f == -1:
                    return [i - 1] if i > 0 else []
                return [f] if f >= 0 else []
            out: list[int] = []
            for src in f:
                if src == -1:
                    if i > 0:
                        out.append(i - 1)
                elif src >= 0:
                    out.append(src)
            return out

        for layer in layers:
            i = int(layer.i)
            for src in _src_indices(i, layer.f):
                consumers.setdefault(src, []).append(i)

        safe_indices: list[int] = []
        for layer in layers:
            i = int(layer.i)
            if (
                isinstance(layer, UltralyticsConv)
                and i not in save
                and consumers.get(i, []) == [i + 1]
            ):
                safe_indices.append(i)

        # prepared Conv2d module names for top-level Ultralytics Conv blocks are model.model.<idx>.conv
        safe_allowed_names = {f"model.model.{i}.conv" for i in safe_indices}
        print(
            "Auto pruning safe-conv gate enabled: "
            f"allowing {len(safe_allowed_names)} top-level Conv2d modules."
        )

        for name, module in prepared.named_modules():
            if isinstance(module, nn.Conv2d) and name not in safe_allowed_names:
                modules_to_ignore.append(module)

    first_conv_name, first_conv = _find_first_conv2d(prepared)
    if first_conv is not None:
        modules_to_ignore.append(first_conv)
        print(
            "Auto pruning: ignoring first Conv2d "
            f"({first_conv_name}) to avoid unsupported first-layer winnowing."
        )

    # Detect head convs are highly coupled to output tensor semantics; keep them fixed in auto pruning.
    detect_head_idx = getattr(base_model.model[-1], "i", len(base_model.model) - 1)
    detect_head_prefix = f"model.model.{int(detect_head_idx)}."
    detect_head_ignored: list[str] = []
    for name, module in prepared.named_modules():
        if isinstance(module, nn.Conv2d) and name.startswith(detect_head_prefix):
            modules_to_ignore.append(module)
            detect_head_ignored.append(name)
    if detect_head_ignored:
        print(f"Auto pruning: ignored detect-head Conv2d modules ({len(detect_head_ignored)}).")

    if auto_ignore_regex:
        ignore_re = re.compile(auto_ignore_regex)
        ignored_names: list[str] = []
        for name, module in prepared.named_modules():
            if isinstance(module, nn.Conv2d) and ignore_re.search(name):
                modules_to_ignore.append(module)
                ignored_names.append(name)
        if ignored_names:
            print(f"Auto pruning: additional ignored Conv2d modules ({len(ignored_names)}): {ignored_names}")

    # de-duplicate by module identity to avoid repeated ignore entries
    uniq: dict[int, nn.Conv2d] = {}
    for m in modules_to_ignore:
        if m is not None:
            uniq[id(m)] = m
    return list(uniq.values())


def main() -> None:
    warnings.filterwarnings(
        "once",
        message=r".*NLLLoss2d.*deprecated.*",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "once",
        message=r".*To copy construct from a tensor.*",
        category=UserWarning,
    )
    args = parse_args()
    val_overrides = _collect_overrides(args.val_overrides_json, args.val_override, "val")
    trainer_overrides = _collect_overrides(args.trainer_overrides_json, args.trainer_override, "trainer")
    accelerator = _setup_accelerate(args)
    if not (0.0 < args.prune_comp_ratio <= 1.0):
        raise ValueError(f"--prune-comp-ratio must be in (0, 1], got {args.prune_comp_ratio}")
    if not (0.0 < args.target_comp_ratio <= 1.0):
        raise ValueError(f"--target-comp-ratio must be in (0, 1], got {args.target_comp_ratio}")
    if args.num_candidates < 2:
        raise ValueError(f"--num-candidates must be >= 2, got {args.num_candidates}")
    if args.auto_fallback_candidates < 0:
        raise ValueError(f"--auto-fallback-candidates must be >= 0, got {args.auto_fallback_candidates}")
    if args.auto_fallback_candidates != 0 and args.auto_fallback_candidates < 2:
        raise ValueError(
            f"--auto-fallback-candidates must be 0(disable) or >=2, got {args.auto_fallback_candidates}"
        )
    if args.num_reconstruction_samples < 10:
        raise ValueError(
            "--num-reconstruction-samples must be >= 10 for AIMET Conv2d subsampling "
            "(AIMET uses samples_per_image=10)."
        )

    baseline_weight = _resolve_baseline_weight(args)
    if accelerator is not None and args.device == "auto":
        device = accelerator.device
    else:
        device = resolve_device(args.device)

    if accelerator is not None and args.device != "auto":
        requested = resolve_device(args.device)
        if requested.type != accelerator.device.type:
            print(
                f"Accelerate device ({accelerator.device}) does not match requested --device ({requested}). "
                "Disabling accelerate for finetuning loop."
            )
            accelerator = None
            device = requested

    if device.type == "mps":
        print("MPS detected. Using CPU for AIMET stability.")
        device = torch.device("cpu")
        if accelerator is not None:
            print("Disabling accelerate because AIMET finetuning is forced to CPU on MPS hosts.")
            accelerator = None
    device_str = str(device)

    output_dir = Path(args.output_dir).resolve() / args.name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Baseline weight: {baseline_weight}")
    baseline_map50 = _evaluate_weight_map50(
        weight_path=baseline_weight,
        data=args.data,
        imgsz=args.imgsz,
        batch=args.val_batch,
        workers=args.workers,
        device=device_str,
        extra_val_kwargs=val_overrides,
    )
    print(f"Baseline mAP50: {baseline_map50:.6f}")

    print("\nBuilding AIMET-prunable graph model...")
    _set_aimet_log_level(args.aimet_log_level)
    base_model, compat_model, prepared = _build_aimet_models_from_weight(weight=baseline_weight, device=device)
    aimet_friendly_map50 = _evaluate_wrapper_map50_copy(
        model=compat_model,
        data=args.data,
        imgsz=args.imgsz,
        batch=args.val_batch,
        device=device,
        extra_val_kwargs=val_overrides,
    )
    print(f"AIMET-friendly mAP50: {aimet_friendly_map50:.6f}")

    _patch_split_mask_shape_fallback(verbose=True)
    _patch_skip_mask_index_fallback(verbose=True)
    _patch_mask_propagator_shape_guard(verbose=True)
    _patch_null_connectivity_assert_fallback(verbose=True)
    _patch_reduce_tensor_index_dtype(verbose=True)
    _patch_downsample_expected_in_channels(verbose=True)
    _patch_downsample_index_dtype(verbose=True)
    _patch_known_winnow_ops(verbose=True)
    _patch_cost_calculator_output_shape_fallback(verbose=True)

    calib_loader, calib_images = build_calibration_loader(
        data_yaml=args.data,
        split=args.calib_split,
        imgsz=args.imgsz,
        batch_size=args.calib_batch,
        max_images=args.calib_max_images,
        workers=args.workers,
    )
    print(f"Calibration images: {len(calib_images)}")

    target_modules: list[tuple[str, nn.Conv2d]] = []
    target_comp_ratio_for_meta = args.target_comp_ratio if args.prune_mode == "auto" else args.prune_comp_ratio
    auto_modules_to_ignore: list[nn.Conv2d] = []
    auto_num_candidates_used = args.num_candidates

    if args.prune_mode == "manual":
        module_lookup = dict(prepared.named_modules())
        for raw_name in args.prune_modules.split(","):
            name = raw_name.strip()
            if not name:
                continue
            module = module_lookup.get(name)
            if module is None:
                raise ValueError(f"Prune module not found: {name}")
            if not isinstance(module, nn.Conv2d):
                raise TypeError(f"Prune module is not Conv2d: {name} ({type(module).__name__})")
            target_modules.append((name, module))
        if not target_modules:
            raise RuntimeError("No valid prune target modules were selected for manual mode.")
        print(f"Manual prune targets ({len(target_modules)}): {[n for n, _ in target_modules]}")

        prune_pairs = [ModuleCompRatioPair(module=m, comp_ratio=args.prune_comp_ratio) for _, m in target_modules]
        prune_params = ChannelPruningParameters(
            data_loader=calib_loader,
            num_reconstruction_samples=args.num_reconstruction_samples,
            allow_custom_downsample_ops=True,
            mode=ChannelPruningParameters.Mode.manual,
            params=ChannelPruningParameters.ManualModeParams(list_of_module_comp_ratio_pairs=prune_pairs),
        )
    else:
        modules_to_ignore = _build_auto_ignore_modules(
            prepared=prepared,
            base_model=base_model,
            auto_ignore_regex=args.auto_ignore_regex,
            auto_safe_conv_only=args.auto_safe_conv_only,
        )
        auto_modules_to_ignore = modules_to_ignore

        greedy = GreedySelectionParameters(
            target_comp_ratio=args.target_comp_ratio,
            num_comp_ratio_candidates=args.num_candidates,
        )
        prune_params = ChannelPruningParameters(
            data_loader=calib_loader,
            num_reconstruction_samples=args.num_reconstruction_samples,
            allow_custom_downsample_ops=True,
            mode=ChannelPruningParameters.Mode.auto,
            params=ChannelPruningParameters.AutoModeParams(
                greedy_select_params=greedy,
                modules_to_ignore=modules_to_ignore,
            ),
        )
        print(
            f"Auto pruning config: target_comp_ratio={args.target_comp_ratio:.3f}, "
            f"num_candidates={args.num_candidates}"
        )

    def eval_callback(model, iterations=None, use_cuda=False, **_kwargs):
        _ = iterations, use_cuda, _kwargs
        model.eval()
        scores = []
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(calib_loader):
                images = images.to(device)
                outputs = model(images)
                if isinstance(outputs, tuple):
                    scores.append(_score_from_outputs(outputs))
                if batch_idx >= 0:
                    break
        return -float(sum(scores) / len(scores)) if scores else 0.0

    print("\nRunning AIMET channel pruning...")
    try:
        pruned_graph, prune_stats = _compress_with_auto_patch(
            model=prepared,
            eval_callback=eval_callback,
            eval_iterations=1,
            input_shape=(1, 3, args.imgsz, args.imgsz),
            parameters=prune_params,
            max_retries=args.max_op_patch_retries,
        )
    except Exception as exc:
        if (
            args.prune_mode == "auto"
            and args.auto_fallback_candidates >= 2
            and args.auto_fallback_candidates != args.num_candidates
            and _is_channel_mismatch_runtime(exc)
        ):
            auto_num_candidates_used = args.auto_fallback_candidates
            print(
                "Auto pruning failed with channel mismatch during candidate search. "
                f"Retrying once with num_candidates={auto_num_candidates_used}."
            )
            fallback_greedy = GreedySelectionParameters(
                target_comp_ratio=args.target_comp_ratio,
                num_comp_ratio_candidates=auto_num_candidates_used,
            )
            # Failed auto search may leave prepared FX graph in a mutated state; rebuild a fresh graph before retry.
            base_model, _compat_model_retry, prepared = _build_aimet_models_from_weight(
                weight=baseline_weight,
                device=device,
            )
            auto_modules_to_ignore = _build_auto_ignore_modules(
                prepared=prepared,
                base_model=base_model,
                auto_ignore_regex=args.auto_ignore_regex,
                auto_safe_conv_only=args.auto_safe_conv_only,
            )
            fallback_params = ChannelPruningParameters(
                data_loader=calib_loader,
                num_reconstruction_samples=args.num_reconstruction_samples,
                allow_custom_downsample_ops=True,
                mode=ChannelPruningParameters.Mode.auto,
                params=ChannelPruningParameters.AutoModeParams(
                    greedy_select_params=fallback_greedy,
                    modules_to_ignore=auto_modules_to_ignore,
                ),
            )
            pruned_graph, prune_stats = _compress_with_auto_patch(
                model=prepared,
                eval_callback=eval_callback,
                eval_iterations=1,
                input_shape=(1, 3, args.imgsz, args.imgsz),
                parameters=fallback_params,
                max_retries=args.max_op_patch_retries,
            )
        else:
            raise
    with torch.no_grad():
        _ = pruned_graph(torch.zeros(1, 3, args.imgsz, args.imgsz, device=device))

    save_args = argparse.Namespace(
        model=str(baseline_weight),
        data=args.data,
        split=args.calib_split,
        imgsz=args.imgsz,
        batch=args.calib_batch,
        target_comp_ratio=target_comp_ratio_for_meta,
        num_reconstruction_samples=args.num_reconstruction_samples,
    )
    full_path, state_path, ckpt_path, meta_path = _save_pruned_artifacts(pruned_graph, prune_stats, output_dir, save_args)
    print(f"Saved pruned full model: {full_path}")
    print(f"Saved pruned state_dict: {state_path}")
    print(f"Saved pruned checkpoint: {ckpt_path}")
    print(f"Saved prune metadata: {meta_path}")

    pruned_model = PrunedDetectWrapper(pruned_graph, base_model.model[-1], base_model).to(device)
    pruned_map50 = _evaluate_wrapper_map50_copy(
        model=pruned_model,
        data=args.data,
        imgsz=args.imgsz,
        batch=args.val_batch,
        device=device,
        extra_val_kwargs=val_overrides,
    )
    print(f"Pruned mAP50: {pruned_map50:.6f}")

    # Validator wraps nn.Module in AutoBackend and sets requires_grad=False, so restore grads before finetuning.
    for p in pruned_model.parameters():
        p.requires_grad = True

    print("\nBuilding train dataloader for finetuning...")
    train_loader = _build_train_loader(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device_str,
        ref_model=base_model,
        trainer_overrides=trainer_overrides,
    )
    print(f"Finetune epochs: {args.finetune_epochs}, steps/epoch: {len(train_loader)}")

    optimizer = SGD(
        pruned_model.parameters(),
        lr=args.finetune_lr,
        momentum=args.finetune_momentum,
        weight_decay=args.finetune_weight_decay,
    )

    if accelerator is not None:
        pruned_model, optimizer = accelerator.prepare(pruned_model, optimizer)
        print("\nAccelerate runtime:")
        print(f"  device: {accelerator.device}")
        print(f"  num_processes: {accelerator.num_processes}")
        print(f"  grad_accum_steps: {accelerator.gradient_accumulation_steps}")
        print(f"  mixed_precision: {accelerator.mixed_precision}")
        print(f"  effective_batch(target): {args.batch * args.grad_accum_steps}")
    elif args.grad_accum_steps > 1:
        print(
            "\nAccelerate disabled. Using manual gradient accumulation "
            f"(steps={args.grad_accum_steps}, effective_batch={args.batch * args.grad_accum_steps})."
        )

    finetuned_map50 = pruned_map50
    stop_reason = "max_epochs"
    finetune_history: list[dict[str, Any]] = []
    for epoch in range(args.finetune_epochs):
        pruned_model.train()
        for p in pruned_model.parameters():
            p.requires_grad = True
        running_loss = 0.0
        if accelerator is None:
            optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = _preprocess_batch(batch, device=device)
            if accelerator is not None:
                with accelerator.accumulate(pruned_model):
                    out = pruned_model(batch)
                    loss, loss_items = _unpack_loss_output(out)
                    accelerator.backward(loss)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            else:
                out = pruned_model(batch)
                loss, loss_items = _unpack_loss_output(out)
                step_loss = loss / args.grad_accum_steps if args.grad_accum_steps > 1 else loss
                step_loss.backward()
                if (step % args.grad_accum_steps == 0) or (step == len(train_loader)):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item())

            if step % args.log_interval == 0 or step == len(train_loader):
                mean_loss = running_loss / step
                li = [float(x) for x in loss_items.view(-1).detach().cpu()]
                print(
                    f"Epoch {epoch + 1}/{args.finetune_epochs} step {step}/{len(train_loader)} "
                    f"loss={mean_loss:.5f} loss_items={li}"
                )

        eval_base = accelerator.unwrap_model(pruned_model) if accelerator is not None else pruned_model
        eval_base.eval()
        epoch_map50 = _evaluate_wrapper_map50_copy(
            model=eval_base,
            data=args.data,
            imgsz=args.imgsz,
            batch=args.val_batch,
            device=device,
            extra_val_kwargs=val_overrides,
        )
        map50_drop = baseline_map50 - epoch_map50
        finetuned_map50 = epoch_map50
        finetune_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": running_loss / max(len(train_loader), 1),
                "map50": epoch_map50,
                "map50_drop_vs_baseline": map50_drop,
            }
        )
        print(
            f"Finetune epoch {epoch + 1}: map50={epoch_map50:.6f}, "
            f"drop_vs_baseline={map50_drop:.6f}, target_drop<={args.target_map50_drop:.6f}"
        )
        if (epoch + 1) >= args.finetune_min_epochs and map50_drop <= args.target_map50_drop:
            stop_reason = "target_map50_drop_reached"
            print(
                "Early stop triggered: "
                f"baseline({baseline_map50:.6f}) - current({epoch_map50:.6f}) <= {args.target_map50_drop:.6f}"
            )
            break

    eval_model = accelerator.unwrap_model(pruned_model) if accelerator is not None else pruned_model
    eval_model.eval()
    print(f"Finetuned mAP50: {finetuned_map50:.6f}")

    finetune_state_path = output_dir / "finetuned_pruned_wrapper_state.pt"
    finetune_full_model_path = output_dir / "finetuned_pruned_graph_full.pt"
    finetune_ckpt_path = output_dir / "finetuned_pruned_wrapper_ckpt.pt"
    torch.save(
        {
            "graph_state_dict": eval_model.graph_model.state_dict(),
            "detect_head_state_dict": eval_model.detect_head.state_dict(),
            "meta": {
                "baseline_weight": str(baseline_weight),
                "data": args.data,
                "imgsz": args.imgsz,
                "prune_mode": args.prune_mode,
                "prune_modules": [n for n, _ in target_modules],
                "manual_prune_comp_ratio": args.prune_comp_ratio,
                "target_comp_ratio": target_comp_ratio_for_meta,
                "finetune_epochs": len(finetune_history),
            },
        },
        finetune_state_path,
    )
    finetune_full_save_mode = "graph_module"
    finetune_full_save_error = ""
    try:
        torch.save(deepcopy(eval_model.graph_model).cpu(), finetune_full_model_path)
    except Exception as exc:
        # Fallback: torchscript export of the finetuned graph when pickle serialization fails.
        finetune_full_save_mode = "torchscript_fallback"
        finetune_full_save_error = str(exc)
        scripted = torch.jit.trace(
            deepcopy(eval_model.graph_model).cpu().eval(),
            torch.zeros(1, 3, args.imgsz, args.imgsz),
        )
        torch.jit.save(scripted, str(finetune_full_model_path))
    torch.save(
        {
            "graph_state_dict": eval_model.graph_model.state_dict(),
            "detect_head_state_dict": eval_model.detect_head.state_dict(),
            "train_args": {
                "task": "detect",
                "data": args.data,
                "imgsz": args.imgsz,
                "batch": args.batch,
                "device": device_str,
                "epochs": len(finetune_history),
            },
        },
        finetune_ckpt_path,
    )
    print(f"Saved finetuned state_dict bundle: {finetune_state_path}")
    print(f"Saved finetuned full model: {finetune_full_model_path}")
    print(f"Saved finetuned checkpoint: {finetune_ckpt_path}")

    summary = {
        "baseline_weight": str(baseline_weight),
        "data": args.data,
        "pruned_full_model": str(full_path),
        "pruned_state_dict": str(state_path),
        "pruned_checkpoint": str(ckpt_path),
        "aimet_friendly_model_map50": aimet_friendly_map50,
        "finetuned_state": str(finetune_state_path),
        "finetuned_full_model": str(finetune_full_model_path),
        "finetuned_checkpoint": str(finetune_ckpt_path),
        "baseline_map50": baseline_map50,
        "pruned_map50": pruned_map50,
        "finetuned_map50": finetuned_map50,
        "inference_map50": {
            "baseline_yolo": baseline_map50,
            "aimet_friendly": aimet_friendly_map50,
            "pruned": pruned_map50,
            "finetuned": finetuned_map50,
        },
        "imgsz": args.imgsz,
        "batch": args.batch,
        "val_batch": args.val_batch,
        "device": device_str,
        "prune_mode": args.prune_mode,
        "prune_modules": [n for n, _ in target_modules],
        "manual_prune_comp_ratio": args.prune_comp_ratio,
        "target_comp_ratio": target_comp_ratio_for_meta,
        "num_candidates": args.num_candidates,
        "auto_safe_conv_only": args.auto_safe_conv_only,
        "auto_ignore_regex": args.auto_ignore_regex,
        "auto_fallback_candidates": args.auto_fallback_candidates,
        "auto_num_candidates_used": auto_num_candidates_used,
        "val_overrides": val_overrides,
        "trainer_overrides": trainer_overrides,
        "accelerate": bool(accelerator is not None),
        "grad_accum_steps": args.grad_accum_steps,
        "accelerate_mixed_precision": args.accelerate_mixed_precision,
        "target_map50_drop": args.target_map50_drop,
        "finetune_min_epochs": args.finetune_min_epochs,
        "finetune_history": finetune_history,
        "finetune_stop_reason": stop_reason,
        "finetuned_full_save_mode": finetune_full_save_mode,
        "finetuned_full_save_error": finetune_full_save_error,
    }
    summary_path = output_dir / "prune_finetune_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\nFinal summary")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
