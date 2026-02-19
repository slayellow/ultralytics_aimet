#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv as UltralyticsConv

from aimet_friendly import build_aimet_compatible_detection_model
from aimet_torch.common.defs import GreedySelectionParameters
from aimet_torch.defs import ChannelPruningParameters
from aimet_torch.model_preparer import prepare_model
from aimet_utils import build_calibration_loader, resolve_device
from prune_core import (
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
    _score_from_outputs,
    _set_aimet_log_level,
)


# Example:
# python aimet/5_matrix_prepare_autoprune_smoke.py --data scripts/VisDrone_local.yaml --device cpu --imgsz 640 --target-comp-ratio 0.5 --num-candidates 10 --fallback-candidates 4 --output-dir runs/20260219 --name matrix_v8_v11_v12_v26
# python aimet/5_matrix_prepare_autoprune_smoke.py --data scripts/VisDrone_local.yaml --device cpu --imgsz 640 --model-entry v8n=runs/visdrone_pipeline/20260217_yolov8n_visdrone/weights/best.pt --model-entry 11n=yolo11n.pt --model-entry 12n=yolo12n.pt --model-entry 26n=yolo26n.pt

def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run prepare_model + auto-prune smoke matrix for multiple YOLO detect models."
    )
    parser.add_argument("--data", default="scripts/VisDrone_local.yaml", help="Dataset yaml for calibration loader.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size for prepare/pruning.")
    parser.add_argument("--calib-batch", type=int, default=2, help="Calibration batch size.")
    parser.add_argument("--calib-max-images", type=int, default=16, help="Max calibration images for smoke.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--device", default="cpu", help="Device: auto, cpu, 0, cuda:0.")

    parser.add_argument(
        "--target-comp-ratio",
        type=float,
        default=0.5,
        help="AIMET auto-pruning target compression ratio.",
    )
    parser.add_argument("--num-candidates", type=int, default=10, help="Auto-pruning comp-ratio candidates.")
    parser.add_argument(
        "--fallback-candidates",
        type=int,
        default=4,
        help="Retry candidate count if first auto prune fails with channel mismatch. 0 disables fallback.",
    )
    parser.add_argument(
        "--num-reconstruction-samples",
        type=int,
        default=32,
        help="AIMET reconstruction samples for channel pruning.",
    )
    parser.add_argument("--max-op-patch-retries", type=int, default=8, help="Unsupported-op auto patch retries.")
    parser.add_argument(
        "--aimet-log-level",
        choices=("debug", "info", "warning", "error", "critical", "off"),
        default="error",
        help="AIMET logger verbosity.",
    )
    parser.add_argument(
        "--auto-ignore-regex",
        default="",
        help="Extra regex for Conv2d module names to ignore in auto mode.",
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
        "--model-entry",
        action="append",
        default=[],
        help="Model entry in label=weights format. Repeat for multiple models.",
    )

    parser.add_argument(
        "--output-dir",
        default=str(root / "runs" / "aimet" / "matrix"),
        help="Output directory.",
    )
    parser.add_argument("--name", default="prepare_autoprune_smoke", help="Run name.")
    return parser.parse_args()


def _default_model_entries() -> list[tuple[str, str]]:
    return [
        ("v8n", "runs/visdrone_pipeline/20260217_yolov8n_visdrone/weights/best.pt"),
        ("11n", "yolo11n.pt"),
        ("12n", "yolo12n.pt"),
        ("26n", "yolo26n.pt"),
    ]


def _parse_model_entries(items: list[str]) -> list[tuple[str, str]]:
    if not items:
        return _default_model_entries()

    out: list[tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --model-entry '{item}'. Expected label=weights format.")
        label, weight = item.split("=", 1)
        label = label.strip()
        weight = weight.strip()
        if not label or not weight:
            raise ValueError(f"Invalid --model-entry '{item}'. Empty label/weight is not allowed.")
        out.append((label, weight))
    return out


def _error_chain(exc: Exception) -> str:
    msgs = [f"{type(exc).__name__}: {exc}"]
    cur = exc
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        cur = cur.__cause__ or cur.__context__
        if cur is not None:
            msgs.append(f"{type(cur).__name__}: {cur}")
    return " | ".join(msgs)


def _is_channel_mismatch_runtime(exc: Exception) -> bool:
    text = str(exc)
    return (
        isinstance(exc, RuntimeError)
        and "Given groups=" in text
        and "expected input" in text
        and "to have" in text
        and "channels" in text
    )


def _find_first_conv2d(module: nn.Module) -> tuple[str | None, nn.Conv2d | None]:
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d):
            return name, child
    return None, None


def _build_ignore_modules(
    prepared: nn.Module,
    base_model: nn.Module,
    auto_ignore_regex: str,
    auto_safe_conv_only: bool,
) -> tuple[list[nn.Conv2d], dict[str, Any]]:
    modules_to_ignore: list[nn.Conv2d] = []
    safe_allowed_names: set[str] = set()

    if auto_safe_conv_only:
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

        safe_allowed_names = {f"model.model.{i}.conv" for i in safe_indices}
        for name, module in prepared.named_modules():
            if isinstance(module, nn.Conv2d) and name not in safe_allowed_names:
                modules_to_ignore.append(module)

    first_conv_name, first_conv = _find_first_conv2d(prepared)
    if first_conv is not None:
        modules_to_ignore.append(first_conv)

    detect_head_idx = getattr(base_model.model[-1], "i", len(base_model.model) - 1)
    detect_head_prefix = f"model.model.{int(detect_head_idx)}."
    detect_head_ignored: list[str] = []
    for name, module in prepared.named_modules():
        if isinstance(module, nn.Conv2d) and name.startswith(detect_head_prefix):
            modules_to_ignore.append(module)
            detect_head_ignored.append(name)

    regex_ignored: list[str] = []
    if auto_ignore_regex:
        patt = re.compile(auto_ignore_regex)
        for name, module in prepared.named_modules():
            if isinstance(module, nn.Conv2d) and patt.search(name):
                modules_to_ignore.append(module)
                regex_ignored.append(name)

    uniq: dict[int, nn.Conv2d] = {}
    for m in modules_to_ignore:
        if m is not None:
            uniq[id(m)] = m

    info = {
        "safe_conv_only": bool(auto_safe_conv_only),
        "safe_allowed_count": len(safe_allowed_names),
        "first_conv": first_conv_name,
        "detect_head_ignored_count": len(detect_head_ignored),
        "regex_ignored_count": len(regex_ignored),
        "total_ignored_unique": len(uniq),
    }
    return list(uniq.values()), info


def _build_prepared_model(weight: str, device: torch.device) -> tuple[nn.Module, nn.Module, nn.Module]:
    base_model = YOLO(weight).model.to(device).eval()
    seed_model = YOLO(weight).model
    compat_model = build_aimet_compatible_detection_model(seed_model=seed_model, verbose=False).to(device).eval()
    trace_wrapper = compat_model.to_aimet_trace_wrapper().eval()
    prepared = prepare_model(trace_wrapper).to(device).eval()
    return base_model, compat_model, prepared


def _run_single_model(
    label: str,
    weight: str,
    args: argparse.Namespace,
    device: torch.device,
    calib_loader,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": label,
        "weight": weight,
        "status": "unknown",
        "prepare_ok": False,
        "prepare_error": "",
        "auto_prune_ok": False,
        "auto_prune_error": "",
        "auto_prune_retry_used": False,
        "num_candidates_requested": args.num_candidates,
        "num_candidates_used": args.num_candidates,
        "ignore_info": {},
        "traceback": "",
    }

    try:
        base_model, compat_model, prepared = _build_prepared_model(weight=weight, device=device)
        _ = compat_model
        result["prepare_ok"] = True
    except Exception as exc:
        result["prepare_ok"] = False
        result["prepare_error"] = _error_chain(exc)
        result["status"] = "prepare_failed"
        result["traceback"] = traceback.format_exc()
        return result

    try:
        modules_to_ignore, ignore_info = _build_ignore_modules(
            prepared=prepared,
            base_model=base_model,
            auto_ignore_regex=args.auto_ignore_regex,
            auto_safe_conv_only=args.auto_safe_conv_only,
        )
        result["ignore_info"] = ignore_info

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

        def eval_callback(model, iterations=None, use_cuda=False, **_kwargs):
            _ = iterations, use_cuda, _kwargs
            model.eval()
            scores = []
            with torch.no_grad():
                for i, (images, _) in enumerate(calib_loader):
                    images = images.to(device)
                    outputs = model(images)
                    if isinstance(outputs, tuple):
                        scores.append(_score_from_outputs(outputs))
                    if i >= 0:
                        break
            return -float(sum(scores) / len(scores)) if scores else 0.0

        try:
            pruned_graph, _stats = _compress_with_auto_patch(
                model=prepared,
                eval_callback=eval_callback,
                eval_iterations=1,
                input_shape=(1, 3, args.imgsz, args.imgsz),
                parameters=prune_params,
                max_retries=args.max_op_patch_retries,
            )
            with torch.no_grad():
                _ = pruned_graph(torch.zeros(1, 3, args.imgsz, args.imgsz, device=device))
            result["auto_prune_ok"] = True
            result["status"] = "ok"
            return result
        except Exception as exc:
            can_retry = (
                args.fallback_candidates >= 2
                and args.fallback_candidates != args.num_candidates
                and _is_channel_mismatch_runtime(exc)
            )
            if not can_retry:
                raise

            result["auto_prune_retry_used"] = True
            result["num_candidates_used"] = args.fallback_candidates

            # Important: rebuild prepared graph fresh before retry, because failed attempt can leave mutated state/hooks.
            base_model2, _compat_model2, prepared2 = _build_prepared_model(weight=weight, device=device)
            modules_to_ignore2, _ignore_info2 = _build_ignore_modules(
                prepared=prepared2,
                base_model=base_model2,
                auto_ignore_regex=args.auto_ignore_regex,
                auto_safe_conv_only=args.auto_safe_conv_only,
            )

            greedy2 = GreedySelectionParameters(
                target_comp_ratio=args.target_comp_ratio,
                num_comp_ratio_candidates=args.fallback_candidates,
            )
            prune_params2 = ChannelPruningParameters(
                data_loader=calib_loader,
                num_reconstruction_samples=args.num_reconstruction_samples,
                allow_custom_downsample_ops=True,
                mode=ChannelPruningParameters.Mode.auto,
                params=ChannelPruningParameters.AutoModeParams(
                    greedy_select_params=greedy2,
                    modules_to_ignore=modules_to_ignore2,
                ),
            )
            pruned_graph2, _stats2 = _compress_with_auto_patch(
                model=prepared2,
                eval_callback=eval_callback,
                eval_iterations=1,
                input_shape=(1, 3, args.imgsz, args.imgsz),
                parameters=prune_params2,
                max_retries=args.max_op_patch_retries,
            )
            with torch.no_grad():
                _ = pruned_graph2(torch.zeros(1, 3, args.imgsz, args.imgsz, device=device))
            result["auto_prune_ok"] = True
            result["status"] = "ok"
            return result

    except Exception as exc:
        result["auto_prune_ok"] = False
        result["auto_prune_error"] = _error_chain(exc)
        result["status"] = "auto_prune_failed"
        result["traceback"] = traceback.format_exc()
        return result


def _table(results: list[dict[str, Any]]) -> str:
    header = "| model | prepare | auto_prune | retry | candidates_used | note |"
    sep = "|---|---|---|---|---|---|"
    rows = [header, sep]
    for r in results:
        prepare = "PASS" if r.get("prepare_ok") else "FAIL"
        prune = "PASS" if r.get("auto_prune_ok") else "FAIL"
        retry = "Y" if r.get("auto_prune_retry_used") else "N"
        used = str(r.get("num_candidates_used"))
        note = ""
        if r.get("status") == "prepare_failed":
            note = (r.get("prepare_error") or "")[:120].replace("|", "/")
        elif r.get("status") == "auto_prune_failed":
            note = (r.get("auto_prune_error") or "")[:120].replace("|", "/")
        rows.append(f"| {r.get('label')} | {prepare} | {prune} | {retry} | {used} | {note} |")
    return "\n".join(rows)


def main() -> None:
    warnings.filterwarnings("once", message=r".*NLLLoss2d.*deprecated.*", category=FutureWarning)
    warnings.filterwarnings("once", message=r".*To copy construct from a tensor.*", category=UserWarning)

    args = parse_args()
    if not (0.0 < args.target_comp_ratio <= 1.0):
        raise ValueError(f"--target-comp-ratio must be in (0, 1], got {args.target_comp_ratio}")
    if args.num_candidates < 2:
        raise ValueError(f"--num-candidates must be >=2, got {args.num_candidates}")
    if args.num_reconstruction_samples < 10:
        raise ValueError(
            "--num-reconstruction-samples must be >= 10 for AIMET Conv2d subsampling "
            "(AIMET uses samples_per_image=10)."
        )
    if args.fallback_candidates != 0 and args.fallback_candidates < 2:
        raise ValueError(f"--fallback-candidates must be 0(disable) or >=2, got {args.fallback_candidates}")

    entries = _parse_model_entries(args.model_entry)
    device = resolve_device(args.device)
    if device.type == "mps":
        print("MPS detected. Using CPU for AIMET stability.")
        device = torch.device("cpu")

    _set_aimet_log_level(args.aimet_log_level)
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
        split="train",
        imgsz=args.imgsz,
        batch_size=args.calib_batch,
        max_images=args.calib_max_images,
        workers=args.workers,
    )
    print(f"Calibration images: {len(calib_images)}")

    out_dir = Path(args.output_dir).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for label, weight in entries:
        print(f"\n=== [{label}] {weight} ===")
        r = _run_single_model(label=label, weight=weight, args=args, device=device, calib_loader=calib_loader)
        results.append(r)
        print(
            f"[{label}] prepare_ok={r['prepare_ok']} auto_prune_ok={r['auto_prune_ok']} "
            f"retry={r['auto_prune_retry_used']} candidates_used={r['num_candidates_used']}"
        )
        if not r["prepare_ok"] and r["prepare_error"]:
            print(f"[{label}] prepare_error={r['prepare_error']}")
        if not r["auto_prune_ok"] and r["auto_prune_error"]:
            print(f"[{label}] auto_prune_error={r['auto_prune_error']}")

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": {
            "data": args.data,
            "imgsz": args.imgsz,
            "calib_batch": args.calib_batch,
            "calib_max_images": args.calib_max_images,
            "workers": args.workers,
            "device": str(device),
            "target_comp_ratio": args.target_comp_ratio,
            "num_candidates": args.num_candidates,
            "fallback_candidates": args.fallback_candidates,
            "num_reconstruction_samples": args.num_reconstruction_samples,
            "max_op_patch_retries": args.max_op_patch_retries,
            "auto_ignore_regex": args.auto_ignore_regex,
            "auto_safe_conv_only": args.auto_safe_conv_only,
            "models": [{"label": label, "weight": weight} for label, weight in entries],
        },
        "results": results,
        "table_markdown": _table(results),
    }

    json_path = out_dir / "prepare_autoprune_matrix_summary.json"
    md_path = out_dir / "prepare_autoprune_matrix_summary.md"
    json_path.write_text(json.dumps(summary, indent=2))
    md_path.write_text(summary["table_markdown"] + "\n")

    print("\n=== Matrix Summary ===")
    print(summary["table_markdown"])
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")


if __name__ == "__main__":
    main()
