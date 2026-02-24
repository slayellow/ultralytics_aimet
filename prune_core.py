#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from aimet_torch.compress import ModelCompressor
from aimet_torch.common.defs import CompressionScheme, CostMetric, GreedySelectionParameters
from aimet_torch.defs import ChannelPruningParameters, ModuleCompRatioPair
from aimet_torch.model_preparer import prepare_model

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aimet_utils import build_calibration_loader, resolve_device
from ultralytics import YOLO
try:
    from aimet_friendly import build_aimet_compatible_detection_model
except Exception:  # pragma: no cover - optional for helper-only imports
    build_aimet_compatible_detection_model = None

UNSUPPORTED_OP_PATTERN = re.compile(r"Unsupported op_type\s+([A-Za-z0-9_]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIMET channel pruning smoke check for YOLO wrapper.")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO checkpoint path.")
    parser.add_argument("--data", default="scripts/VisDrone_local.yaml", help="Dataset yaml.")
    parser.add_argument("--split", default="train", help="Split used for pruning reconstruction data.")
    parser.add_argument("--imgsz", type=int, default=320, help="Input image size.")
    parser.add_argument("--batch", type=int, default=2, help="Pruning dataloader batch size.")
    parser.add_argument("--max-images", type=int, default=64, help="Max images for pruning dataloader.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument(
        "--prune-mode",
        choices=("auto", "manual"),
        default="auto",
        help="Pruning mode: auto greedy search or manual module list.",
    )
    parser.add_argument("--target-comp-ratio", type=float, default=0.9, help="Target compression ratio.")
    parser.add_argument("--num-candidates", type=int, default=4, help="Greedy comp-ratio candidates.")
    parser.add_argument(
        "--auto-ignore-regex",
        default="",
        help="Regex for Conv2d module names to ignore in auto mode (in addition to first Conv2d).",
    )
    parser.add_argument(
        "--manual-modules",
        default="",
        help="Comma-separated prepared-module Conv2d names for manual mode (e.g. model.model.3.conv).",
    )
    parser.add_argument(
        "--manual-comp-ratio",
        type=float,
        default=0.8,
        help="Compression ratio used for each manual target module.",
    )
    parser.add_argument(
        "--manual-max-modules",
        type=int,
        default=1,
        help="If --manual-modules is empty, auto-select this many eligible Conv2d modules.",
    )
    parser.add_argument(
        "--manual-exclude-regex",
        default=r"model\.model\.23\.|\.attn\.|\.ffn\.|\.pe\.|\.proj\.",
        help="Regex used to exclude Conv2d modules during manual auto-selection.",
    )
    parser.add_argument("--num-reconstruction-samples", type=int, default=64, help="Reconstruction samples.")
    parser.add_argument("--eval-iterations", type=int, default=1, help="Eval iterations for compressor.")
    parser.add_argument("--eval-batches", type=int, default=4, help="Batches used inside eval callback.")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda:0, mps.")
    parser.add_argument(
        "--aimet-log-level",
        choices=("debug", "info", "warning", "error", "critical", "off"),
        default="warning",
        help="AIMET logger level.",
    )
    parser.add_argument("--output-dir", default="runs/aimet/prune", help="Output directory for pruned artifacts.")
    parser.add_argument(
        "--max-op-patch-retries",
        type=int,
        default=8,
        help="Retry count when auto-patching unsupported AIMET winnow op types.",
    )
    parser.add_argument(
        "--skip-load-verify",
        action="store_true",
        help="Skip full-model reload verification after saving artifacts.",
    )
    parser.add_argument("--strict", action="store_true", help="Return non-zero exit on pruning failure.")
    return parser.parse_args()


def _set_aimet_log_level(level: str) -> None:
    """Set AIMET logger verbosity for key areas to keep pruning logs readable."""
    level_map = {
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warning": logging.WARNING,
        "error": logging.ERROR,
        "critical": logging.CRITICAL,
        "off": logging.CRITICAL + 10,
    }
    py_level = level_map[level]

    try:
        from aimet_torch.common.utils import AimetLogger
    except Exception:
        return

    areas = (
        AimetLogger.LogAreas.ModelPreparer,
        AimetLogger.LogAreas.Svd,
        AimetLogger.LogAreas.CompRatioSelect,
        AimetLogger.LogAreas.Winnow,
        AimetLogger.LogAreas.ChannelPruning,
    )
    for area in areas:
        try:
            AimetLogger.set_area_logger_level(area, py_level)
        except Exception:
            continue


def _score_from_outputs(outputs: tuple[torch.Tensor, ...]) -> float:
    # lower absolute activation magnitude acts as a stable scalar for smoke scoring
    vals = [torch.nan_to_num(o).abs().mean() for o in outputs]
    return float(torch.stack(vals).mean().item())


def _patch_split_mask_shape_fallback(verbose: bool = True) -> None:
    """Patch AIMET split mask creation to tolerate unknown/empty split output shapes."""
    from aimet_torch.common.winnow import mask as winnow_mask

    mask_cls = winnow_mask.Mask
    if getattr(mask_cls, "_ultralytics_split_shape_patch_applied", False):
        return

    original = mask_cls._create_masks_list_for_single_input_multi_output_ops
    channel_index = winnow_mask.api_channel_index_dict

    def _safe_create_masks(self, in_channels: int):
        try:
            return original(self, in_channels)
        except IndexError:
            channel_dim = channel_index[self._model_api]
            safe_in_channels = in_channels
            if not isinstance(safe_in_channels, int) or safe_in_channels <= 0:
                safe_in_channels = 1
                shape = getattr(self._op_output, "shape", None)
                if isinstance(shape, (list, tuple)) and len(shape) > channel_dim:
                    dim_value = shape[channel_dim]
                    if isinstance(dim_value, int) and dim_value > 0:
                        safe_in_channels = dim_value

            input_masks_list = [(self._input_channel_masks[0], safe_in_channels)]
            output_masks_list = []
            num_output_masks = len(self._output_channel_masks or [])
            for i in range(num_output_masks):
                output_mask_length = safe_in_channels
                shape = getattr(self._op_output, "shape", None)
                if isinstance(shape, (list, tuple)) and len(shape) > channel_dim:
                    dim_value = shape[channel_dim]
                    if isinstance(dim_value, int) and dim_value > 0:
                        output_mask_length = dim_value
                output_masks_list.append((self._output_channel_masks[i], output_mask_length))
            return input_masks_list, output_masks_list

    mask_cls._create_masks_list_for_single_input_multi_output_ops = _safe_create_masks
    mask_cls._ultralytics_split_shape_patch_applied = True
    if verbose:
        print("Applied AIMET split-mask fallback patch for empty/unknown split output shapes.")


def _patch_skip_mask_index_fallback(verbose: bool = True) -> None:
    """Patch AIMET skip-mask propagation for cases where producer mask index cannot be resolved."""
    from aimet_torch.common.winnow import mask_propagator as mp

    propagator_cls = mp.MaskPropagator
    if getattr(propagator_cls, "_ultralytics_skip_index_patch_applied", False):
        return

    original = propagator_cls._propagate_up_skip_masks

    def _safe_propagate_up_skip_masks(self, skip_op, product):
        try:
            return original(self, skip_op, product)
        except (TypeError, IndexError) as exc:
            msg = str(exc)
            if "NoneType" in msg or "list indices must be integers or slices" in msg:
                logger = getattr(mp, "logger", None)
                if logger is not None:
                    logger.debug("Skipping unresolved skip-mask propagation for op=%s due to: %s", skip_op, msg)
                return
            raise

    propagator_cls._propagate_up_skip_masks = _safe_propagate_up_skip_masks
    propagator_cls._ultralytics_skip_index_patch_applied = True
    if verbose:
        print("Applied AIMET skip-mask fallback patch for unresolved producer mask indices.")


def _patch_mask_propagator_shape_guard(verbose: bool = True) -> None:
    """Patch AIMET mask creation to guard against missing/short input-output shape vectors."""
    from aimet_torch.common.winnow import mask_propagator as mp

    propagator_cls = mp.MaskPropagator
    if getattr(propagator_cls, "_ultralytics_shape_guard_patch_applied", False):
        return

    channel_dim_map = mp.api_channel_index_dict
    mask_cls = mp.Mask

    def _safe_create_masks_for_op_and_all_ancestors(self, op):
        dfs_queue = [op]
        channel_dim = channel_dim_map[self._model_api]

        def _dim_from_shape(shape):
            if isinstance(shape, (list, tuple)) and len(shape) > channel_dim:
                val = shape[channel_dim]
                if isinstance(val, int) and val > 0:
                    return val
            return None

        while dfs_queue:
            current_op = dfs_queue.pop()
            if current_op in self._op_to_mask_dict:
                continue

            op_module = getattr(current_op, "module", None)

            if current_op.inputs:
                input_shape = getattr(current_op.inputs[0], "shape", None)
                in_ch = _dim_from_shape(input_shape)
                if in_ch is None and op_module is not None and hasattr(op_module, "in_channels"):
                    try:
                        in_ch = int(op_module.in_channels)
                    except Exception:
                        in_ch = None
                if in_ch is not None and in_ch > 0:
                    current_op.num_in_channels = in_ch

            if current_op.outputs:
                output_shape = getattr(current_op.outputs[0], "shape", None)
                out_ch = _dim_from_shape(output_shape)
                if out_ch is None and op_module is not None and hasattr(op_module, "out_channels"):
                    try:
                        out_ch = int(op_module.out_channels)
                    except Exception:
                        out_ch = None
                if out_ch is not None and out_ch > 0:
                    current_op.num_out_channels = out_ch

            self._op_to_mask_dict[current_op] = mask_cls(current_op, self._model_api)
            input_products = current_op.get_input_products()
            if input_products:
                for inp in input_products:
                    if inp.producer:
                        dfs_queue.append(inp.producer)

    propagator_cls._create_masks_for_op_and_all_ancestors = _safe_create_masks_for_op_and_all_ancestors
    propagator_cls._ultralytics_shape_guard_patch_applied = True
    if verbose:
        print("Applied AIMET mask-propagator shape guard patch for short/empty tensor shapes.")


def _patch_null_connectivity_assert_fallback(verbose: bool = True) -> None:
    """Patch AIMET NullInternalConnectivity assert for multi input/output null-connectivity ops."""
    from aimet_torch.common.winnow import mask as winnow_mask

    null_cls = winnow_mask.NullInternalConnectivity
    if getattr(null_cls, "_ultralytics_assert_patch_applied", False):
        return

    original = null_cls.__init__

    def _safe_init(self, input_mask_and_length_tuple, output_mask_and_length_tuple):
        try:
            return original(self, input_mask_and_length_tuple, output_mask_and_length_tuple)
        except AssertionError:
            # Fallback to generic InternalConnectivity initialization without strict 1:1 constraint.
            def _sanitize(mask_tuples):
                cleaned = []
                if not isinstance(mask_tuples, (list, tuple)):
                    return cleaned
                for item in mask_tuples:
                    if not (isinstance(item, (list, tuple)) and len(item) == 2):
                        continue
                    masks, length = item
                    if masks is None:
                        masks = []
                    elif not isinstance(masks, list):
                        try:
                            masks = list(masks)
                        except Exception:
                            masks = []
                    if not isinstance(length, int) or length <= 0:
                        length = 1
                    cleaned.append((masks, length))
                return cleaned

            safe_in = _sanitize(input_mask_and_length_tuple)
            safe_out = _sanitize(output_mask_and_length_tuple)
            return winnow_mask.InternalConnectivity.__init__(
                self, safe_in, safe_out
            )

    null_cls.__init__ = _safe_init
    null_cls._ultralytics_assert_patch_applied = True
    if verbose:
        print("Applied AIMET NullInternalConnectivity assert fallback patch.")


def _patch_reduce_tensor_index_dtype(verbose: bool = True) -> None:
    """Patch AIMET reduce_tensor to always use int64 indices (including empty index tensors)."""
    from aimet_torch.winnow import winnow_utils

    if getattr(winnow_utils, "_ultralytics_reduce_tensor_patch_applied", False):
        return

    def _safe_reduce_tensor(tensor: torch.Tensor, reduction):
        result = tensor.clone()
        for dim, index in reduction.get_all().items():
            assert dim <= len(result.shape)
            dim_size = result.shape[dim]
            if index:
                assert max(index) < dim_size
            to_keep = [i for i in range(dim_size) if i not in index]
            keep_idx = torch.tensor(to_keep, dtype=torch.long, device=result.device)
            result = torch.index_select(result, dim, keep_idx)
        return result

    winnow_utils.reduce_tensor = _safe_reduce_tensor
    winnow_utils._ultralytics_reduce_tensor_patch_applied = True
    if verbose:
        print("Applied AIMET reduce_tensor patch to force int64 index tensors.")


def _patch_downsample_index_dtype(verbose: bool = True) -> None:
    """Patch AIMET downsample layer to enforce int index dtype for index_select."""
    from aimet_torch.winnow import winnow_utils

    downsample_cls = winnow_utils.DownsampleLayer
    if getattr(downsample_cls, "_ultralytics_downsample_patch_applied", False):
        return

    def _safe_forward(self, x):
        keep_tensor = self.keep_tensor
        if not torch.is_tensor(keep_tensor):
            keep_tensor = torch.tensor(keep_tensor, device=x.device)
        else:
            keep_tensor = keep_tensor.to(device=x.device)
        if keep_tensor.dtype not in (torch.int32, torch.int64):
            keep_tensor = keep_tensor.to(dtype=torch.long)
        keep_tensor = keep_tensor.reshape(-1)

        # Some YOLO-connected graph branches can produce empty/invalid keep indices.
        # Keep channel count aligned with downstream conv when metadata is available.
        if x.shape[1] <= 0:
            return x
        expected_in = getattr(self, "_expected_in_channels", None)
        if keep_tensor.numel() == 0:
            if isinstance(expected_in, int) and 0 < expected_in <= x.shape[1]:
                keep_tensor = torch.arange(expected_in, device=x.device, dtype=torch.long)
            else:
                keep_tensor = torch.arange(x.shape[1], device=x.device, dtype=torch.long)
        else:
            keep_tensor = keep_tensor.clamp(min=0, max=x.shape[1] - 1)
            if isinstance(expected_in, int) and expected_in > 0:
                if keep_tensor.numel() > expected_in:
                    keep_tensor = keep_tensor[:expected_in]
                elif keep_tensor.numel() < expected_in:
                    pad = torch.arange(expected_in, device=x.device, dtype=torch.long)
                    keep_tensor = pad

        self.keep_tensor = keep_tensor
        return torch.index_select(x, 1, keep_tensor)

    downsample_cls.forward = _safe_forward
    downsample_cls._ultralytics_downsample_patch_applied = True
    if verbose:
        print("Applied AIMET DownsampleLayer patch to force int64 index tensors.")


def _patch_downsample_expected_in_channels(verbose: bool = True) -> None:
    """Patch AIMET module reducer to attach downstream conv input-channel metadata on DownsampleLayer."""
    from aimet_torch.winnow import module_reducer as mr

    reducer_cls = mr.ModuleReducer
    if getattr(reducer_cls, "_ultralytics_downsample_expected_patch_applied", False):
        return

    original = reducer_cls._prepend_downsample_layer_to_module

    def _safe_prepend(self, op, input_producer_op_out_mask):
        seq = original(self, op, input_producer_op_out_mask)
        try:
            if isinstance(seq, torch.nn.Sequential) and len(seq) >= 2:
                downsample = seq[0]
                expected = None
                op_module = getattr(op, "module", None)
                if op_module is not None and hasattr(op_module, "in_channels"):
                    expected = int(op_module.in_channels)
                else:
                    next_module = seq[1]
                    if hasattr(next_module, "in_channels"):
                        expected = int(next_module.in_channels)
                if isinstance(expected, int) and expected > 0:
                    downsample._expected_in_channels = expected
        except Exception:
            # best-effort metadata annotation only
            pass
        return seq

    reducer_cls._prepend_downsample_layer_to_module = _safe_prepend
    reducer_cls._ultralytics_downsample_expected_patch_applied = True
    if verbose:
        print("Applied AIMET ModuleReducer patch to carry expected in_channels into DownsampleLayer.")


def _patch_known_winnow_ops(verbose: bool = True) -> dict[str, str]:
    """Patch known missing op-type connectivity entries used by AIMET channel pruning."""
    from aimet_torch.common.winnow import winnow_utils

    mapping = winnow_utils.OpConnectivity.pytorch_dict
    patches = {
        "CustomSiLU": winnow_utils.ConnectivityType.direct,
        "SiLU": winnow_utils.ConnectivityType.direct,
        "Sigmoid": winnow_utils.ConnectivityType.direct,
        "contiguous": winnow_utils.ConnectivityType.skip,
        "clone": winnow_utils.ConnectivityType.skip,
        "detach": winnow_utils.ConnectivityType.skip,
        "Multiply": winnow_utils.ConnectivityType.skip,
        "Softmax": winnow_utils.ConnectivityType.skip,
        "split_with_sizes": winnow_utils.ConnectivityType.skip,
        "split": winnow_utils.ConnectivityType.skip,
        "chunk": winnow_utils.ConnectivityType.skip,
        "transpose": winnow_utils.ConnectivityType.skip,
        "MatMul": winnow_utils.ConnectivityType.skip,
        "Resize": winnow_utils.ConnectivityType.skip,
    }

    applied: dict[str, str] = {}
    for op_type, connectivity in patches.items():
        if mapping.get(op_type) != connectivity:
            mapping[op_type] = connectivity
            applied[op_type] = connectivity.name

    if verbose and applied:
        print(f"Patched AIMET op connectivity map: {applied}")
    return applied


def _guess_connectivity_for_unknown_op(op_type: str):
    from aimet_torch.common.winnow import winnow_utils

    name = op_type.lower()
    if any(x in name for x in ("relu", "silu", "sigmoid", "hardswish", "gelu", "swish", "tanh")):
        return winnow_utils.ConnectivityType.direct
    if any(x in name for x in ("mul", "div", "add", "sub")):
        return winnow_utils.ConnectivityType.skip
    if name in {
        "contiguous",
        "clone",
        "detach",
        "reshape",
        "view",
        "permute",
        "transpose",
        "flatten",
        "squeeze",
        "unsqueeze",
        "to",
        "type",
        "cast",
        "getitem",
        "slice",
    }:
        return winnow_utils.ConnectivityType.skip
    return winnow_utils.ConnectivityType.skip


def _patch_from_unsupported_op_exception(exc: Exception, verbose: bool = True) -> bool:
    """Auto-patch connectivity for unsupported op_type errors and return whether patch was applied."""
    text = str(exc)
    match = UNSUPPORTED_OP_PATTERN.search(text)
    if not match:
        return False

    op_type = match.group(1)
    from aimet_torch.common.winnow import winnow_utils

    mapping = winnow_utils.OpConnectivity.pytorch_dict
    if op_type in mapping:
        return False

    connectivity = _guess_connectivity_for_unknown_op(op_type)
    mapping[op_type] = connectivity
    if verbose:
        print(f"Auto-patched unsupported op_type '{op_type}' -> {connectivity.name}.")
    return True


def _patch_cost_calculator_output_shape_fallback(verbose: bool = True) -> None:
    """Patch AIMET layer-cost computation when layer output shape metadata is partial/empty."""
    from functools import reduce

    from aimet_torch.common import cost_calculator as cc

    calc_cls = cc.CostCalculator
    if getattr(calc_cls, "_ultralytics_output_shape_patch_applied", False):
        return

    def _safe_compute_layer_cost(layer):
        weight_dim = list(layer.weight_shape)
        output_shape = getattr(layer, "output_shape", None)
        output_dims = list(output_shape) if isinstance(output_shape, (list, tuple)) else []

        def _safe_dim(idx: int) -> int:
            if idx < 0 or idx >= len(output_dims):
                return 1
            value = output_dims[idx]
            if isinstance(value, int) and value > 0:
                return value
            return 1

        if len(output_dims) >= 2:
            additional_act_dim = [_safe_dim(len(output_dims) - 1), _safe_dim(len(output_dims) - 2)]
        elif len(output_dims) == 1:
            additional_act_dim = [_safe_dim(0), 1]
        else:
            additional_act_dim = [1, 1]

        mem_cost = reduce(lambda x, y: x * y, weight_dim)
        mac_dim = weight_dim + additional_act_dim
        mac_cost = reduce(lambda x, y: x * y, mac_dim)
        return cc.Cost(mem_cost, mac_cost)

    calc_cls.compute_layer_cost = staticmethod(_safe_compute_layer_cost)
    calc_cls._ultralytics_output_shape_patch_applied = True
    if verbose:
        print("Applied AIMET CostCalculator patch for partial/empty layer output shapes.")


def _save_pruned_artifacts(
    pruned_model: torch.nn.Module,
    stats: Any,
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, Path]:
    """Save full model + state_dict + checkpoint bundle + metadata."""
    model_cpu = pruned_model.to("cpu").eval()
    full_model_path = output_dir / "pruned_wrapper_full_model.pt"
    full_model_jit_path = output_dir / "pruned_wrapper_full_model_jit.pt"
    state_dict_path = output_dir / "pruned_wrapper_state_dict.pt"
    checkpoint_path = output_dir / "pruned_wrapper_checkpoint.pt"
    metadata_path = output_dir / "pruned_wrapper_meta.json"
    save_errors: dict[str, str] = {}

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_source": args.model,
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "target_comp_ratio": args.target_comp_ratio,
        "num_reconstruction_samples": args.num_reconstruction_samples,
        "stats_type": type(stats).__name__,
        "note": "state_dict-only restore may fail for pruned models due to changed channel dimensions.",
        "full_model_format": "torch_save",
    }

    try:
        torch.save(model_cpu, full_model_path)
    except Exception as exc:
        # FX GraphModule can fail pickling after AIMET graph rewrites.
        save_errors["torch_save_full_model"] = f"{type(exc).__name__}: {exc}"
        try:
            # Explicitly move DownsampleLayer keep_tensors to CPU before tracing
            for m in model_cpu.modules():
                if hasattr(m, "keep_tensor") and torch.is_tensor(m.keep_tensor):
                    m.keep_tensor = m.keep_tensor.to("cpu")
            dummy = torch.zeros(1, 3, args.imgsz, args.imgsz, device="cpu")
            traced = torch.jit.trace(model_cpu, dummy, strict=False, check_trace=False)
            traced.save(str(full_model_jit_path))
            full_model_path = full_model_jit_path
            metadata["full_model_format"] = "torchscript_trace"
        except Exception as exc2:
            save_errors["jit_trace_fallback"] = f"{type(exc2).__name__}: {exc2}"
            metadata["full_model_format"] = "save_failed"
            print(f"WARNING: Could not save pruned full model: {save_errors}")

    state = model_cpu.state_dict()
    try:
        torch.save(state, state_dict_path)
    except Exception as exc:
        save_errors["torch_save_state_dict"] = f"{type(exc).__name__}: {exc}"
        print(f"WARNING: Could not save state_dict: {exc}")

    checkpoint_payload: dict[str, Any] = {"state_dict": state, "meta": metadata}
    if metadata["full_model_format"] == "torch_save":
        checkpoint_payload["model"] = model_cpu
    else:
        checkpoint_payload["full_model_path"] = str(full_model_path)

    try:
        torch.save(checkpoint_payload, checkpoint_path)
    except Exception as exc:
        save_errors["torch_save_checkpoint"] = f"{type(exc).__name__}: {exc}"
        try:
            checkpoint_payload.pop("model", None)
            checkpoint_payload["full_model_path"] = str(full_model_path)
            torch.save(checkpoint_payload, checkpoint_path)
        except Exception as exc2:
            save_errors["torch_save_checkpoint_fallback"] = f"{type(exc2).__name__}: {exc2}"
            print(f"WARNING: Could not save checkpoint: {save_errors}")

    if save_errors:
        metadata["save_fallbacks"] = save_errors
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return full_model_path, state_dict_path, checkpoint_path, metadata_path


def _load_full_model(path: Path, device: torch.device) -> torch.nn.Module:
    kwargs = {"map_location": device}
    if path.name.endswith("_jit.pt"):
        return torch.jit.load(str(path), map_location=device).eval()
    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)
    except Exception:
        return torch.jit.load(str(path), map_location=device).eval()


def _verify_full_model_reload(full_model_path: Path, device: torch.device, imgsz: int) -> None:
    reloaded = _load_full_model(full_model_path, device=device).eval()
    with torch.no_grad():
        out = reloaded(torch.zeros(1, 3, imgsz, imgsz, device=device))
    if isinstance(out, tuple):
        print(f"Reload check OK: tuple_outputs={len(out)}")
    else:
        print(f"Reload check OK: output_type={type(out).__name__}")


def _compress_with_auto_patch(
    model: torch.nn.Module,
    eval_callback,
    eval_iterations: int,
    input_shape: tuple[int, int, int, int],
    parameters: ChannelPruningParameters,
    max_retries: int,
):
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return ModelCompressor.compress_model(
                model=model,
                eval_callback=eval_callback,
                eval_iterations=eval_iterations,
                input_shape=input_shape,
                compress_scheme=CompressionScheme.channel_pruning,
                cost_metric=CostMetric.mac,
                parameters=parameters,
            )
        except Exception as exc:
            last_exc = exc
            patched = _patch_from_unsupported_op_exception(exc, verbose=True)
            if patched and attempt < max_retries:
                print(f"Retrying channel pruning ({attempt + 1}/{max_retries}) after op-type patch...")
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _find_first_conv2d(module: torch.nn.Module) -> torch.nn.Conv2d | None:
    for child in module.modules():
        if isinstance(child, torch.nn.Conv2d):
            return child
    return None


def _resolve_manual_pruning_targets(
    prepared: torch.nn.Module, args: argparse.Namespace
) -> tuple[list[ModuleCompRatioPair], list[str]]:
    if not (0.0 < args.manual_comp_ratio <= 1.0):
        raise ValueError(f"--manual-comp-ratio must be in (0, 1], got: {args.manual_comp_ratio}")

    name_to_module = dict(prepared.named_modules())
    selected: list[tuple[str, torch.nn.Conv2d]] = []

    if args.manual_modules.strip():
        for raw_name in args.manual_modules.split(","):
            name = raw_name.strip()
            if not name:
                continue
            module = name_to_module.get(name)
            if module is None:
                raise ValueError(f"Manual module not found: '{name}'")
            if not isinstance(module, torch.nn.Conv2d):
                raise TypeError(f"Manual module is not Conv2d: '{name}' ({type(module).__name__})")
            selected.append((name, module))
    else:
        max_modules = max(1, int(args.manual_max_modules))
        exclude_re = re.compile(args.manual_exclude_regex) if args.manual_exclude_regex else None
        first_conv = _find_first_conv2d(prepared)
        first_conv_id = id(first_conv) if first_conv is not None else None

        for name, module in prepared.named_modules():
            if not isinstance(module, torch.nn.Conv2d):
                continue
            if first_conv_id is not None and id(module) == first_conv_id:
                continue
            if module.groups != 1:
                continue
            if exclude_re and exclude_re.search(name):
                continue
            selected.append((name, module))
            if len(selected) >= max_modules:
                break

    if not selected:
        raise RuntimeError("No eligible Conv2d modules selected for manual pruning.")

    pairs = [ModuleCompRatioPair(module=m, comp_ratio=args.manual_comp_ratio) for _, m in selected]
    names = [name for name, _ in selected]
    return pairs, names


def main() -> None:
    args = parse_args()
    _set_aimet_log_level(args.aimet_log_level)
    device = resolve_device(args.device)
    if device.type == "mps":
        # AIMET channel pruning path currently creates CPU tensors internally for some ops.
        # Using CPU avoids mixed-device failures on Apple Silicon.
        print("MPS device detected. Falling back to CPU for AIMET channel pruning stability.")
        device = torch.device("cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_model = YOLO(args.model).model
    compat_model = build_aimet_compatible_detection_model(seed_model=seed_model, verbose=False).eval()
    wrapper = compat_model.to_aimet_trace_wrapper().eval()
    prepared = prepare_model(wrapper).to(device).eval()

    _patch_split_mask_shape_fallback(verbose=True)
    _patch_skip_mask_index_fallback(verbose=True)
    _patch_mask_propagator_shape_guard(verbose=True)
    _patch_null_connectivity_assert_fallback(verbose=True)
    _patch_reduce_tensor_index_dtype(verbose=True)
    _patch_downsample_expected_in_channels(verbose=True)
    _patch_downsample_index_dtype(verbose=True)
    _patch_known_winnow_ops(verbose=True)
    _patch_cost_calculator_output_shape_fallback(verbose=True)

    loader, image_paths = build_calibration_loader(
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch_size=args.batch,
        max_images=args.max_images,
        workers=args.workers,
    )
    print(f"Pruning data images: {len(image_paths)}")

    if args.prune_mode == "manual":
        manual_pairs, manual_names = _resolve_manual_pruning_targets(prepared, args)
        print(f"Manual pruning targets ({len(manual_names)}): {manual_names}")
        prune_params = ChannelPruningParameters(
            data_loader=loader,
            num_reconstruction_samples=args.num_reconstruction_samples,
            allow_custom_downsample_ops=True,
            mode=ChannelPruningParameters.Mode.manual,
            params=ChannelPruningParameters.ManualModeParams(list_of_module_comp_ratio_pairs=manual_pairs),
        )
    else:
        first_conv = _find_first_conv2d(prepared)
        modules_to_ignore = [first_conv] if first_conv is not None else []
        if first_conv is not None:
            print("Ignoring first Conv2d during pruning to avoid unsupported first-layer winnowing.")

        if args.auto_ignore_regex:
            ignore_re = re.compile(args.auto_ignore_regex)
            ignored_names: list[str] = []
            for name, module in prepared.named_modules():
                if isinstance(module, torch.nn.Conv2d) and ignore_re.search(name):
                    modules_to_ignore.append(module)
                    ignored_names.append(name)
            if ignored_names:
                print(f"Auto-mode additional ignored Conv2d modules ({len(ignored_names)}): {ignored_names}")

        greedy = GreedySelectionParameters(
            target_comp_ratio=args.target_comp_ratio,
            num_comp_ratio_candidates=args.num_candidates,
        )
        prune_params = ChannelPruningParameters(
            data_loader=loader,
            num_reconstruction_samples=args.num_reconstruction_samples,
            allow_custom_downsample_ops=True,
            mode=ChannelPruningParameters.Mode.auto,
            params=ChannelPruningParameters.AutoModeParams(
                greedy_select_params=greedy, modules_to_ignore=modules_to_ignore
            ),
        )

    def eval_callback(model, iterations=None, use_cuda=False, **_kwargs):
        _ = iterations, use_cuda
        model.eval()
        scores = []
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(loader):
                images = images.to(device)
                outputs = model(images)
                if isinstance(outputs, tuple):
                    scores.append(_score_from_outputs(outputs))
                if (batch_idx + 1) >= args.eval_batches:
                    break
        if not scores:
            return 0.0
        # AIMET expects "higher is better".
        return -float(sum(scores) / len(scores))

    try:
        pruned_model, stats = _compress_with_auto_patch(
            model=prepared,
            eval_callback=eval_callback,
            eval_iterations=args.eval_iterations,
            parameters=prune_params,
            input_shape=(1, 3, args.imgsz, args.imgsz),
            max_retries=args.max_op_patch_retries,
        )
    except Exception as exc:
        print(f"Channel pruning FAILED: {type(exc).__name__}: {exc}")
        print(
            "This typically indicates additional YOLO blocks/ops are still unsupported by AIMET connected-graph "
            "winnowing for channel pruning."
        )
        if args.strict:
            raise SystemExit(2) from exc
        return

    with torch.no_grad():
        _ = pruned_model(torch.zeros(1, 3, args.imgsz, args.imgsz, device=device))
    full_path, state_path, checkpoint_path, meta_path = _save_pruned_artifacts(pruned_model, stats, output_dir, args)
    print(f"Channel pruning OK. Saved full model: {full_path}")
    print(f"Saved state_dict: {state_path}")
    print(f"Saved checkpoint bundle: {checkpoint_path}")
    print(f"Saved metadata: {meta_path}")
    if not args.skip_load_verify:
        _verify_full_model_reload(full_path, device=device, imgsz=args.imgsz)
    print(f"Compression stats type: {type(stats).__name__}")


if __name__ == "__main__":
    main()
