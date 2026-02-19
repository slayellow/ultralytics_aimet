# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ultralytics.nn.modules import C2PSA, C2f
from ultralytics.nn.modules.block import A2C2f
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel


def _copy_layer_metadata(src: nn.Module, dst: nn.Module) -> None:
    """Preserve Ultralytics parse_model metadata attached to top-level layers."""
    for attr in ("i", "f", "type", "np"):
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))


class AimetCompatibleC2f(nn.Module):
    """C2f equivalent that avoids Tensor tuple/list unpacking in forward."""

    def __init__(self, module: C2f):
        super().__init__()
        self.c = module.c
        self.cv1 = module.cv1
        self.cv2 = module.cv2
        self.m = module.m
        _copy_layer_metadata(module, self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        y0 = y[:, : self.c].contiguous()
        y1 = y[:, self.c :].contiguous()
        outs = [y0, y1]
        for block in self.m:
            y1 = block(y1).contiguous()
            outs.append(y1)
        return self.cv2(torch.cat(outs, 1).contiguous())


class AimetCompatibleC2PSA(nn.Module):
    """C2PSA equivalent that avoids Tensor tuple unpacking in forward."""

    def __init__(self, module: C2PSA):
        super().__init__()
        self.c = module.c
        self.cv1 = module.cv1
        self.cv2 = module.cv2
        self.m = module.m
        _copy_layer_metadata(module, self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        a = y[:, : self.c].contiguous()
        b = y[:, self.c :].contiguous()
        b = self.m(b).contiguous()
        return self.cv2(torch.cat((a, b), 1).contiguous())


class AimetCompatibleA2C2f(nn.Module):
    """A2C2f equivalent that avoids generator/list proxy patterns during tracing."""

    def __init__(self, module: A2C2f):
        super().__init__()
        self.cv1 = module.cv1
        self.cv2 = module.cv2
        self.gamma = module.gamma
        self.m = module.m
        _copy_layer_metadata(module, self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x).contiguous()
        outs = [y]
        for block in self.m:
            y = block(y).contiguous()
            outs.append(y)
        y = self.cv2(torch.cat(outs, 1).contiguous())
        if self.gamma is not None:
            return x + self.gamma.view(-1, self.gamma.shape[0], 1, 1) * y
        return y


def _merge_counts(dst: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + v


def _copy_runtime_attrs(
    src: DetectionModel, dst: DetectionModel, model_path: str | Path | None = None
) -> None:
    """Copy runtime metadata required by Ultralytics train/val/export flows."""
    for attr in ("task", "nc", "criterion", "yaml_file"):
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))

    if hasattr(src, "args"):
        args = getattr(src, "args")
        if isinstance(args, dict):
            dst.args = deepcopy(args)
        else:
            dst.args = args

    if hasattr(src, "names"):
        names = getattr(src, "names")
        dst.names = deepcopy(names) if isinstance(names, dict) else names

    src_pt_path = getattr(src, "pt_path", None)
    if src_pt_path is not None:
        dst.pt_path = src_pt_path
    elif model_path is not None:
        dst.pt_path = str(model_path)


def _normalize_yaml_for_detection_ctor(yaml: dict[str, Any]) -> dict[str, Any]:
    """Normalize checkpoint-derived yaml to be compatible with current DetectionModel parser."""
    out = deepcopy(yaml)
    for section in ("backbone", "head"):
        rows = out.get(section)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not (isinstance(row, list) and len(row) >= 4):
                continue
            module_name = row[2]
            args = row[3]
            # yolo26 checkpoints may store SPPF args like [c2, 5, 3, True], while this parser expects [c2, 5].
            if module_name == "SPPF" and isinstance(args, list) and len(args) > 2:
                row[3] = args[:2]
    return out


def replace_modules_for_aimet(module: nn.Module) -> dict[str, int]:
    """Replace modules that typically break FX/JIT tracing used by AIMET preparation."""
    replaced: dict[str, int] = {}
    for name, child in list(module.named_children()):
        wrapped = None
        if isinstance(child, C2PSA):
            wrapped = AimetCompatibleC2PSA(child)
        elif isinstance(child, A2C2f):
            wrapped = AimetCompatibleA2C2f(child)
        elif isinstance(child, C2f):
            wrapped = AimetCompatibleC2f(child)

        if wrapped is not None:
            setattr(module, name, wrapped)
            cls_name = type(wrapped).__name__
            replaced[cls_name] = replaced.get(cls_name, 0) + 1
            continue

        _merge_counts(replaced, replace_modules_for_aimet(child))
    return replaced


class AimetCompatibleDetectionModel(DetectionModel):
    """DetectionModel variant with AIMET-friendly inner blocks and trace wrapper."""

    def __init__(self, cfg: str | dict, ch: int = 3, nc: int | None = None, verbose: bool = True):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self._validate_detect_head()
        self.aimet_replace_stats = replace_modules_for_aimet(self.model)
        self.aimet_replaced_count = sum(self.aimet_replace_stats.values())

    def _validate_detect_head(self) -> None:
        head = self.model[-1]
        if not isinstance(head, Detect):
            raise RuntimeError(
                "AimetCompatibleDetectionModel currently supports YOLO detect heads only. "
                f"Found head type: {type(head).__name__}"
            )

    @staticmethod
    def _resolve_from(from_spec: Any, x: torch.Tensor, cached: list[torch.Tensor | None]) -> Any:
        if isinstance(from_spec, int):
            return x if from_spec == -1 else cached[from_spec]
        return [x if j == -1 else cached[j] for j in from_spec]

    def _forward_to_head_inputs(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Run backbone+neck and return feature list consumed by detect head."""
        cached: list[torch.Tensor | None] = []
        for m in self.model[:-1]:
            layer_input = x if m.f == -1 else self._resolve_from(m.f, x, cached)
            x = m(layer_input)
            cached.append(x if m.i in self.save else None)

        head = self.model[-1]
        if head.f == -1:
            return [x]
        head_inputs = self._resolve_from(head.f, x, cached)
        return head_inputs if isinstance(head_inputs, list) else [head_inputs]

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        if profile or visualize or embed is not None:
            raise ValueError("AIMET-compatible model disables profile/visualize/embed in _predict_once().")
        head_inputs = self._forward_to_head_inputs(x)
        return self.model[-1](head_inputs)

    def to_aimet_trace_wrapper(self) -> "AimetDetectTraceWrapper":
        return AimetDetectTraceWrapper(self)


class AimetDetectTraceWrapper(nn.Module):
    """Trace/export wrapper that returns fixed-structure head logits for AIMET prepare_model."""

    def __init__(self, model: AimetCompatibleDetectionModel):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feats = self.model._forward_to_head_inputs(x)
        head = self.model.model[-1]
        if not hasattr(head, "cv2") or not hasattr(head, "cv3"):
            raise RuntimeError(f"Unsupported detect head for AIMET trace wrapper: {type(head).__name__}")

        outputs: list[torch.Tensor] = []
        for i in range(min(len(feats), len(head.cv2), len(head.cv3))):
            p_box = head.cv2[i](feats[i])
            p_cls = head.cv3[i](feats[i])
            outputs.append(torch.cat((p_box, p_cls), 1).contiguous())
        return tuple(outputs)


def build_aimet_compatible_detection_model(
    model_path: str | Path | None = None,
    seed_model: DetectionModel | None = None,
    verbose: bool = False,
) -> AimetCompatibleDetectionModel:
    """Create an AIMET-friendly detection model from a checkpoint path or an existing seed model."""
    if seed_model is None:
        if model_path is None:
            raise ValueError("Either model_path or seed_model must be provided.")
        from ultralytics import YOLO

        seed_model = YOLO(str(model_path)).model

    if not isinstance(seed_model, DetectionModel):
        raise TypeError(f"Expected DetectionModel seed, got {type(seed_model).__name__}")

    yaml = _normalize_yaml_for_detection_ctor(seed_model.yaml)
    nc = yaml["nc"] if isinstance(yaml, dict) and "nc" in yaml else getattr(seed_model, "nc", None)
    model = AimetCompatibleDetectionModel(cfg=yaml, ch=3, nc=nc, verbose=verbose)
    model.load(seed_model)
    _copy_runtime_attrs(seed_model, model, model_path=model_path)
    return model


class AimetCompatibleYOLO11nModel(AimetCompatibleDetectionModel):
    """Backward-compatible alias used by previous scripts."""
