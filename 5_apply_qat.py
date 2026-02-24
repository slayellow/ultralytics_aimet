#!/usr/bin/env python3
"""Quantization-Aware Training (QAT) for YOLO – fine-tune quantized model to recover accuracy."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import argparse
import json
import os
import sys
import time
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
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.modules.head import Detect
from ultralytics.utils.loss import v8DetectionLoss

from aimet_friendly import build_aimet_compatible_detection_model
from aimet_utils import build_calibration_loader, make_forward_pass_callback, resolve_device

from aimet_torch.model_preparer import prepare_model
from aimet_torch.batch_norm_fold import fold_all_batch_norms
from aimet_torch.common.defs import QuantScheme
from aimet_torch.quantsim import QuantizationSimModel, load_encodings_to_sim

# ── Example 1: QAT from scratch (compute fresh encodings) ──
# python 5_apply_qat.py \
#   --weights runs/visdrone_pipeline/yolov8s_visdrone_e60/weights/best.pt \
#   --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0 \
#   --param-bw 8 --output-bw 8 --calib-max-images 64 \
#   --qat-epochs 10 --qat-lr 1e-5 --output-dir results/qat
#
# ── Example 2: QAT from MMP encodings + export ──
# python 5_apply_qat.py \
#   --weights runs/visdrone_pipeline/yolov8s_visdrone_e60/weights/best.pt \
#   --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0 \
#   --param-bw 8 --output-bw 8 --calib-max-images 64 \
#   --encodings results/mmp/export/mmp_model_torch.encodings \
#   --qat-epochs 10 --qat-lr 1e-5 --export --output-dir results/qat


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="YOLO Quantization-Aware Training (QAT)")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO .pt checkpoint")
    parser.add_argument("--data", type=str, default="scripts/VisDrone_local.yaml", help="Dataset yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=4, help="Training & validation batch size")
    parser.add_argument("--device", type=str, default="0", help="Device (cpu, 0, ...)")

    # Quantization defaults
    parser.add_argument("--scheme", type=str, default="training_range_learning_with_tf_enhanced_init",
                        choices=[
                            "training_range_learning_with_tf_init",
                            "training_range_learning_with_tf_enhanced_init",
                        ],
                        help="QAT quantization scheme")
    parser.add_argument("--param-bw", type=int, default=8, help="Default parameter (weight) bitwidth")
    parser.add_argument("--output-bw", type=int, default=8, help="Default output (activation) bitwidth")
    parser.add_argument("--quant-config", type=str, default=None,
                        help="AIMET QuantSim config preset. None=default.")

    # Encodings (from MMP export)
    parser.add_argument("--encodings", type=str, default=None,
                        help="Path to _torch.encodings file (from MMP/PTQ export). "
                             "If provided, skip compute_encodings and load these instead.")
    parser.add_argument("--mmp-config", type=str, default=None,
                        help="Path to MMP JSON config to apply per-layer bitwidth override after loading encodings.")

    # Calibration (used when --encodings is NOT provided)
    parser.add_argument("--calib-split", type=str, default="train", help="Calibration data split")
    parser.add_argument("--calib-batch", type=int, default=4, help="Calibration batch size")
    parser.add_argument("--calib-max-images", type=int, default=64, help="Max calibration images")
    parser.add_argument("--calib-batches", type=int, default=0,
                        help="Max batches for compute_encodings (0=all)")

    # AIMET pre-processing
    parser.add_argument("--use-bn-folding", action="store_true", help="Apply Batch Norm Folding")

    # QAT training
    parser.add_argument("--qat-epochs", type=int, default=10, help="Number of QAT fine-tuning epochs")
    parser.add_argument("--qat-lr", type=float, default=1e-5, help="QAT learning rate")
    parser.add_argument("--qat-weight-decay", type=float, default=0.0, help="Weight decay for QAT optimizer")
    parser.add_argument("--grad-clip", type=float, default=10.0, help="Gradient clipping max-norm (0=disabled)")
    parser.add_argument("--train-split", type=str, default="train", help="Training data split")
    parser.add_argument("--train-workers", type=int, default=4, help="DataLoader workers for training")
    parser.add_argument("--eval-interval", type=int, default=1, help="Evaluate every N epochs (0=skip)")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Fraction of training data to use (0.0-1.0)")

    # Export
    parser.add_argument("--export", action="store_true", help="Export quantized model (ONNX + encodings)")
    parser.add_argument("--export-prefix", type=str, default="qat_model", help="Export filename prefix")

    # Output
    parser.add_argument("--output-dir", type=str, default="results/qat",
                        help="Output directory for results")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Detect-head inference wrapper (reused from script 4)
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
# mAP50 evaluator  (reused from script 4)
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
        "workers": 0,  # avoid DataLoader multiprocessing deadlock on Windows
    }


def evaluate_map50(model: nn.Module, data: str, imgsz: int, batch: int,
                   device: str) -> float:
    """Run DetectionValidator and return mAP50."""
    validator = DetectionValidator(args=_create_val_args(data, imgsz, batch, device))
    stats = validator(model=model)
    return float(stats["metrics/mAP50(B)"])


# ---------------------------------------------------------------------------
# FX output → v8DetectionLoss pred dict converter
# ---------------------------------------------------------------------------
def fx_output_to_pred_dict(
    raw_output: tuple[torch.Tensor, ...] | torch.Tensor,
    reg_max: int,
    nc: int,
) -> dict[str, torch.Tensor]:
    """Convert FX graph output (tuple of per-scale feature maps) to v8DetectionLoss pred dict.

    FX output: tuple of tensors with shape [B, reg_max*4 + nc, H_i, W_i] per scale.
    Loss expects:
      - boxes: [B, reg_max*4, total_anchors]
      - scores: [B, nc, total_anchors]
      - feats: list of [B, reg_max*4+nc, H_i, W_i] (original feature maps)
    """
    if isinstance(raw_output, torch.Tensor):
        feats = [raw_output]
    else:
        feats = list(raw_output)

    box_ch = reg_max * 4
    bs = feats[0].shape[0]
    boxes = torch.cat([f[:, :box_ch].reshape(bs, box_ch, -1) for f in feats], dim=-1)
    scores = torch.cat([f[:, box_ch:].reshape(bs, nc, -1) for f in feats], dim=-1)
    return {"boxes": boxes, "scores": scores, "feats": feats}


# ---------------------------------------------------------------------------
# Lightweight proxy model for v8DetectionLoss initialization
# ---------------------------------------------------------------------------
class LossModelProxy(nn.Module):
    """Proxy that satisfies v8DetectionLoss(model) initialization requirements.

    v8DetectionLoss.__init__ reads:
      - model.args        → hyperparameters (box, cls, dfl gains)
      - model.model[-1]   → Detect head (stride, nc, reg_max)
      - model.parameters() → device inference
    """

    def __init__(self, detect_head: Detect, sim_model: nn.Module, device: torch.device):
        super().__init__()
        # Hyperparameters with default YOLO loss gains
        self.args = get_cfg(overrides={"task": "detect"})  # box=7.5, cls=0.5, dfl=1.5

        # model[-1] should return the Detect head
        # We put the detect_head at the end of a ModuleList
        self._detect_head = detect_head.to(device)
        self.model = nn.ModuleList([self._detect_head])

        # We also need sim_model params on the right device for loss init
        self._sim_param = nn.Parameter(torch.zeros(1, device=device))

    def parameters(self, recurse: bool = True):
        """Return a parameter on the correct device (used by v8DetectionLoss for device detection)."""
        yield self._sim_param


# ---------------------------------------------------------------------------
# MMP JSON application (reused from script 4)
# ---------------------------------------------------------------------------
def apply_mmp_from_json(sim: QuantizationSimModel, config_path: str) -> int:
    """Apply Manual Mixed Precision settings from a JSON config. Returns count of modified layers."""
    if not config_path or not os.path.exists(config_path):
        print(f"  [MMP] Config not found: {config_path}")
        return 0

    print(f"\n  [MMP] Loading config: {config_path}")
    with open(config_path, "r") as f:
        mmp_config = json.load(f)

    layers_config = mmp_config.get("layers", {})
    applied = 0

    for layer_name, settings in layers_config.items():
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

        if "output_bw" in settings:
            bw = settings["output_bw"]
            if hasattr(module, "output_quantizers") and module.output_quantizers:
                for i, q in enumerate(module.output_quantizers):
                    if q is not None:
                        q.bitwidth = bw
                        changes.append(f"output[{i}]={bw}")

        if "input_bw" in settings:
            bw = settings["input_bw"]
            if hasattr(module, "input_quantizers") and module.input_quantizers:
                for i, q in enumerate(module.input_quantizers):
                    if q is not None:
                        q.bitwidth = bw
                        changes.append(f"input[{i}]={bw}")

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
            print(f"  [MMP] {layer_name}: no quantizers found")

    print(f"  [MMP] Applied to {applied}/{len(layers_config)} layers\n")
    return applied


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
        save_json=False, save_txt=False, workers=0,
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
    detect_head = base_model.model[-1]  # original Detect head (not quantized)
    nc = int(detect_head.nc)
    reg_max = int(detect_head.reg_max)

    seed_model = YOLO(args.weights).model
    compat_model = build_aimet_compatible_detection_model(seed_model=seed_model, verbose=False).to(device).eval()
    trace_wrapper = compat_model.to_aimet_trace_wrapper().eval()
    prepared = prepare_model(trace_wrapper).to(device).eval()

    dummy_input = torch.randn(1, 3, args.imgsz, args.imgsz).to(device)

    if args.use_bn_folding:
        fold_all_batch_norms(prepared, input_shapes=(1, 3, args.imgsz, args.imgsz), dummy_input=dummy_input)
        print("  BN Folding applied")

    print(f"  Model prepared  (nc={nc}, reg_max={reg_max})")

    # =====================================================================
    # [Step 3] QuantizationSimModel (QAT scheme)
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 3] Create QuantizationSimModel (QAT scheme)")
    print(f"{'='*60}")
    quant_scheme = getattr(QuantScheme, args.scheme)
    print(f"  Scheme: {args.scheme}")
    print(f"  Default: W{args.param_bw}A{args.output_bw}")

    sim = QuantizationSimModel(
        model=deepcopy(prepared),
        dummy_input=dummy_input,
        quant_scheme=quant_scheme,
        default_output_bw=args.output_bw,
        default_param_bw=args.param_bw,
        config_file=args.quant_config,
    )

    # =====================================================================
    # [Step 4] Load Encodings or Compute Fresh
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 4] Initialize Quantization Encodings")
    print(f"{'='*60}")

    if args.encodings and os.path.exists(args.encodings):
        print(f"  Loading encodings: {args.encodings}")
        load_encodings_to_sim(sim, args.encodings)
        print(f"  Encodings loaded successfully")
    else:
        if args.encodings:
            print(f"  WARNING: Encodings file not found: {args.encodings}")
        print(f"  Computing fresh encodings via calibration...")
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
        sim.compute_encodings(forward_pass_callback=forward_pass_cb, forward_pass_callback_args=None)
        print(f"  Encodings computed")

    # =====================================================================
    # [Step 4b] Apply MMP (optional, after encodings)
    # =====================================================================
    if args.mmp_config:
        print(f"\n  Applying MMP config: {args.mmp_config}")
        apply_mmp_from_json(sim, args.mmp_config)

    # =====================================================================
    # [Step 5] Pre-QAT Baseline Evaluation
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 5] Pre-QAT Quantized Baseline Evaluation")
    print(f"{'='*60}")
    sim.model.eval()
    quant_wrapper = QuantDetectWrapper(
        graph_model=sim.model,
        detect_head=detect_head,
        base_model=base_model,
    ).to(device).eval()

    pre_qat_map50 = evaluate_map50(quant_wrapper, args.data, args.imgsz, args.batch, device_str)
    print(f"\n  Pre-QAT W{args.param_bw}A{args.output_bw} mAP50 = {pre_qat_map50:.6f}")
    print(f"  Drop from FP32: {pre_qat_map50 - fp32_map50:+.6f}")
    del quant_wrapper

    # =====================================================================
    # [Step 6] Build Training DataLoader
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 6] Build Training DataLoader")
    print(f"{'='*60}")

    train_cfg = get_cfg(overrides={
        "task": "detect",
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "rect": False,
        "cache": False,
        "single_cls": False,
        "fraction": args.train_fraction,
        "classes": None,
    })
    data_dict = check_det_dataset(args.data)
    train_img_path = data_dict[args.train_split]

    train_dataset = build_yolo_dataset(
        cfg=train_cfg,
        img_path=train_img_path,
        batch=args.batch,
        data=data_dict,
        mode="train",
        rect=False,
        stride=32,
    )
    train_loader = build_dataloader(
        dataset=train_dataset,
        batch=args.batch,
        workers=args.train_workers,
        shuffle=True,
        rank=-1,
    )
    print(f"  Training images: {len(train_dataset)}")
    print(f"  Batches/epoch: {len(train_loader)}")

    # =====================================================================
    # [Step 7] Setup Loss & Optimizer
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 7] Setup Loss Function & Optimizer")
    print(f"{'='*60}")

    # Create proxy model for v8DetectionLoss initialization
    loss_proxy = LossModelProxy(detect_head, sim.model, device)
    criterion = v8DetectionLoss(loss_proxy)
    print(f"  Loss: v8DetectionLoss (box={criterion.hyp.box}, cls={criterion.hyp.cls}, dfl={criterion.hyp.dfl})")

    optimizer = torch.optim.AdamW(
        sim.model.parameters(),
        lr=args.qat_lr,
        weight_decay=args.qat_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.qat_epochs, eta_min=args.qat_lr * 0.01
    )
    print(f"  Optimizer: AdamW (lr={args.qat_lr}, wd={args.qat_weight_decay})")
    print(f"  Scheduler: CosineAnnealingLR (T_max={args.qat_epochs})")
    print(f"  Grad clip: {args.grad_clip}")

    # =====================================================================
    # [Step 8] QAT Training Loop
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 8] QAT Training ({args.qat_epochs} epochs)")
    print(f"{'='*60}")

    best_map50 = pre_qat_map50
    best_epoch = -1
    history: list[dict[str, Any]] = []

    nbs = 64  # nominal batch size for loss normalization (YOLO default)
    accumulate = max(round(nbs / args.batch), 1)
    print(f"  Gradient accumulate: every {accumulate} steps (nbs={nbs})")

    for epoch in range(args.qat_epochs):
        # ── Re-enable grad & requires_grad every epoch ──────────────
        # DetectionValidator uses @smart_inference_mode (torch.inference_mode)
        # which can break gradient tracking on subsequent epochs.
        torch.set_grad_enabled(True)
        n_params = sum(1 for p in sim.model.parameters())
        n_grad = sum(1 for p in sim.model.parameters() if p.requires_grad)
        if n_grad < n_params:
            for p in sim.model.parameters():
                p.requires_grad_(True)
            print(f"  [Epoch {epoch+1}] Fixed requires_grad: {n_grad}/{n_params} → all enabled")

        epoch_start = time.time()
        sim.model.train()

        total_loss = torch.zeros(3, device=device)  # box, cls, dfl
        n_batches = 0
        n_skipped = 0

        for batch_idx, batch in enumerate(train_loader):
            # Prepare images
            imgs = batch["img"].to(device).float() / 255.0

            # Forward through quantized FX graph
            with torch.enable_grad():
                raw_outs = sim.model(imgs)

                # Convert to pred dict for v8DetectionLoss
                preds = fx_output_to_pred_dict(raw_outs, reg_max, nc)

                # Move batch targets to device
                for k in ("batch_idx", "cls", "bboxes"):
                    if k in batch:
                        batch[k] = batch[k].to(device)

                # Compute loss
                loss_sum, loss_items = criterion.loss(preds, batch)
                loss = loss_sum.sum() / args.batch

            # Skip backward if loss has no grad (e.g. batch with no targets)
            if not loss.requires_grad:
                n_skipped += 1
                continue

            # Backward
            loss.backward()

            # Gradient accumulation step
            if (batch_idx + 1) % accumulate == 0 or (batch_idx + 1) == len(train_loader):
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(sim.model.parameters(), max_norm=args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss_items.detach()
            n_batches += 1

            # Progress every 50 batches
            if (batch_idx + 1) % 50 == 0:
                avg = total_loss / n_batches
                print(f"    [Epoch {epoch+1}/{args.qat_epochs}] "
                      f"Batch {batch_idx+1}/{len(train_loader)} | "
                      f"box={avg[0]:.4f} cls={avg[1]:.4f} dfl={avg[2]:.4f} | "
                      f"lr={optimizer.param_groups[0]['lr']:.2e}")

        scheduler.step()

        # Epoch summary
        avg_loss = total_loss / max(n_batches, 1)
        elapsed = time.time() - epoch_start
        print(f"  Epoch {epoch+1}/{args.qat_epochs}  "
              f"box={avg_loss[0]:.4f}  cls={avg_loss[1]:.4f}  dfl={avg_loss[2]:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}  "
              f"({elapsed:.1f}s)"
              f"  (trained={n_batches}, skipped={n_skipped})")

        # Periodic evaluation
        epoch_map50 = None
        if args.eval_interval > 0 and (epoch + 1) % args.eval_interval == 0:
            sim.model.eval()
            eval_wrapper = QuantDetectWrapper(
                graph_model=sim.model,
                detect_head=detect_head,
                base_model=base_model,
            ).to(device).eval()

            epoch_map50 = evaluate_map50(eval_wrapper, args.data, args.imgsz, args.batch, device_str)
            print(f"  >> Eval mAP50 = {epoch_map50:.6f}  "
                  f"(vs pre-QAT: {epoch_map50 - pre_qat_map50:+.6f}, "
                  f"vs FP32: {epoch_map50 - fp32_map50:+.6f})")

            if epoch_map50 > best_map50:
                best_map50 = epoch_map50
                best_epoch = epoch + 1
                # Save best checkpoint (sim.model state_dict)
                ckpt_path = os.path.join(args.output_dir, "qat_best.pt")
                torch.save(sim.model.state_dict(), ckpt_path)
                print(f"  >> New best! Saved: {ckpt_path}")

            del eval_wrapper

        history.append({
            "epoch": epoch + 1,
            "box_loss": float(avg_loss[0]),
            "cls_loss": float(avg_loss[1]),
            "dfl_loss": float(avg_loss[2]),
            "lr": optimizer.param_groups[0]["lr"],
            "map50": epoch_map50,
            "elapsed_sec": elapsed,
        })

    # =====================================================================
    # [Step 9] Final Evaluation
    # =====================================================================
    print(f"\n{'='*60}")
    print(f" [Step 9] Post-QAT Final Evaluation")
    print(f"{'='*60}")

    # Load best checkpoint if available
    best_ckpt = os.path.join(args.output_dir, "qat_best.pt")
    if best_epoch > 0 and os.path.exists(best_ckpt):
        print(f"  Loading best checkpoint (epoch {best_epoch}): {best_ckpt}")
        sim.model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))

    sim.model.eval()
    final_wrapper = QuantDetectWrapper(
        graph_model=sim.model,
        detect_head=detect_head,
        base_model=base_model,
    ).to(device).eval()

    post_qat_map50 = evaluate_map50(final_wrapper, args.data, args.imgsz, args.batch, device_str)
    print(f"\n  Post-QAT mAP50 = {post_qat_map50:.6f}")
    print(f"  vs FP32:    {post_qat_map50 - fp32_map50:+.6f}")
    print(f"  vs Pre-QAT: {post_qat_map50 - pre_qat_map50:+.6f}")
    del final_wrapper

    # =====================================================================
    # [Step 10] Export (optional)
    # =====================================================================
    if args.export:
        print(f"\n{'='*60}")
        print(f" [Step 10] Export QAT Model")
        print(f"{'='*60}")
        export_dir = os.path.join(args.output_dir, "export")
        os.makedirs(export_dir, exist_ok=True)

        import aimet_torch._base.quantsim as _qs_base
        _orig_flag = _qs_base._SAVE_TORCH_MODEL_DURING_EXPORT
        _qs_base._SAVE_TORCH_MODEL_DURING_EXPORT = False
        try:
            sim.export(path=export_dir, filename_prefix=args.export_prefix,
                       dummy_input=dummy_input.cpu())
        finally:
            _qs_base._SAVE_TORCH_MODEL_DURING_EXPORT = _orig_flag
        print(f"  Exported to: {export_dir}/")
        for f in sorted(os.listdir(export_dir)):
            fpath = os.path.join(export_dir, f)
            size_kb = os.path.getsize(fpath) / 1024
            print(f"    {f} ({size_kb:.1f} KB)")

    # =====================================================================
    # Final Summary
    # =====================================================================
    print(f"\n{'#'*60}")
    print(f"                   QAT FINAL SUMMARY")
    print(f"{'#'*60}")
    print(f"  1. FP32 mAP50            : {fp32_map50:.6f}")
    print(f"  2. Pre-QAT  mAP50        : {pre_qat_map50:.6f}  ({pre_qat_map50 - fp32_map50:+.6f})")
    print(f"  3. Post-QAT mAP50        : {post_qat_map50:.6f}  ({post_qat_map50 - fp32_map50:+.6f})")
    print(f"  ────────────────────────────────────────────────")
    print(f"  Recovery via QAT         : {post_qat_map50 - pre_qat_map50:+.6f}")
    if best_epoch > 0:
        print(f"  Best epoch               : {best_epoch} (mAP50={best_map50:.6f})")
    print(f"  QAT epochs               : {args.qat_epochs}")
    print(f"  QAT lr                   : {args.qat_lr}")
    print(f"{'#'*60}")

    # Save summary JSON
    summary = {
        "weights": args.weights,
        "scheme": args.scheme,
        "default_param_bw": args.param_bw,
        "default_output_bw": args.output_bw,
        "encodings": args.encodings,
        "mmp_config": args.mmp_config,
        "qat_epochs": args.qat_epochs,
        "qat_lr": args.qat_lr,
        "fp32_map50": fp32_map50,
        "pre_qat_map50": pre_qat_map50,
        "post_qat_map50": post_qat_map50,
        "recovery": post_qat_map50 - pre_qat_map50,
        "best_epoch": best_epoch,
        "best_map50": best_map50,
        "history": history,
    }
    summary_path = os.path.join(args.output_dir, "qat_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved: {summary_path}")

    # Save training history
    history_path = os.path.join(args.output_dir, "qat_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  History saved: {history_path}")


if __name__ == "__main__":
    main()
