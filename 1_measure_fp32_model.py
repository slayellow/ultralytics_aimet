#!/usr/bin/env python3
"""Measure FP32 YOLO Model Performance (mAP50) and print module structure."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse

import torch
from ultralytics import YOLO


# python 1_measure_fp32_model.py --weights yolov8s.pt --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0
# python 1_measure_fp32_model.py --weights runs/detect/runs/visdrone_pipeline/yolov8s_visdrone_e60/weights/best.pt --data scripts/VisDrone_local.yaml --imgsz 640 --batch 4 --device 0

def get_args():
    parser = argparse.ArgumentParser(description="Measure FP32 YOLO Model Performance")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO .pt checkpoint")
    parser.add_argument("--data", type=str, default="scripts/VisDrone_local.yaml", help="Dataset yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=4, help="Validation batch size")
    parser.add_argument("--device", type=str, default="0", help="Device (cpu, 0, 0,1, ...)")
    return parser.parse_args()


def main():
    args = get_args()

    # 1. Device Setup
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device.replace(",", "").isdigit():
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{args.device.split(',')[0]}")
        else:
            print("Warning: CUDA not available, falling back to CPU.")
            device = torch.device("cpu")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load Model
    print(f"\nLoading model: {args.weights}")
    model = YOLO(args.weights)

    # 3. Evaluate (mAP50)
    print(f"\nEvaluating on {args.data} (imgsz={args.imgsz}, batch={args.batch})...")
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split="val",
        plots=False,
        save_json=False,
        save_txt=False,
    )

    if hasattr(metrics, "box") and hasattr(metrics.box, "map50"):
        map50 = float(metrics.box.map50)
    elif hasattr(metrics, "results_dict") and "metrics/mAP50(B)" in metrics.results_dict:
        map50 = float(metrics.results_dict["metrics/mAP50(B)"])
    else:
        map50 = -1.0

    print(f"\n{'='*60}")
    print(f"  FP32 Baseline  mAP50 = {map50:.6f}")
    print(f"{'='*60}")

    # 4. Print Module Names (for AIMET ignore layers, pruning targets, etc.)
    inner_model = model.model  # ultralytics internal nn.Module
    print(f"\n{'Module Name':<50} | {'Type':<25} | {'Params':>10}")
    print("=" * 90)
    for name, module in inner_model.named_modules():
        if len(list(module.children())) == 0:  # leaf modules only
            n_params = sum(p.numel() for p in module.parameters())
            print(f"{name:<50} | {module.__class__.__name__:<25} | {n_params:>10,}")
    print("=" * 90)

    total_params = sum(p.numel() for p in inner_model.parameters())
    trainable = sum(p.numel() for p in inner_model.parameters() if p.requires_grad)
    print(f"\nTotal params: {total_params:,}  |  Trainable: {trainable:,}")


if __name__ == "__main__":
    main()
