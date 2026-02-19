#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        if device.isdigit():
            return torch.device(f"cuda:{device}")
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_data_root(data: dict, data_yaml: Path) -> Path:
    root = data.get("path")
    if root:
        root_path = Path(root)
        if not root_path.is_absolute():
            root_path = (data_yaml.parent / root_path).resolve()
        return root_path
    return data_yaml.parent.resolve()


def _resolve_split_entries(data_root: Path, split_value) -> list[Path]:
    if isinstance(split_value, (list, tuple)):
        values = split_value
    else:
        values = [split_value]
    resolved: list[Path] = []
    for v in values:
        p = Path(v)
        if not p.is_absolute():
            p = (data_root / p).resolve()
        resolved.append(p)
    return resolved


def _collect_images_from_entry(entry: Path) -> list[Path]:
    if entry.is_dir():
        return sorted(p for p in entry.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if entry.suffix.lower() == ".txt":
        base = entry.parent
        images: list[Path] = []
        for line in entry.read_text().splitlines():
            s = line.strip()
            if not s:
                continue
            p = Path(s)
            if not p.is_absolute():
                p = (base / p).resolve()
            if p.suffix.lower() in IMAGE_SUFFIXES and p.exists():
                images.append(p)
        return images
    if entry.suffix.lower() in IMAGE_SUFFIXES and entry.exists():
        return [entry]
    return []


def load_image_paths_from_data_yaml(
    data_yaml: str | Path,
    split: str,
    max_images: int = 0,
) -> list[Path]:
    data_yaml = Path(data_yaml).resolve()
    with data_yaml.open() as f:
        data = yaml.safe_load(f)

    if split not in data:
        raise KeyError(f"Split '{split}' not found in {data_yaml}. Available keys: {sorted(data.keys())}")

    data_root = _resolve_data_root(data, data_yaml)
    entries = _resolve_split_entries(data_root, data[split])
    image_paths: list[Path] = []
    for entry in entries:
        image_paths.extend(_collect_images_from_entry(entry))

    # keep deterministic order and remove duplicates
    unique_paths = sorted({p.resolve() for p in image_paths if p.exists()})
    if max_images > 0:
        unique_paths = unique_paths[:max_images]
    if not unique_paths:
        raise FileNotFoundError(f"No images found for split='{split}' in {data_yaml}")
    return unique_paths


class CalibrationImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], imgsz: int):
        self.image_paths = image_paths
        self.imgsz = int(imgsz)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        p = self.image_paths[index]
        image = cv2.imread(str(p))
        if image is None:
            raise RuntimeError(f"Failed to read image: {p}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
        # Labels are not used by AIMET calibration/pruning data subsampling.
        return tensor, torch.zeros(1, dtype=torch.long)


def build_calibration_loader(
    data_yaml: str | Path,
    split: str,
    imgsz: int,
    batch_size: int,
    max_images: int,
    workers: int = 0,
) -> tuple[DataLoader, list[Path]]:
    image_paths = load_image_paths_from_data_yaml(data_yaml, split=split, max_images=max_images)
    dataset = CalibrationImageDataset(image_paths, imgsz=imgsz)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
    )
    return loader, image_paths


def make_forward_pass_callback(
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
) -> Callable:
    def _callback(model, _):
        model.eval()
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(loader):
                images = images.to(device)
                _ = model(images)
                if max_batches > 0 and (batch_idx + 1) >= max_batches:
                    break

    return _callback
