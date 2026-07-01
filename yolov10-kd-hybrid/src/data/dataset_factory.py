"""
Dataset factory — builds train/val datasets and DataLoaders from config.

Selects COCO vs YOLO-format loaders, applies augmentations, and configures
DistributedSampler for multi-GPU training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from src.config.config_loader import Config, DatasetConfig
from src.data.coco_dataset import CocoDetectionDataset
from src.data.custom_dataset import YoloFormatDataset
from src.data.transforms import build_train_augmentations, build_val_augmentations


def infer_labels_dir(images_dir: Path) -> Path:
    """
    Infer the YOLO labels directory from an images directory path.

    Example: ``.../images/train`` → ``.../labels/train``
    """
    parts = list(images_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return images_dir.parent.parent / "labels" / images_dir.name


def build_dataset(
    dataset_cfg: DatasetConfig,
    split: str,
    imgsz: int,
    augment: bool = True,
) -> Dataset:
    """
    Build a single split dataset (``train`` or ``val``).

    Args:
        dataset_cfg: Resolved dataset configuration.
        split: ``train`` or ``val``.
        imgsz: Target image size (square letterbox).
        augment: If True, apply training augmentations; else validation pipeline.

    Returns:
        ``CocoDetectionDataset`` or ``YoloFormatDataset`` instance.
    """
    if split not in {"train", "val"}:
        raise ValueError(f"split must be 'train' or 'val', got '{split}'")

    transform = (
        build_train_augmentations(imgsz) if augment else build_val_augmentations(imgsz)
    )

    if split == "train":
        images_dir = dataset_cfg.train
        ann_file = dataset_cfg.train_annotations
    else:
        images_dir = dataset_cfg.val
        ann_file = dataset_cfg.val_annotations

    if dataset_cfg.is_coco:
        if ann_file is None:
            raise ValueError(f"COCO split '{split}' requires an annotation file")
        return CocoDetectionDataset(
            images_dir=images_dir,
            annotation_file=ann_file,
            imgsz=imgsz,
            augment=transform,
        )

    labels_dir = infer_labels_dir(images_dir)
    return YoloFormatDataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        imgsz=imgsz,
        augment=transform,
        nc=dataset_cfg.nc,
    )


def detection_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate variable-length detection labels into a batch dict.

    Images are stacked; labels remain a list of per-image [N, 5] tensors.
    """
    images = torch.stack([sample["image"] for sample in batch], dim=0)
    labels = [sample["labels"] for sample in batch]
    image_ids = [sample["image_id"] for sample in batch]
    paths = [sample["path"] for sample in batch]
    orig_sizes = [sample["orig_size"] for sample in batch]

    return {
        "images": images,
        "labels": labels,
        "image_ids": image_ids,
        "paths": paths,
        "orig_sizes": orig_sizes,
        "batch_size": len(batch),
    }


def build_dataloaders(
    config: Config,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build training and validation DataLoaders from a project ``Config``.

    Args:
        config: Loaded experiment configuration.
        rank: Process rank for DistributedSampler (0 in single-GPU mode).
        world_size: Total processes for DDP (1 in single-GPU mode).

    Returns:
        Tuple of (train_loader, val_loader).
    """
    dataset_cfg = config.dataset
    training = config.training
    use_distributed = training.distributed and world_size > 1

    train_dataset = build_dataset(
        dataset_cfg=dataset_cfg,
        split="train",
        imgsz=training.imgsz,
        augment=True,
    )
    val_dataset = build_dataset(
        dataset_cfg=dataset_cfg,
        split="val",
        imgsz=training.imgsz,
        augment=False,
    )

    train_sampler: Optional[DistributedSampler] = None
    val_sampler: Optional[DistributedSampler] = None
    if use_distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )

    loader_kwargs = {
        "batch_size": training.batch_size,
        "num_workers": training.workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": detection_collate_fn,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        sampler=val_sampler,
        drop_last=False,
        **loader_kwargs,
    )

    return train_loader, val_loader


def verify_dataset_paths(config: Config) -> Dict[str, Any]:
    """
    Verify that configured dataset paths exist on disk.

    Returns:
        Summary dict with path existence flags and sample counts (if readable).
    """
    ds = config.dataset
    summary: Dict[str, Any] = {
        "dataset_name": ds.name,
        "is_coco": ds.is_coco,
        "paths": {},
    }

    path_checks = {
        "dataset_root": ds.path,
        "train_images": ds.train,
        "val_images": ds.val,
    }
    if ds.is_coco:
        path_checks["train_annotations"] = ds.train_annotations
        path_checks["val_annotations"] = ds.val_annotations
    else:
        path_checks["train_labels"] = infer_labels_dir(ds.train)
        path_checks["val_labels"] = infer_labels_dir(ds.val)

    for key, path in path_checks.items():
        if path is None:
            summary["paths"][key] = {"path": None, "exists": False}
        else:
            summary["paths"][key] = {"path": str(path), "exists": path.exists()}

    summary["all_exist"] = all(v["exists"] for v in summary["paths"].values())
    return summary
