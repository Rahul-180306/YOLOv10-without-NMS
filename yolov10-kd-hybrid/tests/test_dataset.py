"""
Dataset pipeline tests using synthetic YOLO-format samples.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from src.config.config_loader import find_project_root, load_config, load_dataset_config
from src.data.custom_dataset import YoloFormatDataset
from src.data.dataset_factory import (
    build_dataloaders,
    build_dataset,
    detection_collate_fn,
    infer_labels_dir,
    verify_dataset_paths,
)
from src.data.transforms import letterbox, transform_yolo_bboxes


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent.parent)


@pytest.fixture
def synthetic_yolo_dataset(tmp_path: Path) -> Path:
    """Create a minimal YOLO-format dataset on disk."""
    root = tmp_path / "mini_dataset"
    for split in ("train", "val"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        for idx in range(3):
            img_path = img_dir / f"sample_{idx}.jpg"
            Image.new("RGB", (320, 240), color=(idx * 40, 100, 150)).save(img_path)
            label_path = lbl_dir / f"sample_{idx}.txt"
            label_path.write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")

    dataset_yaml = tmp_path / "mini.yaml"
    yaml.safe_dump(
        {
            "name": "mini",
            "task": "detect",
            "nc": 1,
            "path": str(root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/val",
            "train_annotations": None,
            "val_annotations": None,
            "names": {0: "object"},
        },
        dataset_yaml.open("w", encoding="utf-8"),
    )
    return dataset_yaml


def test_infer_labels_dir():
    images = Path("/project/data/custom/my_dataset/images/train")
    labels = infer_labels_dir(images)
    assert labels == Path("/project/data/custom/my_dataset/labels/train")


def test_yolo_dataset_loads_sample(synthetic_yolo_dataset: Path):
    dataset_cfg = load_dataset_config(synthetic_yolo_dataset, synthetic_yolo_dataset.parent)
    dataset = build_dataset(dataset_cfg, split="train", imgsz=640, augment=False)

    assert len(dataset) == 3
    sample = dataset[0]
    assert sample["image"].shape == (3, 640, 640)
    assert sample["labels"].shape[1] == 5
    assert sample["labels"][0, 0] == 0.0


def test_detection_collate_fn(synthetic_yolo_dataset: Path):
    dataset_cfg = load_dataset_config(synthetic_yolo_dataset, synthetic_yolo_dataset.parent)
    dataset = build_dataset(dataset_cfg, split="train", imgsz=640, augment=False)
    batch = detection_collate_fn([dataset[0], dataset[1]])

    assert batch["images"].shape[0] == 2
    assert len(batch["labels"]) == 2
    assert batch["batch_size"] == 2


def test_build_dataloaders_with_custom_config(synthetic_yolo_dataset: Path, tmp_path: Path):
    exp_yaml = tmp_path / "exp.yaml"
    yaml.safe_dump(
        {
            "experiment": {
                "name": "test_exp",
                "mode": "baseline",
                "seed": 0,
                "output_dir": str(tmp_path / "outputs"),
            },
            "model": {
                "student": {
                    "architecture": "yolov10n.pt",
                    "num_classes": 1,
                    "pretrained": False,
                },
                "teacher": None,
            },
            "data": {"config": str(synthetic_yolo_dataset)},
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "imgsz": 640,
                "workers": 0,
                "optimizer": "AdamW",
                "lr0": 0.001,
                "lrf": 0.01,
                "weight_decay": 0.0005,
                "warmup_epochs": 0,
                "amp": False,
                "distributed": False,
                "device": "cpu",
            },
            "hybrid": {"enabled": False, "o2m_weight": 1.0, "o2o_weight": 1.0},
            "distillation": {"enabled": False},
            "validation": {"interval": 1, "conf_threshold": 0.001, "iou_threshold": 0.7},
            "checkpoint": {"save_period": -1, "save_best": False, "save_last": False},
            "logging": {"tensorboard": False, "log_interval": 1, "verbose": False},
        },
        exp_yaml.open("w", encoding="utf-8"),
    )

    config = load_config(exp_yaml, project_root=synthetic_yolo_dataset.parent)
    train_loader, val_loader = build_dataloaders(config)

    train_batch = next(iter(train_loader))
    assert train_batch["images"].dtype == torch.float32
    assert train_batch["images"].shape[0] <= 2
    assert len(val_loader) >= 1


def test_verify_dataset_paths(synthetic_yolo_dataset: Path, tmp_path: Path):
    exp_yaml = tmp_path / "exp.yaml"
    yaml.safe_dump(
        {
            "experiment": {"name": "t", "mode": "baseline", "seed": 0, "output_dir": "outputs/t"},
            "model": {"student": {"architecture": "yolov10n.pt", "num_classes": 1}, "teacher": None},
            "data": {"config": str(synthetic_yolo_dataset)},
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "imgsz": 640,
                "workers": 0,
                "optimizer": "AdamW",
                "lr0": 0.001,
                "lrf": 0.01,
                "weight_decay": 0.0005,
                "warmup_epochs": 0,
                "amp": False,
                "distributed": False,
                "device": "cpu",
            },
            "hybrid": {"enabled": False, "o2m_weight": 1.0, "o2o_weight": 1.0},
            "distillation": {"enabled": False},
            "validation": {"interval": 1, "conf_threshold": 0.001, "iou_threshold": 0.7},
            "checkpoint": {"save_period": -1, "save_best": False, "save_last": False},
            "logging": {"tensorboard": False, "log_interval": 1, "verbose": False},
        },
        exp_yaml.open("w", encoding="utf-8"),
    )
    config = load_config(exp_yaml, project_root=synthetic_yolo_dataset.parent)
    summary = verify_dataset_paths(config)
    assert summary["all_exist"] is True


def test_letterbox_bbox_transform():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    boxed, meta = letterbox(image, new_shape=640)
    assert boxed.shape == (640, 640, 3)

    bboxes = np.array([[0.5, 0.5, 0.4, 0.4]], dtype=np.float32)
    transformed = transform_yolo_bboxes(bboxes, meta, 640)
    assert transformed.shape == (1, 4)
    assert np.all(transformed >= 0.0) and np.all(transformed <= 1.0)


def test_yolo_dataset_direct():
    root = PROJECT_ROOT / "tests" / "fixtures"
    # Skip if no fixture; synthetic fixture created inline
    img_dir = root / "images"
    lbl_dir = root / "labels"
    if not img_dir.exists():
        pytest.skip("Inline synthetic test used instead")

    ds = YoloFormatDataset(img_dir, lbl_dir, imgsz=640, augment=None, nc=1)
    assert len(ds) >= 1
