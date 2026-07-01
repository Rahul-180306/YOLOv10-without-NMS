"""
Custom YOLO-format dataset loader.

Expects paired ``images/`` and ``labels/`` directories with one ``.txt`` label
file per image (``class cx cy w h``, normalized).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.transforms import (
    apply_augmentations,
    apply_normalize,
    clip_yolo_bboxes,
    letterbox,
    transform_yolo_bboxes,
)


class YoloFormatDataset(Dataset):
    """
    PyTorch Dataset for custom YOLO-format detection data.

    Directory layout (relative to ``images_dir`` parent):
        images/train/*.jpg
        labels/train/*.txt
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        imgsz: int = 640,
        augment: Optional[Callable] = None,
        nc: Optional[int] = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.imgsz = imgsz
        self.augment = augment
        self.nc = nc
        self._apply_bbox_augment = bool(
            augment is not None and "bboxes" in getattr(augment, "processors", {})
        )

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.labels_dir.exists():
            raise FileNotFoundError(f"Labels directory not found: {self.labels_dir}")

        self.image_paths = self._scan_images()
        if not self.image_paths:
            raise ValueError(f"No images found in {self.images_dir}")

    def _scan_images(self) -> List[Path]:
        """Collect image paths sorted for reproducibility."""
        paths: List[Path] = []
        for ext in self.IMAGE_EXTENSIONS:
            paths.extend(self.images_dir.rglob(f"*{ext}"))
            paths.extend(self.images_dir.rglob(f"*{ext.upper()}"))
        return sorted(set(paths))

    def _label_path_for_image(self, image_path: Path) -> Path:
        """
        Map an image path to its YOLO label file.

        Preserves relative structure when images and labels share subfolders.
        """
        try:
            rel = image_path.relative_to(self.images_dir)
        except ValueError:
            rel = Path(image_path.name)

        label_path = self.labels_dir / rel.with_suffix(".txt")
        if label_path.exists():
            return label_path

        # Flat layout fallback: labels_dir/<stem>.txt
        flat = self.labels_dir / f"{image_path.stem}.txt"
        return flat

    def _parse_label_file(self, label_path: Path) -> Tuple[np.ndarray, List[int]]:
        """Parse a YOLO label file into bboxes and class indices."""
        if not label_path.exists():
            return np.zeros((0, 4), dtype=np.float32), []

        bboxes: List[List[float]] = []
        class_labels: List[int] = []

        with label_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                if len(parts) < 5:
                    raise ValueError(
                        f"Invalid label format in {label_path} line {line_no}: '{line}'"
                    )

                class_id = int(float(parts[0]))
                if self.nc is not None and not (0 <= class_id < self.nc):
                    raise ValueError(
                        f"Class id {class_id} out of range [0, {self.nc}) in {label_path}"
                    )

                cx, cy, w, h = map(float, parts[1:5])
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and w > 0 and h > 0):
                    continue

                class_labels.append(class_id)
                bboxes.append([cx, cy, w, h])

        if not bboxes:
            return np.zeros((0, 4), dtype=np.float32), []

        return clip_yolo_bboxes(np.array(bboxes, dtype=np.float32)), class_labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        image_path = self.image_paths[index]
        label_path = self._label_path_for_image(image_path)

        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_h, img_w = image.shape[:2]
        bboxes, class_labels = self._parse_label_file(label_path)

        letterboxed, meta = letterbox(image, new_shape=self.imgsz)
        bboxes = transform_yolo_bboxes(bboxes, meta, self.imgsz)

        if self.augment is not None:
            if self._apply_bbox_augment:
                letterboxed, bboxes, class_labels = apply_augmentations(
                    letterboxed, bboxes, class_labels, self.augment
                )
            else:
                letterboxed = apply_normalize(letterboxed, self.augment)
        else:
            letterboxed = letterboxed.astype(np.float32) / 255.0
            letterboxed = torch.from_numpy(letterboxed.transpose(2, 0, 1)).float()

        labels = self._pack_labels(bboxes, class_labels)

        return {
            "image": letterboxed,
            "labels": labels,
            "image_id": index,
            "path": str(image_path),
            "orig_size": (img_h, img_w),
            "letterbox": meta,
        }

    @staticmethod
    def _pack_labels(bboxes: np.ndarray, class_labels: List[int]) -> torch.Tensor:
        """Pack class labels and boxes into a [N, 5] tensor."""
        if bboxes.size == 0:
            return torch.zeros((0, 5), dtype=torch.float32)
        class_arr = np.array(class_labels, dtype=np.float32).reshape(-1, 1)
        packed = np.concatenate([class_arr, bboxes.astype(np.float32)], axis=1)
        return torch.from_numpy(packed)
