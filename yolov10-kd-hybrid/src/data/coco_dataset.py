"""
COCO dataset loader.

Loads COCO JSON annotations and images, converts bounding boxes to normalized
YOLO format (class, cx, cy, w, h), and applies letterbox + augmentations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.transforms import (
    LetterboxMeta,
    apply_augmentations,
    apply_normalize,
    clip_yolo_bboxes,
    letterbox,
    transform_yolo_bboxes,
)


def _load_coco_annotations(annotation_file: Path) -> Dict[str, Any]:
    """Load COCO JSON; use stdlib json (pycocotools used only for eval later)."""
    with annotation_file.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_category_mapping(coco_data: Dict[str, Any]) -> Dict[int, int]:
    """
    Map COCO category_id to contiguous class index [0, nc-1].

    Categories are sorted by id for stable ordering across runs.
    """
    categories = sorted(coco_data.get("categories", []), key=lambda c: c["id"])
    return {cat["id"]: idx for idx, cat in enumerate(categories)}


class CocoDetectionDataset(Dataset):
    """
    PyTorch Dataset for COCO object detection.

    Each sample returns a dict with:
        - image: FloatTensor [3, H, W]
        - labels: FloatTensor [N, 5] — (class, cx, cy, w, h) normalized
        - image_id: COCO image id
        - path: absolute image path
        - orig_size: (height, width) before letterbox
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        images_dir: Path,
        annotation_file: Path,
        imgsz: int = 640,
        augment: Optional[Callable] = None,
        letterbox_color: Tuple[int, int, int] = (114, 114, 114),
    ) -> None:
        self.images_dir = Path(images_dir)
        self.annotation_file = Path(annotation_file)
        self.imgsz = imgsz
        self.augment = augment
        self.letterbox_color = letterbox_color
        self._apply_bbox_augment = bool(
            augment is not None and "bboxes" in getattr(augment, "processors", {})
        )

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.annotation_file.exists():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_file}")

        coco = _load_coco_annotations(self.annotation_file)
        self.category_id_to_index = _build_category_mapping(coco)
        self.images = sorted(coco.get("images", []), key=lambda x: x["id"])

        # image_id -> list of annotations
        self.annotations_by_image: Dict[int, List[Dict[str, Any]]] = {
            img["id"]: [] for img in self.images
        }
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            image_id = ann["image_id"]
            if image_id in self.annotations_by_image:
                self.annotations_by_image[image_id].append(ann)

        if not self.images:
            raise ValueError(f"No images found in COCO annotations: {self.annotation_file}")

    def __len__(self) -> int:
        return len(self.images)

    def _resolve_image_path(self, file_name: str) -> Path:
        """Resolve COCO file_name to an on-disk path."""
        candidate = self.images_dir / file_name
        if candidate.exists():
            return candidate

        # Some COCO layouts store only basename under images_dir
        candidate = self.images_dir / Path(file_name).name
        if candidate.exists():
            return candidate

        raise FileNotFoundError(
            f"Image not found for COCO entry '{file_name}' under {self.images_dir}"
        )

    def _annotations_to_yolo(
        self,
        annotations: List[Dict[str, Any]],
        img_w: int,
        img_h: int,
    ) -> Tuple[np.ndarray, List[int]]:
        """Convert COCO bbox annotations to normalized YOLO format."""
        bboxes: List[List[float]] = []
        class_labels: List[int] = []

        for ann in annotations:
            category_id = ann["category_id"]
            if category_id not in self.category_id_to_index:
                continue

            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue

            cx = (x + w / 2.0) / img_w
            cy = (y + h / 2.0) / img_h
            nw = w / img_w
            nh = h / img_h

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                continue

            bboxes.append([cx, cy, nw, nh])
            class_labels.append(self.category_id_to_index[category_id])

        if not bboxes:
            return np.zeros((0, 4), dtype=np.float32), []

        return clip_yolo_bboxes(np.array(bboxes, dtype=np.float32)), class_labels

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.images[index]
        image_path = self._resolve_image_path(record["file_name"])
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_h, img_w = image.shape[:2]
        anns = self.annotations_by_image.get(record["id"], [])
        bboxes, class_labels = self._annotations_to_yolo(anns, img_w, img_h)

        letterboxed, meta = letterbox(image, new_shape=self.imgsz, color=self.letterbox_color)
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
            "image_id": int(record["id"]),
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
