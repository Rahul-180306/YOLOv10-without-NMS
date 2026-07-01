"""
Detection-oriented image transforms with YOLO-compatible letterbox resize.

Provides train/validation pipelines that preserve normalized YOLO bbox format
(cx, cy, w, h in [0, 1]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class LetterboxMeta:
    """Metadata describing letterbox scaling and padding applied to an image."""

    ratio: float
    pad_w: float
    pad_h: float
    orig_h: int
    orig_w: int
    new_h: int
    new_w: int


def letterbox(
    image: np.ndarray,
    new_shape: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, LetterboxMeta]:
    """
    Resize image with unchanged aspect ratio and pad to a square ``new_shape``.

    Matches the letterbox strategy used by YOLO training pipelines.
    """
    orig_h, orig_w = image.shape[:2]
    ratio = min(new_shape / orig_h, new_shape / orig_w)
    new_w, new_h = int(round(orig_w * ratio)), int(round(orig_h * ratio))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_shape - new_w) / 2.0
    pad_h = (new_shape - new_h) / 2.0

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )

    meta = LetterboxMeta(
        ratio=ratio,
        pad_w=pad_w,
        pad_h=pad_h,
        orig_h=orig_h,
        orig_w=orig_w,
        new_h=new_h,
        new_w=new_w,
    )
    return padded, meta


def transform_yolo_bboxes(
    bboxes: np.ndarray,
    meta: LetterboxMeta,
    imgsz: int,
) -> np.ndarray:
    """
    Convert normalized YOLO boxes from original image space to letterboxed space.

    Args:
        bboxes: Array of shape (N, 4) with normalized (cx, cy, w, h).
        meta: Letterbox metadata from ``letterbox``.
        imgsz: Target square image size.

    Returns:
        Transformed normalized YOLO boxes of shape (N, 4).
    """
    if bboxes.size == 0:
        return bboxes.reshape(0, 4)

    boxes = bboxes.copy().astype(np.float32)
    # Denormalize to pixel coords in original image
    cx = boxes[:, 0] * meta.orig_w
    cy = boxes[:, 1] * meta.orig_h
    bw = boxes[:, 2] * meta.orig_w
    bh = boxes[:, 3] * meta.orig_h

    # Scale and pad for letterbox
    cx = cx * meta.ratio + meta.pad_w
    cy = cy * meta.ratio + meta.pad_h
    bw = bw * meta.ratio
    bh = bh * meta.ratio

    # Renormalize to letterboxed image
    boxes[:, 0] = cx / imgsz
    boxes[:, 1] = cy / imgsz
    boxes[:, 2] = bw / imgsz
    boxes[:, 3] = bh / imgsz
    return np.clip(boxes, 0.0, 1.0)


def clip_yolo_bboxes(bboxes: np.ndarray) -> np.ndarray:
    """Clip normalized YOLO boxes to [0, 1] and drop invalid boxes."""
    if bboxes.size == 0:
        return bboxes.reshape(0, 4)

    boxes = np.clip(bboxes.astype(np.float32), 0.0, 1.0)
    valid = (
        (boxes[:, 2] > 1e-6)
        & (boxes[:, 3] > 1e-6)
        & (boxes[:, 0] >= 0.0)
        & (boxes[:, 1] >= 0.0)
    )
    return boxes[valid]


def build_train_augmentations(imgsz: int) -> A.Compose:
    """
    Build albumentations pipeline for training (after letterbox).

    Horizontal flip operates on normalized YOLO boxes via albumentations.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.015, p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.1,
        ),
    )


def build_val_augmentations(imgsz: int) -> A.Compose:
    """Build image-only validation pipeline (normalize + tensor)."""
    return A.Compose(
        [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
    )


def apply_normalize(image: np.ndarray, transform: A.Compose) -> torch.Tensor:
    """Apply validation normalize/to-tensor pipeline (no bbox transforms)."""
    return transform(image=image)["image"]


def apply_augmentations(
    image: np.ndarray,
    bboxes: np.ndarray,
    class_labels: List[int],
    transform: A.Compose,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Apply albumentations transform to image and YOLO-format boxes."""
    if bboxes.size == 0:
        transformed = transform(image=image, bboxes=[], class_labels=[])
        return transformed["image"], np.zeros((0, 4), dtype=np.float32), []

    bbox_list = bboxes.tolist()
    transformed = transform(
        image=image,
        bboxes=bbox_list,
        class_labels=class_labels,
    )
    out_boxes = np.array(transformed.get("bboxes", []), dtype=np.float32).reshape(-1, 4)
    out_labels = [int(x) for x in transformed.get("class_labels", [])]
    return transformed["image"], out_boxes, out_labels
