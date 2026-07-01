#!/usr/bin/env python3
"""
Full evaluation script with metrics export.

Usage (Phase 6+):
    python scripts/evaluate.py --weights outputs/.../best.pt --data configs/dataset/coco.yaml

Responsibilities:
- Run COCO evaluation (mAP@0.5:0.95, mAP@0.5, per-class AP)
- Compute FPS on specified device
- Save results JSON and visualization plots
"""

# Implementation: Phase 6

if __name__ == "__main__":
    raise NotImplementedError("Evaluation pipeline — implement in Phase 6")
