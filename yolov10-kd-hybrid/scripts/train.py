#!/usr/bin/env python3
"""
Training entry point.

Usage (Phase 5+):
    python scripts/train.py --config configs/baseline/yolov10n_baseline.yaml
    torchrun --nproc_per_node=4 scripts/train.py --config configs/distillation/yolov10n_kd_hybrid.yaml

Responsibilities:
- Parse CLI arguments (--config, --resume, --device)
- Load config, build datasets, models, trainer
- Dispatch to BaselineTrainer, HybridTrainer, or DistillationTrainer
"""

# Implementation: Phase 5

if __name__ == "__main__":
    raise NotImplementedError("Training pipeline — implement in Phase 5")
