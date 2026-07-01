"""
Feature adapters for channel alignment in feature distillation.

Responsibilities (Phase 3+):
- 1×1 conv layers mapping student channels → teacher channels per FPN level
- Trainable adapters (optimized with student) or fixed projection
- Used by FeatureDistillationLoss in src/losses/distillation/feature_loss.py
"""

# Implementation: Phase 3
