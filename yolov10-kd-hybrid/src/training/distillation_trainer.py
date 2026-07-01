"""
Knowledge distillation trainer extending BaseTrainer.

Responsibilities (Phase 5+):
- Teacher forward (frozen) + student forward each batch
- Compute L_hybrid + α·L_logit + β·L_bbox + γ·L_feat
- KD weight warmup schedule over first N epochs
- Log individual loss components to TensorBoard
"""

# Implementation: Phase 5
