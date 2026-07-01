"""
Bounding box distillation loss.

Formulation:
    L_KD-bbox = (1/N) Σ [ λ1·L1(b_S, b_T) + λ2·(1 - GIoU(b_S, b_T)) ]

Responsibilities (Phase 4+):
- Distill decoded or DFL box outputs on positive assignments
- Teacher-guided matching for anchor alignment
"""

# Implementation: Phase 4
