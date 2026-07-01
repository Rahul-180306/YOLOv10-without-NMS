"""
Intermediate feature map distillation loss.

Formulation:
    L_KD-feat = Σ_l w_l · MSE(A_l(φ_S^l), φ_T^l)

Responsibilities (Phase 4+):
- MSE or cosine loss on aligned P3/P4/P5 features
- Per-layer weighting from config
"""

# Implementation: Phase 4
