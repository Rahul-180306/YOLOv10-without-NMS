"""
Classification logit distillation loss.

Formulation:
    L_KD-logit = τ² · KL(softmax(z_T/τ) || softmax(z_S/τ))

Responsibilities (Phase 4+):
- Temperature-scaled KL divergence on matched anchor logits
- Support class-agnostic objectness distillation if needed
"""

# Implementation: Phase 4
