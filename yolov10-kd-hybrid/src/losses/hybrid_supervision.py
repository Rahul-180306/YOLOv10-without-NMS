"""
Hybrid label supervision loss combiner.

Responsibilities (Phase 4+):
- Aggregate One-to-Many and One-to-One detection losses
- Apply configurable o2m_weight and o2o_weight from config
- Interface with Ultralytics internal loss when available
"""

# Implementation: Phase 4
