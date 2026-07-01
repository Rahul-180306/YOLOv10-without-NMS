"""
Ultralytics YOLOv10 wrapper with feature extraction hooks.

Responsibilities (Phase 3+):
- Load YOLOv10-N/S/L/X from Ultralytics
- Register forward hooks on P3, P4, P5 neck outputs
- Expose separate O2M and O2O head outputs for hybrid training
- Strip auxiliary heads for inference/export
"""

# Implementation: Phase 3
