"""
Teacher-Student dual-model architecture.

Responsibilities (Phase 3+):
- Initialize frozen teacher (YOLOv10-L/X) and trainable student (YOLOv10-N/S)
- Single entry point: forward(batch) → teacher_outputs, student_outputs
- Ensure teacher always runs under torch.no_grad()
- Only student parameters appear in optimizer
"""

# Implementation: Phase 3
