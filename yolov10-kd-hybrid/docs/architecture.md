# System Architecture

This document describes the module-level design for the YOLOv10 Knowledge Distillation + Hybrid Supervision project.

---

## Design Principles

1. **Separation of concerns** — Config, data, models, losses, training, and evaluation are isolated packages.
2. **Ultralytics compatibility** — Wrap Ultralytics YOLOv10 rather than reimplementing the full detector.
3. **Experiment-driven configs** — All hyperparameters live in YAML; no magic constants in code.
4. **Teacher-student decoupling** — Teacher is frozen; student is the only deployable artifact.
5. **Inference parity** — Training uses dual branches; export/inference uses One-to-One only.

---

## Module Dependency Graph

```mermaid
flowchart LR
    subgraph scripts
        TR[train.py]
        VA[validate.py]
        EV[evaluate.py]
        IN[inference.py]
        EX[export_onnx.py]
        BE[benchmark_edge.py]
    end

    subgraph src
        CFG[config]
        DAT[data]
        MOD[models]
        LOS[losses]
        TRN[training]
        EVAL[evaluation]
        INF[inference]
        EXP[export]
        DEP[deployment]
        VIS[visualization]
        UTL[utils]
    end

    TR --> CFG
    TR --> DAT
    TR --> MOD
    TR --> LOS
    TR --> TRN
    TR --> UTL

    VA --> EVAL
    EV --> EVAL
    IN --> INF
    EX --> EXP
    BE --> DEP

    TRN --> MOD
    TRN --> LOS
    TRN --> UTL
    EVAL --> MOD
    EVAL --> DAT
    INF --> MOD
    EXP --> MOD
    DEP --> EXP
    VIS --> EVAL
```

---

## Package Descriptions

### `src/config/`

| File | Role |
|------|------|
| `config_loader.py` | Load YAML, merge defaults, validate schema, expose typed `Config` dataclass |

### `src/data/`

| File | Role |
|------|------|
| `dataset_factory.py` | Factory pattern: returns COCO or custom dataset from config |
| `coco_dataset.py` | COCO-format loader; wraps Ultralytics dataset conventions |
| `custom_dataset.py` | YOLO-format (images + labels) for future custom datasets |

### `src/models/`

| File | Role |
|------|------|
| `yolov10_wrapper.py` | Thin wrapper around Ultralytics YOLO with hooks for intermediate features |
| `teacher_student.py` | Dual-model container: frozen teacher + trainable student |
| `feature_adapters.py` | 1×1 conv adapters to align student/teacher feature channel dims for KD |

### `src/losses/`

| File | Role |
|------|------|
| `hybrid_supervision.py` | Combines One-to-Many and One-to-One detection losses |
| `distillation/logit_loss.py` | KL / softened CE on classification logits |
| `distillation/bbox_loss.py` | L1 / GIoU on matched bbox regression outputs |
| `distillation/feature_loss.py` | MSE / cosine on aligned intermediate feature maps |

### `src/training/`

| File | Role |
|------|------|
| `trainer.py` | Base trainer: baseline & hybrid modes, AMP, DDP, checkpoints |
| `distillation_trainer.py` | Extends trainer with teacher forward + KD loss aggregation |
| `callbacks.py` | TensorBoard, LR scheduler hooks, early stopping |

### `src/evaluation/`

| File | Role |
|------|------|
| `metrics.py` | mAP, precision, recall, FPS computation |
| `validator.py` | Validation loop; COCO JSON export for official eval |

### `src/inference/`

| File | Role |
|------|------|
| `predictor.py` | Single image, batch, and video inference (O2O branch only) |

### `src/export/`

| File | Role |
|------|------|
| `onnx_exporter.py` | Export student to ONNX; simplify graph; verify with ONNX Runtime |

### `src/deployment/`

| File | Role |
|------|------|
| `edge_benchmark.py` | Latency, throughput, memory on CPU/GPU/ONNX Runtime |

### `src/visualization/`

| File | Role |
|------|------|
| `result_plotter.py` | PR curves, loss curves, detection overlays |
| `tensorboard_logger.py` | Scalar, image, and histogram logging |

### `src/utils/`

| File | Role |
|------|------|
| `checkpoint.py` | Save/load best & last checkpoints; resume training |
| `distributed.py` | DDP init, rank-aware logging, barrier sync |
| `seed.py` | Reproducibility: seed Python, NumPy, PyTorch, CUDA |
| `logger.py` | Structured logging to file + console |

---

## Teacher-Student Forward Pass (Training)

```
Input Batch (B, 3, H, W)
        │
        ├──────────────────────────────┐
        ▼                              ▼
   Teacher (frozen)              Student (trainable)
        │                              │
        ├─ cls logits (T)            ├─ cls logits (S)
        ├─ bbox preds (T)            ├─ bbox preds (S)
        └─ features {P3,P4,P5}       └─ features {P3,P4,P5}
                │                              │
                └──────────┬───────────────────┘
                           ▼
              KD Losses + Detection Losses
                           ▼
                    Total Loss → backward
```

---

## Hybrid Label Assignment

YOLOv10 uses two assignment strategies during training:

- **One-to-Many (O2M)**: Each GT box matches multiple anchors → richer gradient signal (like traditional YOLO).
- **One-to-One (O2O)**: Each GT box matches exactly one prediction → NMS-free at inference.

At inference, only the **O2O head** is used, eliminating NMS post-processing.

---

## Checkpoint Contents

Student checkpoints store:

- `model_state_dict`
- `optimizer_state_dict`
- `epoch`, `best_map`
- `config` snapshot (YAML hash)

Teacher weights are **not** saved in student checkpoints (reload from pretrained path).
