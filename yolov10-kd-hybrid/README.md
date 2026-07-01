# Improving Lightweight YOLOv10 Models Through Knowledge Distillation and Hybrid Label Supervision

Final-year research project for improving **YOLOv10-N** / **YOLOv10-S** accuracy while preserving **NMS-free, edge-friendly inference**.

---

## Research Overview

| Aspect | Detail |
|--------|--------|
| **Problem** | Lightweight detectors trade accuracy for speed; YOLOv10 removes NMS via One-to-One assignment but small models underperform |
| **Approach 1** | Hybrid Label Assignment (One-to-Many + One-to-One during training; O2O only at inference) |
| **Approach 2** | Knowledge Distillation from YOLOv10-L/X teacher to YOLOv10-N student |
| **Dataset** | COCO (primary); custom datasets via YAML config |
| **Framework** | PyTorch, Ultralytics YOLOv10, CUDA, TensorBoard |

### Experimental Conditions

1. **Baseline** — Standard YOLOv10-N training
2. **Hybrid** — YOLOv10-N + Hybrid Label Supervision
3. **Hybrid + KD** — Hybrid + Knowledge Distillation (logits, bbox, features)

---

## Project Architecture

```
yolov10-kd-hybrid/
├── configs/                  # YAML experiment & dataset configs
├── data/                     # Dataset mount point (not committed)
├── docs/                     # Research documentation & diagrams
├── scripts/                  # CLI entry points
├── src/                      # Core library (OOP modules)
│   ├── config/               # Config loading & validation
│   ├── data/                 # Dataset pipelines
│   ├── models/               # Teacher-student & YOLO wrappers
│   ├── losses/               # Hybrid supervision & KD losses
│   ├── training/             # Trainers, AMP, DDP
│   ├── evaluation/           # mAP, P, R, FPS
│   ├── inference/            # Single/batch inference
│   ├── export/               # ONNX export
│   ├── deployment/           # Edge benchmarking
│   ├── visualization/        # Plots & result overlays
│   └── utils/                # Logging, checkpoints, seeds
├── tests/                    # Unit tests
├── outputs/                  # Runs, checkpoints, exports (gitignored)
├── requirements.txt
└── README.md
```

---

## Training Flow (High Level)

```mermaid
flowchart TD
    A[Load YAML Config] --> B[Build Dataset & DataLoader]
    B --> C{Experiment Mode}
    C -->|baseline| D[Student YOLOv10-N Only]
    C -->|hybrid| E[Student + Dual-Head Hybrid Loss]
    C -->|hybrid_kd| F[Teacher YOLOv10-L/X + Student]
    F --> G[Forward Teacher frozen]
    F --> H[Forward Student trainable]
    G --> I[Compute KD Losses]
    H --> I
    E --> J[Detection Loss]
    H --> J
    I --> K[Total Loss = Det + λ_kd * KD]
    J --> K
    K --> L[Backward + AMP + Optimizer]
    L --> M[TensorBoard / Checkpoint]
    M --> N[Validation mAP]
```

---

## Inference Flow (High Level)

```mermaid
flowchart TD
    A[Load Student Checkpoint] --> B[Strip Teacher / O2M Heads]
    B --> C[One-to-One Branch Only]
    C --> D[Forward Pass NMS-Free]
    D --> E[Decode Boxes + Scores]
    E --> F[Visualize / Export ONNX]
    F --> G[Edge Device Benchmark FPS]
```

---

## Expected Improvements

| Metric | Baseline N | Hybrid N | Hybrid + KD N |
|--------|------------|----------|---------------|
| mAP@0.5:0.95 | ~38–39 (COCO) | +0.5–1.5 | +1.5–3.0 |
| mAP@0.5 | ~52–54 | +0.5–1.0 | +1.0–2.5 |
| Latency (edge) | Lowest | ~Same | ~Same (student only) |
| FPS | Highest | ~Same | ~Same |

*Estimates depend on training budget, teacher size, and KD loss weights.*

---

## Quick Start (After Implementation Phases)

```bash
# Install
pip install -r requirements.txt

# Train baseline
python scripts/train.py --config configs/baseline/yolov10n_baseline.yaml

# Train hybrid + KD
python scripts/train.py --config configs/distillation/yolov10n_kd_hybrid.yaml

# Evaluate
python scripts/evaluate.py --weights outputs/.../best.pt --data configs/dataset/coco.yaml

# Export ONNX
python scripts/export_onnx.py --weights outputs/.../best.pt --output outputs/export/model.onnx
```

---

## Multi-GPU & Mixed Precision

- **DDP**: Set `training.distributed: true` and launch with `torchrun --nproc_per_node=N scripts/train.py ...`
- **AMP**: Set `training.amp: true` for FP16 autocast + GradScaler

---

## Documentation

| File | Content |
|------|---------|
| [docs/architecture.md](docs/architecture.md) | Module design & data flow |
| [docs/loss_formulation.md](docs/loss_formulation.md) | Mathematical loss definitions |
| [docs/training_flow.md](docs/training_flow.md) | Detailed training/inference pipelines |
| [docs/ablation_studies.md](docs/ablation_studies.md) | Suggested ablations |

---

## License & Attribution

Built on [Ultralytics YOLOv10](https://github.com/ultralytics/ultralytics). See Ultralytics license for model weights and codebase terms.
