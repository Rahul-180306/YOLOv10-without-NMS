# Training & Inference Flow

Detailed step-by-step pipelines for each experiment mode.

---

## Training Flow Diagram

```mermaid
sequenceDiagram
    participant CLI as scripts/train.py
    participant CFG as ConfigLoader
    participant DS as DatasetFactory
    participant TS as TeacherStudent
    participant TR as Trainer
    participant TB as TensorBoard

    CLI->>CFG: load YAML config
    CFG->>DS: build train/val datasets
    CLI->>TS: init teacher (optional) + student
    CLI->>TR: create Baseline / Hybrid / KD trainer

    loop Each Epoch
        loop Each Batch
            TR->>DS: fetch batch (images, labels)
            alt KD Mode
                TR->>TS: teacher.forward (no_grad)
                TR->>TS: student.forward
                TR->>TR: L_det + L_kd_logit + L_kd_bbox + L_kd_feat
            else Hybrid Mode
                TR->>TS: student.forward (O2M + O2O)
                TR->>TR: L_hybrid
            else Baseline
                TR->>TS: student.forward
                TR->>TR: L_det
            end
            TR->>TR: AMP backward + optimizer step
            TR->>TB: log scalars
        end
        TR->>TR: validation mAP
        TR->>TR: save checkpoint if best
    end
```

---

## Inference Flow Diagram

```mermaid
sequenceDiagram
    participant CLI as scripts/inference.py
    participant MOD as YOLOv10Wrapper
    participant PR as Predictor
    participant VIS as ResultPlotter

    CLI->>MOD: load student weights (best.pt)
    MOD->>MOD: disable O2M head / teacher hooks
    CLI->>PR: create predictor (conf, iou thresholds)

    loop Each Image
        PR->>MOD: preprocess → tensor
        MOD->>MOD: forward O2O branch only
        MOD->>PR: raw predictions
        PR->>PR: decode boxes + scores (no NMS)
        PR->>VIS: draw boxes + labels
        VIS->>CLI: save / display result
    end
```

---

## Mode Comparison

| Step | Baseline | Hybrid | Hybrid + KD |
|------|----------|--------|-------------|
| Models loaded | Student | Student | Teacher + Student |
| Forward passes / batch | 1 | 1 (dual head) | 2 (teacher frozen) |
| Losses | \(\mathcal{L}_{det}\) | \(\mathcal{L}_{O2M} + \mathcal{L}_{O2O}\) | Hybrid + KD losses |
| Inference model | Student O2O | Student O2O | Student O2O |
| Extra memory | — | Minimal | Teacher activations |

---

## Multi-GPU Training (DDP)

```bash
torchrun --nproc_per_node=4 scripts/train.py \
    --config configs/distillation/yolov10n_kd_hybrid.yaml
```

1. `distributed.init_process_group()` in `src/utils/distributed.py`
2. Each rank gets `DistributedSampler` for train/val
3. Model wrapped with `DistributedDataParallel`
4. Rank 0 only: TensorBoard, checkpoint I/O
5. `GradScaler` for AMP on all ranks

---

## Mixed Precision (FP16)

```python
with torch.cuda.amp.autocast(enabled=config.training.amp):
    outputs = model(batch)
    loss = criterion(outputs, targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

Teacher forward always uses `torch.no_grad()`; student uses AMP when enabled.

---

## Checkpoint & Resume

Checkpoints saved to `outputs/<experiment_name>/checkpoints/`:

- `last.pt` — every epoch
- `best.pt` — highest val mAP@0.5:0.95

Resume: `--resume outputs/.../checkpoints/last.pt`

---

## ONNX Export → Edge Test

```mermaid
flowchart LR
    A[best.pt] --> B[export_onnx.py]
    B --> C[model.onnx]
    C --> D[onnxsim simplify]
    D --> E[benchmark_edge.py]
    E --> F[FPS / latency report]
```

Edge benchmark reports: mean/median latency, P95, FPS, peak memory.
