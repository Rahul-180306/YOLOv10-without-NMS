# Suggested Ablation Studies

Structured experiments to isolate contributions and support the research thesis.

---

## Primary Ablation Table

| ID | Experiment | Purpose |
|----|------------|---------|
| A0 | YOLOv10-N baseline | Lower bound |
| A1 | YOLOv10-N + Hybrid only | Isolate hybrid label benefit |
| A2 | A1 + Logit KD only | Isolate classification transfer |
| A3 | A1 + Bbox KD only | Isolate localization transfer |
| A4 | A1 + Feature KD only | Isolate representation transfer |
| A5 | A1 + Logit + Bbox KD | Pairwise combination |
| A6 | A1 + Full KD (all three) | Full proposed method |
| A7 | Teacher YOLOv10-L vs X | Teacher capacity sensitivity |

---

## Hyperparameter Ablations

### KD loss weights

Fix architecture; sweep \(\alpha, \beta, \gamma\):

- \(\alpha \in \{0.25, 0.5, 1.0\}\)
- \(\beta \in \{1, 2, 5\}\)
- \(\gamma \in \{0.1, 0.5, 1.0\}\)

### Temperature \(\tau\)

- \(\tau \in \{1, 2, 4, 8\}\) for logit KD

### Feature layers

- Distill from `{P3}`, `{P4}`, `{P5}`, `{P3,P4,P5}` individually and combined

### KD warmup epochs

- Ramp KD weights over `{0, 3, 5, 10}` epochs

---

## Architecture Ablations

| Variable | Options |
|----------|---------|
| Student | YOLOv10-N, YOLOv10-S |
| Teacher | YOLOv10-L, YOLOv10-X |
| Adapter type | 1×1 conv vs linear projection |
| Feature loss | MSE vs cosine |

---

## Training Budget Ablations

- Epochs: 100 vs 300 (match Ultralytics COCO recipe)
- Image size: 640 vs 512 (edge resolution)
- Batch size: effect on KD stability with DDP

---

## Metrics to Report (All Ablations)

| Metric | Notes |
|--------|-------|
| mAP@0.5:0.95 | Primary accuracy |
| mAP@0.5 | Large-object sensitivity |
| mAP small/medium/large | COCO breakdown |
| Params (M) | Student only |
| FLOPs (G) | Student @640 |
| Latency (ms) | Batch=1, edge device |
| FPS | Derived |
| Training time (h) | Fair comparison |

---

## Expected Findings (Hypotheses)

1. **Hybrid alone (A1)** → +0.5–1.5 mAP with negligible latency change.
2. **Feature KD (A4)** → largest gain on small objects.
3. **Bbox KD (A3)** → largest gain on localization-sensitive classes.
4. **Full KD (A6)** → synergistic; best overall mAP.
5. **YOLOv10-X teacher (A7)** → diminishing returns vs YOLOv10-L for 2× train cost.

---

## Reporting Template

For each ablation row, report in a table:

```
| Method | mAP50-95 | mAP50 | Params | Latency | FPS | Δ mAP vs A0 |
```

Include PR curves and example visualizations in `outputs/<exp>/visualizations/`.
