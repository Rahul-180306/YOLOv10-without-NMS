# Loss Formulation

Mathematical definitions for detection, hybrid supervision, and knowledge distillation losses.

---

## 1. Baseline Detection Loss (YOLOv10)

For each image, YOLOv10 optimizes a composite detection loss:

\[
\mathcal{L}_{\text{det}} = \lambda_{\text{box}} \mathcal{L}_{\text{box}} + \lambda_{\text{cls}} \mathcal{L}_{\text{cls}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{dfl}}
\]

| Term | Description |
|------|-------------|
| \(\mathcal{L}_{\text{box}}\) | CIoU / GIoU between predicted and assigned GT boxes |
| \(\mathcal{L}_{\text{cls}}\) | Binary cross-entropy (or varifocal loss) on class scores |
| \(\mathcal{L}_{\text{dfl}}\) | Distribution Focal Loss for bbox fine-grained regression |

---

## 2. Hybrid Label Supervision Loss

During training, both O2M and O2O branches are active:

\[
\mathcal{L}_{\text{hybrid}} = \mathcal{L}_{\text{det}}^{\text{O2M}} + \mathcal{L}_{\text{det}}^{\text{O2O}}
\]

**Why both branches?**

- **O2M** provides dense supervision (multiple positives per object) → faster convergence, better feature learning.
- **O2O** enforces the one-prediction-per-object constraint needed for NMS-free inference.

The student learns representations useful for both objectives; at deploy time only O2O is evaluated.

---

## 3. Knowledge Distillation — Total Loss

\[
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{hybrid}} + \alpha \mathcal{L}_{\text{KD-logit}} + \beta \mathcal{L}_{\text{KD-bbox}} + \gamma \mathcal{L}_{\text{KD-feat}}
\]

Hyperparameters \(\alpha, \beta, \gamma\) are set in `configs/distillation/yolov10n_kd_hybrid.yaml`.

---

## 4. Logit Distillation Loss

**Purpose:** Transfer soft class probability structure from teacher to student. Soft targets encode inter-class similarity and reduce overconfident student predictions.

For matched anchor \(i\) and class dimension \(c\):

\[
p_i^T = \text{softmax}\left(\frac{z_i^T}{\tau}\right), \quad p_i^S = \text{softmax}\left(\frac{z_i^S}{\tau}\right)
\]

\[
\mathcal{L}_{\text{KD-logit}} = \tau^2 \cdot \frac{1}{N} \sum_{i=1}^{N} \text{KL}\left( p_i^T \,\|\, p_i^S \right)
\]

- \(z^T, z^S\): teacher and student classification logits
- \(\tau\): temperature (typical range 2–5)
- \(\tau^2\) scaling preserves gradient magnitude as \(\tau \to \infty\) (Hinton et al.)

**Why needed:** Lightweight models have limited capacity; mimicking teacher softmax distributions regularizes the student's decision boundaries.

---

## 5. Bounding Box Distillation Loss

**Purpose:** Transfer precise spatial localization knowledge from the larger teacher.

For positive assignments matched between teacher and student:

\[
\mathcal{L}_{\text{KD-bbox}} = \frac{1}{N_{\text{pos}}} \sum_{i \in \mathcal{P}} \left[ \lambda_1 \| b_i^S - b_i^T \|_1 + \lambda_2 \left(1 - \text{GIoU}(b_i^S, b_i^T)\right) \right]
\]

- \(b_i\): decoded box coordinates \((x, y, w, h)\) or DFL distributions
- \(\mathcal{P}\): set of positive anchors (same assignment as detection or teacher-guided matching)

**Why needed:** Small models often regress boxes poorly on small objects; teacher bbox targets act as a regression prior.

---

## 6. Feature Distillation Loss

**Purpose:** Align intermediate representations so the student backbone/neck learns richer semantic features without increasing inference FLOPs.

Let \(\phi_l^T, \phi_l^S\) be feature maps at layer \(l \in \{P3, P4, P5\}\). Adapters \(A_l\) project student channels to teacher dimensions:

\[
\mathcal{L}_{\text{KD-feat}} = \sum_{l \in \mathcal{L}} w_l \cdot \frac{1}{C_l H_l W_l} \left\| A_l(\phi_l^S) - \phi_l^T \right\|_2^2
\]

Alternative (cosine similarity):

\[
\mathcal{L}_{\text{KD-feat}}^{\text{cos}} = \sum_l w_l \left(1 - \frac{\langle A_l(\phi_l^S), \phi_l^T \rangle}{\|A_l(\phi_l^S)\| \|\phi_l^T\|}\right)
\]

**Why needed:** Logit/bbox KD operates at the detection head; feature KD improves the shared backbone early in the network where capacity bottlenecks hurt most.

---

## 7. Loss Weighting Strategy

Recommended starting weights (tune via ablation):

| Loss | Symbol | Suggested |
|------|--------|-----------|
| Hybrid detection | — | 1.0 (Ultralytics default) |
| Logit KD | \(\alpha\) | 0.5 – 1.0 |
| Bbox KD | \(\beta\) | 2.0 – 5.0 |
| Feature KD | \(\gamma\) | 0.1 – 1.0 |

Use **warmup**: ramp \(\alpha, \beta, \gamma\) from 0 over first 3–5 epochs so detection loss stabilizes first.

---

## 8. Validation Metrics

| Metric | Formula / Source |
|--------|------------------|
| **mAP@0.5:0.95** | COCO primary metric; mean AP over IoU 0.50:0.05:0.95 |
| **mAP@0.5** | AP at IoU threshold 0.5 |
| **Precision** | TP / (TP + FP) |
| **Recall** | TP / (TP + FN) |
| **FPS** | \(1000 / \text{mean latency (ms)}\) on target device, batch=1 |
