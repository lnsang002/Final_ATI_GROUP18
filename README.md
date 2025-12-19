# 👁️ Multi-label Eye Disease Classification using Deep Learning

## 1. Project Overview

This project focuses on **multi-label classification of eye diseases** from retinal images using deep learning. Unlike traditional single-label classification, one eye image may contain multiple diseases simultaneously, which makes the task significantly more challenging and clinically realistic.

The main objective is to **prioritize disease detection (high recall)** rather than perfect precision, aligning with real-world medical screening scenarios, where missing a disease is more critical than a false alarm.

---

## 2. Diseases (Classes)

The model predicts **8 eye conditions**:

| Code | Disease |
|------|---------|
| **N** | Normal |
| **D** | Diabetic Retinopathy |
| **G** | Glaucoma |
| **C** | Cataract |
| **A** | Age-related Macular Degeneration |
| **H** | Hypertension |
| **M** | Myopia |
| **O** | Other abnormalities |

> **Note:** This is a **multi-label problem**, not multi-class. An image can belong to multiple diseases at the same time.

---

## 3. Dataset Characteristics

### 3.1 Data Imbalance

The dataset is **highly imbalanced**, which reflects real-world medical data:

- Normal and Diabetic cases dominate the dataset
- Rare diseases (e.g. Hypertension, Glaucoma) have very few samples

This imbalance strongly affects:

- Precision–Recall trade-off
- Threshold selection
- Per-class performance

> **Important:** Because of this, **Accuracy is not a reliable metric** in this project.

---

## 4. Model & Training Strategy

- **CNN-based architecture** (transfer learning)
- **Sigmoid activation** for multi-label output
- **Binary Cross-Entropy loss**
- **Data augmentation** to reduce overfitting

The model outputs a probability vector of shape `(8,)` for each image.

**Example:**

```
[N, D, G, C, A, H, M, O]
[0.12, 0.34, 0.78, 0.05, 0.11, 0.02, 0.90, 0.01]
```

---

## 5. Threshold Strategy (Critical Design Choice)

### 5.1 Why Threshold Matters

In multi-label classification, predictions depend on a decision threshold:

```python
predicted_label = (probability > threshold)
```

| Threshold | Effect | Precision | Recall |
|-----------|--------|-----------|--------|
| **High** (e.g. 0.5) | Fewer predictions | Higher | Lower |
| **Low** (e.g. 0.3) | More predictions | Lower | Higher |

### 5.2 Medical Motivation

In medical screening:

- **Missing a disease** = high risk ❌
- **False positive** = acceptable (can be reviewed by doctors) ✅

Therefore, this project intentionally **lowers the threshold to 0.3** to maximize recall.

---

## 6. Evaluation Metrics

### 6.1 Classification Report (After Threshold = 0.3)

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| **N** | 0.6591 | 0.2019 | 0.3091 |
| **D** | 0.6000 | 0.2151 | 0.3167 |
| **G** | 0.3011 | 0.7000 | 0.4211 |
| **C** | 0.6957 | 1.0000 | 0.8205 |
| **A** | 0.6136 | 0.6923 | 0.6506 |
| **H** | 0.1852 | 0.4348 | 0.2597 |
| **M** | 0.7826 | 0.9730 | 0.8675 |
| **O** | 0.5000 | 0.0111 | 0.0217 |

**Overall Metrics:**

- **Macro F1:** 0.4584
- **Micro F1:** 0.3909
- **Weighted F1:** 0.3486

### 6.2 Interpretation

- ✅ **High recall** for critical diseases (Cataract, Myopia)
- ⚠️ **Poor performance** on O (Other) due to:
  - Severe data imbalance
  - Heterogeneous visual patterns

> **Macro F1** is the main metric of interest, as it treats all diseases equally.

---

## 7. PR-AUC (Average Precision)

PR-AUC is especially important for imbalanced datasets.

| Disease | PR-AUC |
|---------|--------|
| **Cataract (C)** | 0.9474 |
| **Myopia (M)** | 0.9315 |
| **Other (O)** | 0.1407 |

- **High PR-AUC** → model ranks positives well ✅
- **Low PR-AUC** → model struggles even before thresholding ⚠️

---

## 8. Qualitative Analysis (Case Studies)

The project includes **3 visual case studies**:

### Case 1 – Correct Prediction (Good Case)
- Disease detected correctly
- High confidence
- Clinically meaningful

### Case 2 – Incorrect Prediction (Error Analysis)
- False positive / false negative
- Used to analyze model weaknesses

### Case 3 – Random Sample
- Neutral inspection
- Shows general model behavior

**Each case visualizes:**
- Original retinal image
- Ground truth labels
- Predicted probabilities
- Threshold line

---

## 9. Before vs After Threshold – Is It Valid?

**YES**, this is fully acceptable and common practice ✅

- Training is unchanged
- Only the decision rule is adjusted
- No retraining required
- Threshold tuning is considered **post-processing, not cheating**.

**However:**
- Only one threshold should be reported as the final result
- Earlier thresholds should be mentioned as analysis, not final performance

---

## 10. Reproducibility Instructions

### 10.1 Environment

- Python >= 3.9
- TensorFlow / Keras
- NumPy
- scikit-learn
- matplotlib
- seaborn

### 10.2 Steps to Reproduce

1. **Clone repository**
   ```bash
   git clone <repo-url>
   cd eye-disease-classification
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Open notebook**
   - `ATI_FINAL.ipynb`

4. **Run all cells sequentially:**
   - Load data
   - Train model
   - Evaluate metrics
   - Visualize case studies

5. **(Optional) Change threshold:**
   ```python
   THRESHOLD = 0.3
   ```

---

## 11. Limitations & Future Work

### Current Limitations

- Severe data imbalance affects rare diseases
- No clinical metadata (age, gender)
- Single-view retinal images only

### Future Improvements

- Class-specific thresholds
- Focal loss
- Cost-sensitive learning
- Doctor-in-the-loop validation

---

## 12. Final Note

> ⚠️ **Important:** This project is **not designed to replace medical professionals**. It serves as a decision-support and screening tool, helping prioritize high-risk cases for further examination.

---

## 📚 Resources

- 📊 **Presentation Slides:** [Canva Design](https://www.canva.com/design/DAG71Uei8r0/EP6__C0CFLFHaonM6nIQdw/edit)
- 🎥 **Video Demo:** [YouTube](https://youtu.be/G6Ro908xtn4)

---

*Last updated: 2024*
