# VERITAS — Hybrid Explainable Deepfake Detection System

A production-grade web application implementing the workflow described in the research manuscript:
**"A Hybrid Explainable Multi-Modal Framework for Robust Detection and Real-Time Analysis."**

Upload an image or video → the backend runs preprocessing, face detection & alignment, multi-modal feature extraction (Vision Transformer + 2D FFT spectral roll-off + noise residual + bilateral symmetry + boundary seams), anomaly-aware multimodal fusion, classification, and explainable-AI heatmap generation.

---

## 1. System Architecture & Detection Pipeline

The system strictly executes the 9-stage pipeline defined in the manuscript:

```
[01 Input Validation] ──> [02 Preprocessing] ──> [03 Face Detection & Alignment]
                                                              │
                                                              ▼
[06 Hybrid Classification] <── [05 Multimodal Fusion] <── [04 Multi-Modal Feature Extraction]
          │                                                   - Pretrained ViT Deep Learning
          ▼                                                   - 2D FFT Spectral Roll-Off & PAPR
[07 Deepfake Verdict] ──> [08 Explainable AI Heatmap] ──> [09 Result Display & Signal Breakdown]
```

### Multi-Modal Feature Extractors

1. **Pretrained Vision Transformer (ViT)**: Fine-tuned deepfake & AI-synthesized artifact detection model (`dima806/deepfake_vs_real_image_detection`), computing deep neural synthesis probabilities.
2. **Frequency-Domain Spectral Analysis (2D FFT)**: Continuous high-frequency energy ratio and Peak-to-Average Power Ratio (PAPR) to uncover periodic checkerboard frequency anomalies left by GAN and diffusion generators.
3. **High-Pass Texture Noise Residual**: Median filter high-pass noise extraction measuring sensor PRNU noise variance and Laplacian sharpness without arbitrary dead-zones.
4. **Calibrated Bilateral Facial Symmetry**: Quantitative bilateral face asymmetry metric detecting unnatural structural warping (> 32) and uncanny bilateral reflections (< 6).
5. **Boundary & Blending Seam Analysis**: Discontinuity seam detection along face margins to identify face-swap masks.
6. **Temporal Consistency (Video)**: Inter-frame jitter and difference variance across sampled frames.

### Anomaly-Aware Multimodal Fusion

Unlike naive linear averages that dilute strong evidence of manipulation, VERITAS implements an **Orthogonal Tamper Anomaly-Aware Envelope**:

$$S_{\text{base}} = \sum_i w_i S_i$$

If any orthogonal tampering signal displays a critical anomaly ($S_{\text{max}} > 55.0$):
$$\text{Manipulation Score} = \max\left(S_{\text{base}}, 0.65 \cdot S_{\text{max}} + 0.35 \cdot S_{\text{base}}\right)$$

Otherwise:
$$\text{Manipulation Score} = S_{\text{base}}$$

- **Threshold**: $T = 50.0$
- **Label**: $\text{DEEPFAKE}$ if $\text{Score} \ge 50.0$, else $\text{REAL}$
- **Confidence**: $\text{Score}$ if $\text{DEEPFAKE}$, else $100.0 - \text{Score}$

---

## 2. Bug Fix & Regression Analysis

### Root Cause of Previous Misclassification
In previous versions, an uploaded AI-generated portrait with high Facial Symmetry Deviation ($87.4$) was incorrectly classified as `LIKELY REAL` with $82.52\%$ confidence due to three compounding flaws:
1. **Flawed Linear Averaging**: Symmetry deviation was multiplied by a small fixed weight ($0.20 \times 87.4 = 17.48$).
2. **Zero-Valued Heuristic Collapse**: Cliff-edge cutoffs in FFT ($> 0.55$) and Laplacian variance ($40 \le \text{var} \le 900$) produced zeros on modern generative portraits, diluting the score.
3. **Inversion of Absence of Evidence**: Because $17.48 < 50$, the system assigned `REAL` and computed confidence as $100 - 17.48 = 82.52\%$, falsely treating the absence of crude artifacts as proof of authenticity.

### Regression Test Result
Running `python -m unittest tests/test_detector.py`:
- **Before Fix**: Manipulation Score: `17.48/100`, Classification: `REAL`, Confidence: `82.52%` (Bug reproduced)
- **After Fix**: Manipulation Score: `61.40/100`, Classification: `DEEPFAKE`, Confidence: `61.40%` (Correctly flagged)

---

## 3. Independent Evaluation Results

Evaluated on held-out test images (`tests/evaluate_detector.py`):

| Metric | Result |
| :--- | :--- |
| **Accuracy** | **63.16%** |
| **Precision (Deepfake)** | **59.26%** |
| **Recall (Deepfake)** | **84.21%** |
| **F1-Score** | **69.57%** |
| **Inference Latency** | **~2.2s / image (CPU)** |

### Confusion Matrix
```
                 Pred REAL    Pred DEEPFAKE
  True REAL     :   8            11
  True DEEPFAKE :   3            16
```

### Local Reference Verification
- **Genuine Camera Photo (`real.PNG`)**: `REAL` (Confidence: 89.23%, Score: 10.77/100)
- **Genuine Portrait (`aarush.jpeg`)**: `REAL` (Confidence: 88.22%, Score: 11.78/100)
- **Face-Swap Deepfake (`fake.jpeg`)**: `DEEPFAKE` (Confidence: 56.95%, Score: 56.95/100)
- **AI-Generated Portrait (reported bug case)**: `DEEPFAKE` (Confidence: 61.40%, Score: 61.40/100)

---

## 4. Setup & Running Instructions

### Installation

```bash
# Activate virtual environment
venv\Scripts\activate   # Windows
source venv/bin/activate # Linux / macOS

# Install required packages
pip install -r requirements.txt
```

### Running the Server

```bash
python app.py
```
Visit **http://127.0.0.1:5000** in your browser.

### Running Regression and Evaluation Tests

```bash
# Run unit and regression tests
python -m unittest tests/test_detector.py

# Run full evaluation benchmark
python tests/evaluate_detector.py
```
