
# VERITAS
### Hybrid Explainable Multi-Modal Deepfake Detection System

<p align="center">
  <strong>Detecting Digital Manipulation Through Intelligent AI-Powered Forensics</strong>
</p>

---

## Overview

**VERITAS** is an AI-powered deepfake detection and digital media forensics platform designed to identify potentially manipulated and AI-generated images and videos.

The system combines Deep Learning with traditional digital image forensics to examine visual inconsistencies, synthetic artifacts, facial irregularities, frequency-domain patterns, and temporal variations.

Powered by a pretrained Vision Transformer (ViT), OpenCV-based forensic analysis, and an anomaly-aware multimodal fusion mechanism, VERITAS evaluates multiple independent signals to generate a manipulation score, classification verdict, and visual explanation of detected anomalies.

Unlike approaches that rely exclusively on visual classification, VERITAS integrates complementary forensic techniques to provide a more comprehensive analysis of digital media.

**Core Objective:** To improve the identification and explainability of manipulated digital content through a hybrid AI and image-forensics approach.

## Key Features

- **Image Deepfake Detection:** Analyzes uploaded images to identify potential AI-generated or manipulated content.
- **Video Analysis:** Samples video frames and evaluates visual and temporal inconsistencies.
- **Vision Transformer Integration:** Uses a pretrained deep learning model to identify synthetic visual patterns.
- **Frequency-Domain Forensics:** Applies 2D Fast Fourier Transform (FFT) to examine unusual spectral patterns.
- **Texture & Noise Analysis:** Examines high-pass residuals, noise variance, and image sharpness.
- **Facial Symmetry Analysis:** Measures bilateral facial irregularities and structural inconsistencies.
- **Boundary Artifact Detection:** Examines facial boundaries for potential blending and manipulation seams.
- **Anomaly-Aware Fusion:** Combines independent forensic signals while preserving strong anomaly evidence.
- **Explainable AI Heatmaps:** Generates visual anomaly maps to help interpret suspicious image regions.
- **Detailed Forensic Breakdown:** Displays manipulation scores, feature-level analysis, confidence, and processing information.

## Detection Architecture

VERITAS follows a structured nine-stage detection pipeline.

```text
          INPUT MEDIA
         (Image / Video)
                |
                v
       01. Input Validation
                |
                v
        02. Preprocessing
                |
                v
     03. Face Detection & Alignment
                |
                v
    04. Multi-Modal Feature Extraction
                |
       +--------+---------+
       |        |         |
       v        v         v
      ViT      FFT     Texture
       |        |         |
       +--------+---------+
                |
       Facial Symmetry
       Boundary Analysis
       Temporal Analysis
                |
                v
       05. Multi-Modal Fusion
                |
                v
       06. Hybrid Classification
                |
                v
        07. Detection Verdict
                |
                v
       08. Explainable AI Heatmap
                |
                v
       09. Forensic Result Dashboard
```

## Technical Methodology

### 1. Deep Learning – Vision Transformer

VERITAS integrates a pretrained Vision Transformer model:

`dima806/deepfake_vs_real_image_detection`

The model processes image inputs and generates classification probabilities associated with real and fake visual content.

### 2. Frequency-Domain Analysis

Uses 2D Fast Fourier Transform (FFT) to examine frequency characteristics of digital images.

Key indicators:
- Spectral roll-off
- High-frequency energy distribution
- Peak-to-Average Power Ratio (PAPR)

These measurements help identify potential synthetic image-generation artifacts.

### 3. Texture and Noise Residual Analysis

Examines image texture and high-frequency residual patterns using median filtering and image-gradient analysis.

This stage evaluates:
- Noise variance
- High-pass residual characteristics
- Laplacian sharpness

### 4. Facial Symmetry Analysis

Evaluates bilateral facial symmetry to identify potential structural irregularities.

The analysis measures differences between corresponding regions of the detected face.

### 5. Boundary and Blending Seam Analysis

Examines facial boundaries and surrounding regions to identify potential inconsistencies associated with face replacement and blending operations.

### 6. Temporal Consistency Analysis

For video inputs, the system samples frames and evaluates inter-frame differences and temporal variations to identify potential visual inconsistencies.

### 7. Anomaly-Aware Multi-Modal Fusion

The system combines individual forensic scores using a weighted fusion mechanism.

A baseline manipulation score is calculated as:

\[
S_{base}=\sum_i w_iS_i
\]

When a critical independent anomaly exceeds the defined threshold, an anomaly-aware adjustment is applied:

\[
S_{final}=\max(S_{base},0.65S_{max}+0.35S_{base})
\]

This mechanism helps prevent significant individual anomalies from being diluted by lower scores from other feature extractors.

**Classification Threshold:** 50/100

- Score ≥ 50: DEEPFAKE
- Score < 50: REAL

The manipulation score and derived confidence are displayed separately from the individual forensic feature scores.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core development |
| Flask | Web application backend |
| PyTorch | Deep learning inference |
| Hugging Face Transformers | Pretrained Vision Transformer |
| OpenCV | Image and video processing |
| NumPy | Numerical and frequency-domain analysis |
| Pillow | Image processing |
| Scikit-learn | Evaluation metrics |
| HTML5 | Frontend structure |
| CSS3 | User interface |
| JavaScript | Frontend interactions |

## Evaluation & Performance

The project includes an independent evaluation script that assesses the detector using separate real and AI-generated image samples.

### Reported Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 63.16% |
| Precision (Deepfake) | 59.26% |
| Recall (Deepfake) | 84.21% |
| F1-Score | 69.57% |
| Average Inference Latency | ~2.2 seconds/image (CPU) |

### Confusion Matrix

| Actual / Predicted | REAL | DEEPFAKE |
|---|---:|---:|
| REAL | 8 | 11 |
| DEEPFAKE | 3 | 16 |

*These are the reported results from the included evaluation documentation. Performance may vary depending on hardware, dataset composition, and model availability.*

## Project Structure

```text
VERITAS/
│
├── app.py
├── README.md
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   │
│   ├── js/
│   │   └── script.js
│   │
│   └── uploads/
│
└── tests/
    ├── evaluate_detector.py
    ├── test_detector.py
    ├── test_api_client.py
    │
    └── dataset/
        ├── real/
        └── ai_generated/
```

## Installation & Execution

### Prerequisites

- Python 3.9+
- pip package manager
- Git
- Internet connection for initial pretrained model download

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/VERITAS-Hybrid-Deepfake-Detection.git
```

### Step 2: Navigate to the Project

```bash
cd VERITAS-Hybrid-Deepfake-Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Launch the Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000/
```

The pretrained Vision Transformer weights are downloaded and loaded when required for the first analysis.

## Testing & Validation

VERITAS includes regression tests and an independent evaluation script.

**Run regression tests:**

```bash
python -m unittest tests/test_detector.py
```

**Run independent dataset evaluation:**

```bash
python tests/evaluate_detector.py
```

The evaluation script reports:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Average Inference Latency

## Security & Privacy

- Uploaded media is processed through the application backend.
- Supported image and video formats are restricted.
- Upload size is limited to 100 MB.
- Uploaded files are stored in the application's upload directory.

Do not upload confidential or sensitive media to an untrusted deployment. Review file retention, access controls, and deployment security before accepting public uploads.

## Future Scope

VERITAS can be extended into a more comprehensive digital media verification platform through:

- **Audio Deepfake Detection:** Integrating audio analysis and speech-manipulation detection.
- **Advanced Temporal Intelligence:** Exploring more sophisticated video-level consistency models.
- **Explainable Deep Learning:** Integrating model-specific explainability methods such as Grad-CAM.
- **Model Ensemble Optimization:** Evaluating additional deep learning architectures for improved generalization.
- **Media Authenticity Verification:** Exploring metadata analysis and digital provenance verification.
- **Real-Time Analysis:** Investigating optimized inference for live video streams.
- **Robustness Testing:** Evaluating performance against compression, resizing, and previously unseen generation techniques.

## Limitations

- Detection results are probabilistic and should not be treated as definitive proof of manipulation.
- Performance depends on the pretrained model and the quality and diversity of evaluation data.
- Heuristic forensic indicators may produce false positives or false negatives.
- Video analysis uses sampled frames rather than continuous frame-by-frame processing.
- The reported evaluation results are based on a limited test dataset and should not be generalized to all deepfake technologies.

## Project Information

**Project Name:** VERITAS – Hybrid Explainable Multi-Modal Deepfake Detection System

**Domain:** Artificial Intelligence | Machine Learning | Computer Vision | Digital Forensics

**Development:** Python, Flask and Deep Learning

**Institution:** Shah & Anchor Kutchhi Engineering College

## Author

**Aarya Mhatre**

B.Tech – Computer Engineering

GitHub: https://github.com/YOUR-aarya-214
---

<p align="center">
  <strong>VERITAS</strong><br>
  <em>Detecting beyond appearances. Building trust in digital media.</em>
</p>
