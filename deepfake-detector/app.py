"""
Hybrid Explainable Multi-Modal Deepfake Detection System
=========================================================
Production-grade Flask backend implementing the workflow described in the project manuscript:
1. Input Validation & Secure Ingestion
2. Preprocessing & Normalization
3. Face Detection & Alignment (with whole-frame fallback)
4. Multi-Modal Feature Extraction:
   - Deep Learning ViT Synthesized Artifact Detection (Pretrained Transformer)
   - Frequency-Domain Spectral Analysis (2D FFT roll-off & PAPR grid detection)
   - High-Pass Texture Residual & Noise Variance Analysis
   - Calibrated Bilateral Facial Symmetry Deviation Analysis
   - Boundary & Blending Seam Artifact Detection
   - Inter-Frame Temporal Consistency Analysis (for Video)
5. Anomaly-Aware Multimodal Fusion (OrthogonalTamper Envelope)
6. Calibrated Hybrid Classification & Confidence Derivation
7. Explainable AI Heatmap Generation (Grad-CAM-inspired localized anomaly map)
8. Result & Forensic Breakdown Delivery
"""

import os
import io
import base64
import uuid
import time
import logging

import cv2
import numpy as np
import torch
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from transformers import AutoImageProcessor, AutoModelForImageClassification

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, "static", "uploads")
ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "bmp", "webp"}
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_VIDEO_FRAMES = 12  # frames sampled evenly across the video for analysis

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ----------------------------------------------------------------------
# Deep Learning Model Management (HuggingFace ViT Backbone)
# ----------------------------------------------------------------------
DL_MODEL_ID = "dima806/deepfake_vs_real_image_detection"
_dl_processor = None
_dl_model = None


def get_dl_model():
    """Load and cache the pretrained deep learning model.
    Raises RuntimeError if weights cannot be loaded, enabling explicit
    failure reporting instead of silent fallback to REAL.
    """
    global _dl_processor, _dl_model
    if _dl_processor is None or _dl_model is None:
        try:
            logger.info("Initializing Pretrained ViT Deepfake Detector: %s", DL_MODEL_ID)
            _dl_processor = AutoImageProcessor.from_pretrained(DL_MODEL_ID)
            _dl_model = AutoModelForImageClassification.from_pretrained(DL_MODEL_ID)
            _dl_model.eval()
            logger.info("Deep learning model loaded successfully.")
        except Exception as exc:
            logger.error("Failed to load deep learning model %s: %s", DL_MODEL_ID, exc)
            raise RuntimeError(f"Pretrained detection model '{DL_MODEL_ID}' unavailable: {exc}")
    return _dl_processor, _dl_model


def deep_learning_score(img_bgr):
    """Inference through pretrained Vision Transformer.
    Returns:
        score: float in [0, 100] representing synthetic/deepfake probability
        p_fake: float raw percentage
    """
    proc, model = get_dl_model()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    with torch.no_grad():
        inputs = proc(images=pil_img, return_tensors="pt")
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]

    # Map labels dynamically: id2label {0: 'Real', 1: 'Fake'}
    fake_idx = 1
    for idx, lbl in model.config.id2label.items():
        if "fake" in lbl.lower() or "artificial" in lbl.lower() or "synth" in lbl.lower():
            fake_idx = int(idx)
            break

    p_fake = float(probs[fake_idx].item()) * 100.0
    score = float(np.clip(p_fake, 0.0, 100.0))
    return score, round(p_fake, 2)


# ----------------------------------------------------------------------
# Utility helpers
# ----------------------------------------------------------------------

def allowed_file(filename, allowed_set):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set


def encode_image_b64(img_bgr):
    """Encode a BGR OpenCV image to a base64 PNG data-URI string."""
    if img_bgr is None or img_bgr.size == 0:
        return ""
    success, buf = cv2.imencode(".png", img_bgr)
    if not success:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")


def detect_faces(gray):
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
    )
    return faces


def largest_face(gray, frame_bgr):
    faces = detect_faces(gray)
    if len(faces) == 0:
        return None, None
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces[0]
    pad = int(0.15 * w)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(frame_bgr.shape[1], x + w + pad), min(frame_bgr.shape[0], y + h + pad)
    face_crop = frame_bgr[y0:y1, x0:x1]
    return face_crop, (x0, y0, x1, y1)


# ----------------------------------------------------------------------
# Calibrated Continuous Forensic Feature Extraction
# ----------------------------------------------------------------------

def frequency_domain_score(gray_face):
    """Continuous frequency-domain spectral analysis via 2D FFT.
    Measures high-frequency power distribution and spectral Peak-to-Average
    Power Ratio (PAPR) to detect periodic grid artifacts from generative synthesis.
    """
    h, w = gray_face.shape
    if h < 16 or w < 16:
        return 0.0, {"high_energy_ratio": 0.0, "spectral_papr": 0.0}

    f = np.fft.fft2(gray_face)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)

    cy, cx = h // 2, w // 2
    radius = min(h, w) // 6

    y, x = np.ogrid[:h, :w]
    mask_low = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2
    mask_high = ~mask_low

    low_energy = float(magnitude[mask_low].sum())
    high_energy = float(magnitude[mask_high].sum())
    total_energy = low_energy + high_energy + 1e-8
    high_energy_ratio = high_energy / total_energy

    high_mag = magnitude[mask_high]
    if len(high_mag) > 0 and high_mag.mean() > 1e-6:
        papr = float(high_mag.max() / (high_mag.mean() + 1e-6))
    else:
        papr = 1.0

    # Calibrated continuous score:
    # Camera capture exhibits smooth spectral decay; generative synthesis exhibits
    # high-energy spikes or abnormal high-frequency retention.
    ratio_score = np.clip((high_energy_ratio - 0.46) / 0.32, 0.0, 1.0) * 60.0
    papr_score = np.clip((papr - 12.0) / 24.0, 0.0, 1.0) * 40.0
    freq_score = float(np.clip(ratio_score + papr_score, 0.0, 100.0))

    return freq_score, {
        "frequency_high_energy_ratio": round(high_energy_ratio, 4),
        "spectral_papr": round(papr, 2),
    }


def texture_noise_score(gray_face):
    """High-pass noise residual analysis.
    Real camera sensors contain physical PRNU noise; generative synthesis produces
    either over-smoothed skin or high-frequency checkerboard / patchwork noise.
    """
    h, w = gray_face.shape
    if h < 16 or w < 16:
        return 0.0, {"noise_residual_variance": 0.0, "laplacian_variance": 0.0}

    # Noise residual via median high-pass filtering
    med = cv2.medianBlur(gray_face, 3)
    residual = cv2.absdiff(gray_face, med).astype(np.float32)
    res_var = float(residual.var())

    lap = cv2.Laplacian(gray_face, cv2.CV_64F)
    lap_var = float(lap.var())

    # Continuous scaling without dead-zones:
    if res_var < 2.0:
        # Over-smoothed synthetic skin
        score = np.clip((2.0 - res_var) / 2.0, 0.0, 1.0) * 65.0
    elif res_var > 45.0:
        # Patchwork high-noise blending or sharp synthesis seams
        score = np.clip((res_var - 45.0) / 80.0, 0.0, 1.0) * 100.0
    else:
        # Mild transition band
        score = np.clip((res_var - 12.0) / 33.0, 0.0, 1.0) * 30.0

    return float(np.clip(score, 0.0, 100.0)), {
        "noise_residual_variance": round(res_var, 2),
        "texture_laplacian_variance": round(lap_var, 2),
    }


def symmetry_score(gray_face):
    """Calibrated bilateral facial symmetry deviation.
    Real faces exhibit natural anatomical asymmetry (mean diff ~12-28).
    Unnatural bilateral symmetry (< 6) or severe structural distortion (> 32)
    indicates generative or face-swap tampering.
    """
    h, w = gray_face.shape
    if w < 16 or h < 16:
        return 0.0, 0.0

    left = gray_face[:, : w // 2]
    right = cv2.flip(gray_face[:, w - w // 2:], 1)
    min_w = min(left.shape[1], right.shape[1])
    diff = cv2.absdiff(left[:, :min_w], right[:, :min_w]).astype(np.float32)
    asym = float(diff.mean())

    if asym > 32.0:
        # High structural distortion / warping
        score = np.clip((asym - 32.0) / 38.0, 0.0, 1.0) * 100.0
    elif asym < 6.0:
        # Uncanny artificial symmetry
        score = np.clip((6.0 - asym) / 6.0, 0.0, 1.0) * 60.0
    else:
        score = np.clip((asym - 20.0) / 12.0, 0.0, 1.0) * 20.0

    return float(np.clip(score, 0.0, 100.0)), round(asym, 2)


def edge_boundary_score(target_bgr, face_detected):
    """Detects blending boundary seams around face crop margins or image seams."""
    gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    h, w = edges.shape
    if h < 16 or w < 16:
        return 0.0, 0.0

    b_thick = max(2, min(h, w) // 25)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b_thick, :] = True
    border_mask[-b_thick:, :] = True
    border_mask[:, :b_thick] = True
    border_mask[:, -b_thick:] = True

    border_edges = edges[border_mask]
    inner_edges = edges[~border_mask]

    border_density = float((border_edges > 0).mean()) if len(border_edges) > 0 else 0.0
    inner_density = float((inner_edges > 0).mean()) if len(inner_edges) > 0 else 0.0

    if face_detected:
        ratio = border_density / (inner_density + 0.01)
        score = np.clip((ratio - 1.2) / 2.0, 0.0, 1.0) * 100.0
    else:
        score = np.clip((border_density - 0.08) / 0.20, 0.0, 1.0) * 100.0

    return float(np.clip(score, 0.0, 100.0)), round(border_density, 4)


def temporal_consistency_score(frame_grays):
    """Inter-frame consistency for video deepfake detection."""
    if len(frame_grays) < 2:
        return 0.0, 0.0
    diffs = []
    for i in range(1, len(frame_grays)):
        a = cv2.resize(frame_grays[i - 1], (128, 128))
        b = cv2.resize(frame_grays[i], (128, 128))
        d = cv2.absdiff(a, b).astype(np.float32).mean()
        diffs.append(d)
    diffs = np.array(diffs)
    jitter = float(diffs.std())
    score = np.clip((jitter - 5.5) / 14.5, 0.0, 1.0) * 100.0
    return float(score), round(jitter, 3)


def build_heatmap(face_bgr):
    """Explainable AI anomaly heatmap highlighting localized high-frequency
    and texture discrepancies with Grad-CAM-inspired Jet colormap.
    """
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    med = cv2.medianBlur(gray, 5)
    res = np.abs(cv2.absdiff(gray, med).astype(np.float32))

    anomaly_map = cv2.addWeighted(lap, 0.6, res * 4.0, 0.4, 0)
    anomaly_map = cv2.GaussianBlur(anomaly_map, (17, 17), 0)
    norm = cv2.normalize(anomaly_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(face_bgr, 0.55, heat, 0.45, 0)
    return overlay


# ----------------------------------------------------------------------
# Multimodal Fusion & Classification Logic
# ----------------------------------------------------------------------

WEIGHTS_IMAGE = {
    "deep_learning": 0.35,
    "frequency": 0.20,
    "texture": 0.15,
    "symmetry": 0.15,
    "boundary": 0.15,
}

WEIGHTS_VIDEO = {
    "deep_learning": 0.30,
    "frequency": 0.16,
    "texture": 0.14,
    "symmetry": 0.12,
    "boundary": 0.12,
    "temporal": 0.16,
}


def multimodal_classify(scores, weights):
    """Anomaly-Aware Multimodal Fusion:
    Calculates weighted base score, then applies non-linear envelope if any
    orthogonal tampering signal exhibits a strong anomaly (> 55.0).
    Ensures single strong indicators (like severe facial asymmetry or clear
    synthetic artifacts) are never diluted into 'REAL' by zero-valued heuristics.
    """
    base_score = sum(scores[k] * weights[k] for k in weights)
    max_anomaly = max(scores.values())

    if max_anomaly > 55.0:
        manipulation_score = max(base_score, 0.65 * max_anomaly + 0.35 * base_score)
    else:
        manipulation_score = base_score

    manipulation_score = float(np.clip(manipulation_score, 0.0, 100.0))
    label = "DEEPFAKE" if manipulation_score >= 50.0 else "REAL"
    confidence = manipulation_score if label == "DEEPFAKE" else (100.0 - manipulation_score)

    return label, round(confidence, 2), round(manipulation_score, 2)


# ----------------------------------------------------------------------
# Pipeline Core
# ----------------------------------------------------------------------

def analyse_target(target_bgr, face_detected, full_frame=None):
    gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    # ViT detector expects full-frame context (trained on whole scenes / camera frames)
    # whereas biometric and texture signals are analyzed directly on the face region
    dl_input = full_frame if full_frame is not None else target_bgr
    dl_s, p_fake = deep_learning_score(dl_input)

    freq_s, freq_raw = frequency_domain_score(gray_eq)
    tex_s, tex_raw = texture_noise_score(gray)
    sym_s, sym_raw = symmetry_score(gray)
    edge_s, edge_raw = edge_boundary_score(target_bgr, face_detected)

    raw_metrics = {
        "deep_learning_synthetic_probability": p_fake,
        "symmetry_mean_diff": sym_raw,
        "boundary_edge_density": edge_raw,
    }
    raw_metrics.update(freq_raw)
    raw_metrics.update(tex_raw)

    return {
        "deep_learning": dl_s,
        "frequency": freq_s,
        "texture": tex_s,
        "symmetry": sym_s,
        "boundary": edge_s,
        "raw": raw_metrics,
    }


def analyze_image(path):
    frame = cv2.imread(path)
    if frame is None or frame.size == 0:
        raise ValueError("Could not decode image file.")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_crop, box = largest_face(gray, frame)
    face_detected = face_crop is not None and face_crop.size > 0
    analysis_target = face_crop if face_detected else frame

    scores = analyse_target(analysis_target, face_detected, full_frame=frame)
    label, confidence, fake_score = multimodal_classify(
        {
            "deep_learning": scores["deep_learning"],
            "frequency": scores["frequency"],
            "texture": scores["texture"],
            "symmetry": scores["symmetry"],
            "boundary": scores["boundary"],
        },
        WEIGHTS_IMAGE,
    )

    heatmap = build_heatmap(analysis_target)

    return {
        "media_type": "image",
        "face_detected": bool(face_detected),
        "label": label,
        "confidence": confidence,
        "manipulation_score": fake_score,
        "feature_scores": {
            "Deep Learning AI Synthesis": round(scores["deep_learning"], 1),
            "Frequency-Domain Artifacts": round(scores["frequency"], 1),
            "Texture Irregularity": round(scores["texture"], 1),
            "Facial Symmetry Deviation": round(scores["symmetry"], 1),
            "Blend Boundary Artifacts": round(scores["boundary"], 1),
        },
        "raw_metrics": scores["raw"],
        "heatmap": encode_image_b64(heatmap),
        "annotated_original": encode_image_b64(analysis_target),
    }


def analyze_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = max(total_frames, 1)
    sample_count = min(MAX_VIDEO_FRAMES, total_frames)
    indices = np.linspace(0, total_frames - 1, sample_count).astype(int)

    per_frame_scores = []
    frame_grays_for_temporal = []
    best_face_crop = None
    best_face_area = 0

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_crop, box = largest_face(gray, frame)
        target = face_crop if face_crop is not None and face_crop.size > 0 else frame

        if face_crop is not None:
            area = face_crop.shape[0] * face_crop.shape[1]
            if area > best_face_area:
                best_face_area = area
                best_face_crop = face_crop

        frame_grays_for_temporal.append(cv2.resize(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), (128, 128)))
        per_frame_scores.append(analyse_target(target, face_crop is not None, full_frame=frame))

    cap.release()

    if not per_frame_scores:
        raise ValueError("No readable frames found in video.")

    avg_scores = {
        k: float(np.mean([s[k] for s in per_frame_scores]))
        for k in ["deep_learning", "frequency", "texture", "symmetry", "boundary"]
    }
    temporal_s, temporal_raw = temporal_consistency_score(frame_grays_for_temporal)
    avg_scores["temporal"] = temporal_s

    label, confidence, fake_score = multimodal_classify(avg_scores, WEIGHTS_VIDEO)

    heat_source = best_face_crop if best_face_crop is not None else frame
    heatmap = build_heatmap(heat_source)

    raw_combined = {
        "temporal_jitter": round(temporal_raw, 3),
        "mean_dl_synthesis_prob": round(avg_scores["deep_learning"], 2),
    }

    return {
        "media_type": "video",
        "frames_analyzed": len(per_frame_scores),
        "face_detected": best_face_crop is not None,
        "label": label,
        "confidence": confidence,
        "manipulation_score": fake_score,
        "feature_scores": {
            "Deep Learning AI Synthesis": round(avg_scores["deep_learning"], 1),
            "Frequency-Domain Artifacts": round(avg_scores["frequency"], 1),
            "Texture Irregularity": round(avg_scores["texture"], 1),
            "Facial Symmetry Deviation": round(avg_scores["symmetry"], 1),
            "Blend Boundary Artifacts": round(avg_scores["boundary"], 1),
            "Temporal Inconsistency": round(avg_scores["temporal"], 1),
        },
        "raw_metrics": raw_combined,
        "heatmap": encode_image_b64(heatmap),
        "annotated_original": encode_image_b64(heat_source),
    }


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "media" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["media"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    filename = secure_filename(file.filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    start = time.time()
    try:
        if ext in ALLOWED_IMAGE_EXT:
            result = analyze_image(save_path)
        elif ext in ALLOWED_VIDEO_EXT:
            result = analyze_video(save_path)
        else:
            return jsonify({"error": f"Unsupported file type '.{ext}'."}), 400
    except Exception as exc:
        logger.exception("Analysis pipeline exception for file %s", filename)
        return jsonify({"error": f"Analysis failed: {str(exc)}"}), 500
    finally:
        try:
            if os.path.exists(save_path):
                os.remove(save_path)
        except OSError:
            pass

    result["processing_time_ms"] = round((time.time() - start) * 1000, 1)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

