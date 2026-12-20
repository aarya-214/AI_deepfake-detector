"""
Independent Evaluation Script for VERITAS Deepfake Detector
===========================================================
Evaluates the end-to-end `analyze_image` pipeline on separate, held-out
REAL and AI-GENERATED images.
Reports:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
"""

import os
import sys
import glob
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app import analyze_image


def run_evaluation():
    real_files = glob.glob(os.path.join("tests", "dataset", "real", "*"))
    ai_files = glob.glob(os.path.join("tests", "dataset", "ai_generated", "*"))

    print("=" * 65)
    print("VERITAS DEEPFAKE DETECTOR — INDEPENDENT DATASET EVALUATION")
    print("=" * 65)
    print(f"Dataset Size: {len(real_files)} Real images, {len(ai_files)} AI-Generated images")
    print("-" * 65)

    y_true = []
    y_pred = []
    latencies = []
    scores_real = []
    scores_fake = []

    # 1. Evaluate REAL images
    print("Evaluating REAL images...")
    for idx, path in enumerate(real_files, 1):
        try:
            t0 = time.time()
            res = analyze_image(path)
            lat = (time.time() - t0) * 1000
            latencies.append(lat)
            pred_label = res["label"]  # 'REAL' or 'DEEPFAKE'
            y_true.append("REAL")
            y_pred.append(pred_label)
            scores_real.append(res["manipulation_score"])
            print(f"  [{idx:02d}/{len(real_files):02d}] {os.path.basename(path)[:28]:<28} -> {pred_label:<8} (score={res['manipulation_score']:<5.1f}, conf={res['confidence']:.1f}%)")
        except Exception as e:
            print(f"  Error on {path}: {e}")

    # 2. Evaluate AI-GENERATED images
    print("\nEvaluating AI-GENERATED images...")
    for idx, path in enumerate(ai_files, 1):
        try:
            t0 = time.time()
            res = analyze_image(path)
            lat = (time.time() - t0) * 1000
            latencies.append(lat)
            pred_label = res["label"]
            y_true.append("DEEPFAKE")
            y_pred.append(pred_label)
            scores_fake.append(res["manipulation_score"])
            print(f"  [{idx:02d}/{len(ai_files):02d}] {os.path.basename(path)[:28]:<28} -> {pred_label:<8} (score={res['manipulation_score']:<5.1f}, conf={res['confidence']:.1f}%)")
        except Exception as e:
            print(f"  Error on {path}: {e}")

    # 3. Compute Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label="DEEPFAKE", zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label="DEEPFAKE", zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label="DEEPFAKE", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=["REAL", "DEEPFAKE"])
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    print("\n" + "=" * 65)
    print("FINAL EVALUATION METRICS REPORT")
    print("=" * 65)
    print(f"Total Test Samples   : {len(y_true)}")
    print(f"Accuracy             : {acc * 100:.2f}%")
    print(f"Precision (Deepfake) : {prec * 100:.2f}%")
    print(f"Recall (Deepfake)    : {rec * 100:.2f}%")
    print(f"F1-Score             : {f1 * 100:.2f}%")
    print(f"Average Inference    : {avg_latency:.1f} ms / image")
    print(f"Mean Score (Real)    : {np.mean(scores_real):.2f}/100")
    print(f"Mean Score (Fake)    : {np.mean(scores_fake):.2f}/100")
    print("-" * 65)
    print("Confusion Matrix:")
    print("                 Pred REAL    Pred DEEPFAKE")
    print(f"  True REAL     :   {cm[0, 0]:<12} {cm[0, 1]}")
    print(f"  True DEEPFAKE :   {cm[1, 0]:<12} {cm[1, 1]}")
    print("=" * 65)

    # 4. Local Test Verification
    print("\nTesting local reference photos...")
    for label, ref_path in [
        ("Genuine Camera Photo", r"C:\Users\Aarya\OneDrive\Desktop\real.PNG"),
        ("Genuine Portrait", r"C:\Users\Aarya\OneDrive\Desktop\aarush.jpeg"),
        ("Deepfake FaceSwap", r"C:\Users\Aarya\OneDrive\Desktop\fake.jpeg"),
    ]:
        if os.path.exists(ref_path):
            r = analyze_image(ref_path)
            print(f"  {label} ({os.path.basename(ref_path)}): {r['label']} (Conf={r['confidence']}%, Manip={r['manipulation_score']}/100)")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "avg_latency_ms": avg_latency,
    }


if __name__ == "__main__":
    run_evaluation()
