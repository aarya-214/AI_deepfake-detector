import urllib.request
import json
import uuid
import os

def upload_image(filepath):
    boundary = "----WebKitFormBoundary" + uuid.uuid4().hex
    with open(filepath, "rb") as f:
        file_bytes = f.read()

    filename = os.path.basename(filepath)
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="media"; filename="{filename}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        "http://127.0.0.1:5000/api/analyze",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

for path in [r"C:\Users\Aarya\OneDrive\Desktop\aarush.jpeg", r"C:\Users\Aarya\OneDrive\Desktop\fake.jpeg"]:
    print(f"Uploading {os.path.basename(path)} to live /api/analyze...")
    res = upload_image(path)
    print(f"Result for {os.path.basename(path)}:")
    print("  Label             :", res.get("label"))
    print("  Confidence        :", res.get("confidence"), "%")
    print("  Manipulation Score:", res.get("manipulation_score"), "/100")
    print("  Feature Scores    :", res.get("feature_scores"))
    print("  Face Detected     :", res.get("face_detected"))
    print("  Processing Time   :", res.get("processing_time_ms"), "ms")
    print("  Heatmap Data-URI  :", res.get("heatmap")[:30] + "...")
    print("-" * 50)
