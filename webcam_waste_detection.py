"""
Webcam Waste Material Detection
--------------------------------
Captures frames from your webcam, sends each frame to the Roboflow
"Waste Material Detection" workflow for inference, and draws the
detected objects (plastic, etc.) live on screen.

Setup:
    pip install opencv-python requests

    Get your API key from https://app.roboflow.com/settings/api
    Then set it as an environment variable (never hardcode it):

        macOS/Linux:  export ROBOFLOW_API_KEY="your_key_here"
        Windows:      set ROBOFLOW_API_KEY=your_key_here

Run:
    python webcam_waste_detection.py

Press 'q' to quit.

Note on real-time performance: this sends one HTTP request per frame,
so throughput depends on your network + the serverless endpoint's
latency (typically a few hundred ms). For a truly low-latency, local
pipeline, Roboflow's `inference` package can run this model on-device
with GPU/CPU acceleration and stream frames over WebRTC instead of
per-frame HTTP calls -- ask if you want that version instead.
"""

import base64
import os
import sys
import time

import cv2
import requests

# ---- Config -----------------------------------------------------------
API_URL = "https://serverless.roboflow.com/nisha-d5dt4/workflows/waste-material-detection-vwaste-material-detection-dvjuq-1-rfdetr-small-t2-logic"
API_KEY = os.environ.get("ROBOFLOW_API_KEY")
REQUEST_TIMEOUT = 10  # seconds
MAX_RETRIES = 2
RETRY_BACKOFF = 1.5  # seconds, doubles each retry
CONFIDENCE_THRESHOLD = 0.4

if not API_KEY:
    sys.exit(
        "ERROR: ROBOFLOW_API_KEY environment variable not set.\n"
        "Set it in PowerShell with: $env:ROBOFLOW_API_KEY='your_key_here'\n"
        "Then rerun: python webcam_waste_detection.py"
    )


class WorkflowInferenceError(Exception):
    """Raised when the Roboflow workflow call fails after retries."""


def detect_objects(frame) -> list[dict]:
    """
    Send a single BGR frame (numpy array from OpenCV) to the Roboflow
    workflow and return a list of detection dicts:
    {x, y, width, height, class, confidence}
    """
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise WorkflowInferenceError("Failed to encode frame as JPEG")

    b64_image = base64.b64encode(buffer).decode("utf-8")
    payload = {
        "api_key": API_KEY,
        "inputs": {"image": {"type": "base64", "value": b64_image}},
    }

    last_error = None
    delay = RETRY_BACKOFF
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.post(API_URL, json=payload, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            # Response is a list (one entry per input image); each entry
            # is keyed by the workflow's own output names -- here just
            # "predictions".
            result = data[0]["predictions"]
            return result.get("predictions", [])
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            last_error = e
            if attempt < MAX_RETRIES:
                time.sleep(delay)
                delay *= 2
    raise WorkflowInferenceError(f"Inference failed after retries: {last_error}")


def draw_detections(frame, detections):
    for det in detections:
        if det.get("confidence", 0) < CONFIDENCE_THRESHOLD:
            continue
        cx, cy = det["x"], det["y"]
        w, h = det["width"], det["height"]
        x1, y1 = int(cx - w / 2), int(cy - h / 2)
        x2, y2 = int(cx + w / 2), int(cy + h / 2)
        label = f'{det["class"]} {det["confidence"]:.2f}'

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(
            frame, label, (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2,
        )
    return frame


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("ERROR: Could not open webcam (device 0).")

    print("Starting webcam waste detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: failed to read frame from webcam.")
            break

        try:
            detections = detect_objects(frame)
        except WorkflowInferenceError as e:
            print(f"Inference error: {e}")
            detections = []

        frame = draw_detections(frame, detections)
        cv2.imshow("Waste Material Detection (press 'q' to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
