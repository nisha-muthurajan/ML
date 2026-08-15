"""
YOLO-World live webcam object detection — waste + person demo.

Setup:
    pip install ultralytics opencv-python

Run:
    python yolo_world_webcam.py

Controls (while the window is focused):
    q       - quit
    s       - save a snapshot of the current frame to disk
    +  / -  - increase / decrease confidence threshold on the fly
"""

import os
import cv2
import time
from ultralytics import YOLO


# ---------------------------------------------------------------------
# CONFIG — edit these for your demo
# ---------------------------------------------------------------------

LOCAL_MODEL_CANDIDATES = [
    "yolov8s-world.pt",
    "yolov8l-world.pt",
    "yolov8n-world.pt",
]
MODEL_NAME = next((name for name in LOCAL_MODEL_CANDIDATES if os.path.exists(name)), "yolov8s-world.pt")

CLASSES = [
    "person",
    "electronic circuit board",
    "old smartphone",
    "banana peel",
    "vegetable scraps",
    "aluminum soda can",
    "plastic water bottle",
    "plastic grocery bag",
    "glass bottle",
    "used syringe",
    "crumpled newspaper",
    "cardboard box",
    "candy wrapper",
    "styrofoam cup",
    "bottle cap",
    "cigarette butt",
    "tangled wire",
    "broken light bulb",
]

CONFIDENCE_THRESHOLD = 0.15
WEBCAM_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# ---------------------------------------------------------------------


def main():
    print(f"Loading YOLO-World model from: {MODEL_NAME}")
    model = YOLO(MODEL_NAME)
    model.set_classes(CLASSES)
    print(f"Model loaded. Detecting: {CLASSES}")

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"ERROR: Could not open webcam at index {WEBCAM_INDEX}.")
        print("Try changing WEBCAM_INDEX to 1 or 2 at the top of this script.")
        return

    conf = CONFIDENCE_THRESHOLD
    prev_time = time.time()
    snapshot_count = 0

    print("\nRunning. Press 'q' to quit, 's' to save a snapshot, '+'/'-' to adjust confidence.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            break

        results = model.predict(frame, conf=conf, verbose=False,imgsz=480)
        annotated_frame = results[0].plot()

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(
            annotated_frame, f"FPS: {fps:.1f}  Conf: {conf:.2f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        cv2.imshow("YOLO-World - Waste & Person Detection", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            snapshot_count += 1
            filename = f"snapshot_{snapshot_count}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"Saved {filename}")
        elif key == ord('+') or key == ord('='):
            conf = min(0.95, conf + 0.05)
        elif key == ord('-') or key == ord('_'):
            conf = max(0.05, conf - 0.05)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()