import cv2
import mediapipe as mp
import numpy as np
import torch
import csv
import os
import sys
from datetime import datetime
from ultralytics import YOLO

from AI_Class.core.head_pose import estimate_head_pose
from AI_Class.core.feature_builder import compute_movement, compute_mouth_activity
from AI_Class.core.temporal_features import TemporalFeatureEngine


# ===========================
# CONFIG
# ===========================

# Usage: python -m AI_Class.data_collection.extract_features VIDEO LABEL
# LABEL: 0=Normal, 1=Suspicious, 2=Cheating
if len(sys.argv) != 3:
    sys.exit("Usage: python -m AI_Class.data_collection.extract_features VIDEO LABEL")
VIDEO_PATH = sys.argv[1]
LABEL = int(sys.argv[2])
SAMPLE_RATE = 5


# ===========================
# DATASET FILE
# ===========================

os.makedirs("AI_Class/ml/dataset", exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
DATASET_PATH = f"AI_Class/ml/dataset/temporal_dataset_{timestamp}.csv"

print("Saving dataset to:", os.path.abspath(DATASET_PATH))

with open(DATASET_PATH, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "pitch_dev",
        "yaw_dev",
        "roll_dev",
        "movement",
        "mouth_activity",
        "down_duration",
        "side_duration",
        "movement_duration",
        "speaking_duration",
        "movement_volatility",
        "label"
    ])


# ===========================
# LOAD MODELS
# ===========================

yolo = YOLO("yolov8n.pt")
yolo.to("cuda" if torch.cuda.is_available() else "cpu")

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(VIDEO_PATH)
print("Video opened:", cap.isOpened())

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()


# ===========================
# MEMORY
# ===========================

face_memory = {}
temporal_engines = {}
frame_count = 0
total_rows = 0

baseline_pitch = None


# ===========================
# SAVE FUNCTION
# ===========================

def save_row(row):
    global total_rows
    with open(DATASET_PATH, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(row)
        total_rows += 1


# ===========================
# MAIN LOOP
# ===========================

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % SAMPLE_RATE != 0:
        continue

    results = yolo(frame, verbose=False)[0]

    person_boxes = []
    for box in results.boxes:
        cls = int(box.cls[0])
        label_name = yolo.names[cls]
        if label_name == "person":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_boxes.append((x1, y1, x2, y2))

    for pid, (x1, y1, x2, y2) in enumerate(person_boxes):

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_resized = cv2.resize(crop, None, fx=1.5, fy=1.5)
        rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

        results_face = face_mesh.process(rgb)
        if not results_face.multi_face_landmarks:
            continue

        for face in results_face.multi_face_landmarks:

            h, w, _ = crop_resized.shape
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in face.landmark]

            pitch, yaw, roll = estimate_head_pose(pts, crop_resized.shape)

            if baseline_pitch is None:
                baseline_pitch = pitch

            pitch_dev = abs(pitch - baseline_pitch)
            yaw_dev = abs(yaw)
            roll_dev = abs(roll)

            x_coords = [p[0] for p in pts]
            y_coords = [p[1] for p in pts]
            cx = int(np.mean(x_coords))
            cy = int(np.mean(y_coords))

            prev_center = face_memory.get(pid)
            movement = compute_movement(prev_center, (cx, cy))
            face_memory[pid] = (cx, cy)

            mouth_activity = compute_mouth_activity(pts)

            if pid not in temporal_engines:
                temporal_engines[pid] = TemporalFeatureEngine()

            temporal_features = temporal_engines[pid].update(
                pitch_dev,
                yaw_dev,
                movement,
                mouth_activity
            )

            row = [
                pitch_dev,
                yaw_dev,
                roll_dev,
                movement,
                mouth_activity,
                temporal_features["down_duration"],
                temporal_features["side_duration"],
                temporal_features["movement_duration"],
                temporal_features["speaking_duration"],
                temporal_features["movement_volatility"],
                LABEL
            ]

            save_row(row)

print("\nExtraction complete.")
print("Total rows written:", total_rows)
print("Dataset saved at:", DATASET_PATH)

cap.release()
