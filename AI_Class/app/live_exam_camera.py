import cv2
import numpy as np
import os
import joblib
import time
from datetime import datetime
import pandas as pd  # 🔥 ADDED

from ultralytics import YOLO
import mediapipe as mp
import sys
import os

# ✅ FIX: Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.head_pose import estimate_head_pose
from core.feature_builder import compute_movement, compute_mouth_activity
from core.temporal_features import TemporalFeatureEngine


# =========================================
# SETTINGS
# =========================================

import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "ml", "models", "temporal_cheating_model.pkl")
ALERT_THRESHOLD = 40
SNAPSHOT_FOLDER = "alerts/snapshots"

os.makedirs("alerts", exist_ok=True)
os.makedirs(SNAPSHOT_FOLDER, exist_ok=True)


# =========================================
# LOAD MODELS
# =========================================

model = joblib.load(MODEL_PATH)
yolo_model = YOLO("yolov8n.pt")
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=20,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# =========================================
# HELPERS
# =========================================

def calculate_ml_risk(probabilities):
    return float(probabilities[2] * 100)


def save_snapshot(face_crop, student_id, risk):
    if face_crop is None or face_crop.size == 0:
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{SNAPSHOT_FOLDER}/student_{student_id}_{int(risk)}_{timestamp}.jpg"
    cv2.imwrite(filename, face_crop)


# 🔥 UPDATED → Excel logging instead of txt
def write_live_alert(student_id, seat_position, risk, phone_detected):
    file_path = "alerts/logs.csv"

    data = {
        "Time": [datetime.now()],
        "Student ID": [student_id],
        "Seat": [seat_position],
        "Risk %": [int(risk)],
        "Phone": ["YES" if phone_detected else "NO"]
    }

    df = pd.DataFrame(data)

    if os.path.exists(file_path):
        df.to_csv(file_path, mode='a', header=False, index=False)
    else:
        df.to_csv(file_path, index=False)


def map_seat_position(face_center, frame_width, frame_height):

    rows = 4
    cols = 6

    row_height = frame_height / rows
    col_width = frame_width / cols

    row = int(face_center[1] / row_height) + 1
    col = int(face_center[0] / col_width) + 1

    return f"Row {row}, Bench {col}"


# =========================================
# LIVE CAMERA START
# =========================================

cap = cv2.VideoCapture(0)
print("Press Q to exit.")

face_memory = {}
temporal_engines = {}
head_down_time = {}
side_time = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_height, frame_width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -----------------------------
    # YOLO PHONE DETECTION
    # -----------------------------
    results = yolo_model(frame, verbose=False)
    phone_detected_global = False

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            conf = float(box.conf[0])

            if label == "cell phone" and conf > 0.25:
                phone_detected_global = True

    # -----------------------------
    # FACE DETECTION
    # -----------------------------
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for idx, face in enumerate(results.multi_face_landmarks):

            if idx not in temporal_engines:
                temporal_engines[idx] = TemporalFeatureEngine()

            h, w, _ = frame.shape
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in face.landmark]

            pitch, yaw, roll = estimate_head_pose(pts, frame.shape)

            x_coords = [p[0] for p in pts]
            y_coords = [p[1] for p in pts]
            cx = int(np.mean(x_coords))
            cy = int(np.mean(y_coords))

            prev_center = face_memory.get(idx)
            movement = compute_movement(prev_center, (cx, cy))
            face_memory[idx] = (cx, cy)

            mouth_activity = compute_mouth_activity(pts)

            pitch_dev = abs(pitch)
            yaw_dev = abs(yaw)
            roll_dev = abs(roll)

            temporal_features = temporal_engines[idx].update(
                pitch_dev, yaw_dev, movement, mouth_activity
            )

            # --------------------------------
            # DURATION TRACKING
            # --------------------------------
            if pitch_dev > 25:
                head_down_time[idx] = head_down_time.get(idx, 0) + 1
            else:
                head_down_time[idx] = 0

            if yaw_dev > 20:
                side_time[idx] = side_time.get(idx, 0) + 1
            else:
                side_time[idx] = 0

            # --------------------------------
            # FEATURE VECTOR
            # --------------------------------
            feature_vector = [
                pitch_dev,
                yaw_dev,
                roll_dev,
                movement,
                mouth_activity,
                temporal_features["down_duration"],
                temporal_features["side_duration"],
                temporal_features["movement_duration"],
                temporal_features["speaking_duration"],
                temporal_features["movement_volatility"]
            ]

            probabilities = model.predict_proba([feature_vector])[0]

            ml_risk = calculate_ml_risk(probabilities)

            # 🔥 REDUCE SENSITIVITY
            if ml_risk < 30:
                ml_risk = 0

            # --------------------------------
            # RULE-BASED RISK
            # --------------------------------
            rule_risk = 0

            if head_down_time[idx] > 300:
                rule_risk += 30

            if side_time[idx] > 300:
                rule_risk += 25

            # 🔥 BODY MOVEMENT ADDED
            if movement > 20:
                rule_risk += 10

            if phone_detected_global:
                rule_risk += 50

            risk = min(100, ml_risk + rule_risk)

            # --------------------------------
            # SEAT POSITION
            # --------------------------------
            seat_position = map_seat_position(
                (cx, cy), frame_width, frame_height
            )

            x1 = min(x_coords)
            y1 = min(y_coords)
            x2 = max(x_coords)
            y2 = max(y_coords)

            # --------------------------------
            # DRAW & ALERT
            # --------------------------------
            if risk >= ALERT_THRESHOLD:
                color = (0, 0, 255)

                write_live_alert(
                    idx, seat_position, risk, phone_detected_global
                )

                save_snapshot(frame[y1:y2, x1:x2], idx, risk)

            else:
                color = (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                frame,
                f"Student {idx} | {int(risk)}%",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            cv2.putText(
                frame,
                seat_position,
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            if phone_detected_global:
                cv2.putText(
                    frame,
                    "PHONE DETECTED",
                    (x1, y2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )

    cv2.imshow("Live Exam Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
