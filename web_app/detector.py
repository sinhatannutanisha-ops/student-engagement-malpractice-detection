"""Exam behaviour analysis for uploaded videos and photos.

The steps match AI_Class/data_collection/extract_features.py, so the model receives
the same kind of numbers that it was trained on:
  1. use every 5th frame,
  2. find people with YOLOv8 and crop them,
  3. find the face with MediaPipe and measure head angles, movement and mouth opening,
  4. track how long each behaviour lasts,
  5. let the XGBoost model score the result.
An alert needs a steady risk for about 2 seconds, which removes one-frame false alarms.
"""
import sys
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from AI_Class.core.feature_builder import compute_mouth_activity, compute_movement  # noqa: E402
from AI_Class.core.head_pose import estimate_head_pose  # noqa: E402
from AI_Class.core.temporal_features import TemporalFeatureEngine  # noqa: E402

MODELS = Path(__file__).resolve().parent / "models"
FEATURES = [
    "pitch_dev", "yaw_dev", "roll_dev", "movement", "mouth_activity", "down_duration",
    "side_duration", "movement_duration", "speaking_duration", "movement_volatility",
]
CLASSES = ["Normal", "Suspicious", "Cheating"]
FRAME_STEP = 5
MAX_WIDTH = 1280
LOOK_AWAY_SECONDS = 10
STEADY_SECONDS = 2
ALERT_RISK = 40
PERSON, PHONE = 0, 67  # class numbers in the COCO dataset


def load_model() -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(str(MODELS / "temporal_cheating_model.json"))
    return booster


def predict(booster: xgb.Booster, rows) -> np.ndarray:
    """Return the probability of Normal, Suspicious and Cheating for each row."""
    table = pd.DataFrame(rows, columns=FEATURES).astype(float)
    names = booster.feature_names
    return booster.predict(xgb.DMatrix(table.to_numpy(), feature_names=names))


class ObjectDetector:
    """YOLOv8 run through OpenCV, which needs far less memory than PyTorch."""

    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(str(MODELS.parent / "live" / "lib" / "yolov8n.onnx"))

    def find(self, image, person_conf=0.25, phone_conf=0.25):
        height, width = image.shape[:2]
        side = max(height, width)
        square = np.full((side, side, 3), 114, np.uint8)
        square[:height, :width] = image
        self.net.setInput(cv2.dnn.blobFromImage(square, 1 / 255, (640, 640), swapRB=True))
        output = self.net.forward()[0].T
        people = self._boxes(output, PERSON, person_conf, side / 640, width, height)
        phones = self._boxes(output, PHONE, phone_conf, side / 640, width, height)
        return people, phones

    @staticmethod
    def _boxes(output, class_id, minimum, scale, width, height):
        scores = output[:, 4 + class_id]
        keep = scores >= minimum
        if not keep.any():
            return []
        cx, cy, w, h = (output[keep, :4] * scale).T
        boxes = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
        chosen = cv2.dnn.NMSBoxes(boxes.tolist(), scores[keep].tolist(), minimum, 0.6)
        result = []
        for i in np.array(chosen).flatten():
            x, y, w, h = boxes[i]
            result.append((max(0, int(x)), max(0, int(y)),
                           min(width, int(x + w)), min(height, int(y + h))))
        return result


class FaceReader:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5)

    def read(self, image, box):
        """Measure one person's face, or return None when no face is visible."""
        x1, y1, x2, y2 = box
        crop = image[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 20:
            return None
        crop = cv2.resize(crop, None, fx=1.5, fy=1.5)
        found = self.mesh.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).multi_face_landmarks
        if not found:
            return None
        h, w = crop.shape[:2]
        points = [(int(p.x * w), int(p.y * h)) for p in found[0].landmark]
        pitch, yaw, roll = estimate_head_pose(points, crop.shape)
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return {
            "pitch": pitch, "yaw": yaw, "roll": roll,
            "mouth": compute_mouth_activity(points),
            "center": (int(np.mean(xs)), int(np.mean(ys))),
            "face": tuple(int(v / 1.5) + o for v, o in
                          zip((min(xs), min(ys), max(xs), max(ys)), (x1, y1, x1, y1))),
        }

    def close(self):
        self.mesh.close()


class Student:
    """Remembers one person's behaviour between frames."""

    def __init__(self, number):
        self.number = number
        self.engine = TemporalFeatureEngine()
        self.baseline_pitch = None
        self.center = None
        self.position = None
        self.last_seen = 0
        self.recent = None

    def features(self, face):
        if self.baseline_pitch is None:
            self.baseline_pitch = face["pitch"]
        pitch = abs(face["pitch"] - self.baseline_pitch)
        pitch = min(pitch, 360 - pitch)  # angles wrap around at 180 degrees
        yaw = abs(face["yaw"])
        movement = compute_movement(self.center, face["center"])
        self.center = face["center"]
        t = self.engine.update(pitch, yaw, movement, face["mouth"])
        return [pitch, yaw, abs(face["roll"]), movement, face["mouth"], t["down_duration"],
                t["side_duration"], t["movement_duration"], t["speaking_duration"],
                t["movement_volatility"]]


def same_face(a, b):
    """True when two boxes show one face. YOLO sometimes boxes the same person twice."""
    distance = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return distance < 0.5 * max(a[2] - a[0], b[2] - b[0])


def match_student(students, face_box, sample, taken):
    """Reuse the closest recent person, so each student keeps the same number."""
    x1, y1, x2, y2 = face_box
    middle = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    best, best_distance = None, 1.0 * (x2 - x1)
    for student in students:
        if student.number in taken or sample - student.last_seen > 12:
            continue
        distance = float(np.linalg.norm(middle - student.position))
        if distance < best_distance:
            best, best_distance = student, distance
    if best is None:
        best = Student(len(students) + 1)
        students.append(best)
    best.position, best.last_seen = middle, sample
    taken.add(best.number)
    return best


def risk_score(cheating_probability, features, phone, samples_per_second):
    """The same scoring rules as the live exam monitor, with time limits in seconds. Returns the score and its reasons."""
    risk, reasons = 0.0, []
    if cheating_probability >= 0.30:
        risk += cheating_probability * 100
        reasons.append("Model pattern")
    limit = LOOK_AWAY_SECONDS * samples_per_second
    if features[5] > limit:
        risk += 30
        reasons.append("Looking down for long")
    if features[6] > limit:
        risk += 25
        reasons.append("Looking sideways for long")
    if features[3] > 20:
        risk += 10
        reasons.append("Sudden movement")
    if phone:
        risk += 50
        reasons.append("Phone visible")
    return min(100.0, risk), reasons


def shrink(image):
    scale = MAX_WIDTH / image.shape[1]
    return cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image


def analyse_video(path, booster, max_seconds=20, progress=None):
    """Return one row per student per analysed frame, plus the highest-risk frames."""
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 <= fps <= 120 else 30
    if not video.isOpened():
        raise ValueError("This video could not be opened. Try an MP4 file.")
    per_second = fps / FRAME_STEP
    last_frame = int(max_seconds * fps)
    steady = max(3, round(STEADY_SECONDS * per_second))
    detector, reader = ObjectDetector(), FaceReader()
    students, rows, shots, number = [], [], {}, 0
    try:
        while number < last_frame:
            ok, frame = video.read()
            if not ok:
                break
            number += 1
            if number % FRAME_STEP:
                continue
            frame = shrink(frame)
            sample = number // FRAME_STEP
            people, phones = detector.find(frame)
            taken, seen = set(), []
            for box in people:
                face = reader.read(frame, box)
                if face is None or any(same_face(face["face"], other) for other in seen):
                    continue
                seen.append(face["face"])
                student = match_student(students, face["face"], sample, taken)
                if student.recent is None:
                    student.recent = deque(maxlen=steady)
                features = student.features(face)
                chance = predict(booster, [features])[0]
                risk, reasons = risk_score(float(chance[2]), features, bool(phones), per_second)
                rows.append({"time": number / fps, "student": f"Student {student.number}",
                             "behaviour": CLASSES[int(chance.argmax())], "risk": risk,
                             "reasons": ", ".join(reasons) or "None",
                             **dict(zip(FEATURES, features))})
                # Use the middle value of the last 2 seconds, so one odd frame cannot raise an alert.
                student.recent.append(risk)
                risk = float(np.median(student.recent)) if len(student.recent) >= steady else 0.0
                rows[-1]["risk"] = risk
                if risk >= ALERT_RISK and risk > shots.get(student.number, (0,))[0]:
                    shots[student.number] = (risk, number / fps, draw(frame, face["face"], risk, student.number))
            if progress:
                progress(min(1.0, number / last_frame))
    finally:
        video.release()
        reader.close()
    return pd.DataFrame(rows), shots


def analyse_photo(image):
    """Measure head direction and look for phones. One photo cannot show behaviour over time."""
    image = shrink(image)
    detector, reader = ObjectDetector(), FaceReader()
    try:
        people, phones = detector.find(image)
        faces = []
        for box in people:
            face = reader.read(image, box)
            if face and not any(same_face(face["face"], other["face"]) for other in faces):
                faces.append(face)
    finally:
        reader.close()
    for index, face in enumerate(faces, 1):
        x1, y1, x2, y2 = face["face"]
        cv2.rectangle(image, (x1, y1), (x2, y2), (224, 125, 37), 2)
        cv2.putText(image, f"Student {index}", (x1, max(15, y1 - 8)), 0, 0.6, (224, 125, 37), 2)
    for x1, y1, x2, y2 in phones:
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(image, "Phone", (x1, max(15, y1 - 8)), 0, 0.6, (0, 0, 255), 2)
    return image, faces, phones


def draw(frame, face, risk, number):
    picture = frame.copy()
    x1, y1, x2, y2 = face
    cv2.rectangle(picture, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(picture, f"Student {number}: {risk:.0f}%", (x1, max(15, y1 - 8)), 0, 0.6, (0, 0, 255), 2)
    return picture
