import cv2
import mediapipe as mp
import numpy as np
import threading
from ultralytics import YOLO

focus_history= []


# YOLO MODEL

yolo_model = YOLO("yolov8n.pt")

# ALERT SYSTEM
alerts_global = []
alerts_lock = threading.Lock()

def add_alert(msg):
    with alerts_lock:
        if msg not in alerts_global:
            alerts_global.append(msg)
        if len(alerts_global) > 20:
            alerts_global.pop(0)

def get_alerts():
    with alerts_lock:
        return list(alerts_global)

# MODELS
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# MEMORY
down_timer = {}
side_timer = {}
talk_timer = {}
move_timer = {}
eye_timer = {}

yawn_timer = {}
talk_timer_class = {}

def clamp(v):
    return max(0, min(100, v))

def eye_closed(pts):
    return abs(pts[159][1] - pts[145][1]) < 5

def detect_id(frame, bbox):
    x1, y1, x2, y2 = bbox
    roi = frame[y2:y2+150, x1:x2]

    if roi.size == 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([90, 80, 60])
    upper_blue = np.array([140, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    blue_ratio = np.sum(mask > 0) / mask.size

    return blue_ratio > 0.08


# OBJECT DETECTION
def detect_objects(frame):
    try:
        results = yolo_model(frame, conf=0.5, verbose=False)[0]
        detected = []

        for box in results.boxes:
            cls = int(box.cls[0])
            label = yolo_model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detected.append((label, (x1, y1, x2, y2)))

        return detected
    except:
        return []

# MAIN FUNCTION
def analyze_frame(frame, mode="class", subject=None):

    global focus_history

    h, w, _ = frame.shape
    detections = []

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = face_mesh.process(rgb)
    pose_results = pose.process(rgb)

    if not faces.multi_face_landmarks:
        return detections, frame

    objects = detect_objects(frame) if mode == "exam" else []

    for sid, face in enumerate(faces.multi_face_landmarks):

        pts = [(int(lm.x*w), int(lm.y*h)) for lm in face.landmark]

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]

        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

        id_present = detect_id(frame, (x1, y1, x2, y2))

        # 🔥 ONLY IF ID PRESENT
        if not id_present:
            continue

        nose = pts[1]
        center = (x1 + x2) / 2
        face_offset = abs(nose[0] - center) / (x2 - x1 + 1e-6)

        mouth = abs(pts[13][1] - pts[14][1])
        speaking = mouth > 18

        movement = 0
        if pose_results.pose_landmarks:
            lm = pose_results.pose_landmarks.landmark
            movement = abs(lm[11].x - lm[12].x) * 200

        # CLASS MODE
        if mode == "class":

            if sid not in yawn_timer:
                yawn_timer[sid] = talk_timer_class[sid] = eye_timer[sid] = 0

            interaction = clamp(mouth * 3)

            # Yawn detection
            if mouth > 18:
                yawn_timer[sid] += 1
            else:
                yawn_timer[sid] = 0

            if interaction > 35:
                talk_timer_class[sid] += 1
            else:
                talk_timer_class[sid] = 0

            if eye_closed(pts):
                eye_timer[sid] += 1
            else:
                eye_timer[sid] = 0

            # 🔥 IMPROVED FOCUS
            focus = (
                0.5 * (100 - face_offset * 100) +
                0.2 * (100 - interaction) +
                0.3 * (100 - movement)
            )

            # 🔥 STRONG PENALTIES
            if eye_timer[sid] > 5:
                focus -= 40

            if talk_timer_class[sid] > 5:
                focus -= 20

            if yawn_timer[sid] > 5:
                focus -= 20

            # 🔥 HEAD TURN PENALTY
            if face_offset > 0.3:
                focus -= 25

            focus = clamp(focus)

            focus_history.append(focus)

            # COLOR
            color = (0,0,255) if focus < 40 else (0,255,0)

            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,f"F:{int(focus)} I:{int(interaction)}",
                        (x1,y1-10),0,0.6,color,2)

            detections.append((x1,y1,x2,y2,focus,interaction,0))

        # EXAM MODE 
        else:

            cx = int((x1+x2)/2)
            cy = int((y1+y2)/2)

            row = int((cy/h)*5)+1
            col = int((cx/w)*6)+1

            for d in [down_timer,side_timer,talk_timer,move_timer,eye_timer]:
                if sid not in d:
                    d[sid] = 0

            if face_offset > 0.35:
                down_timer[sid] += 1
            else:
                down_timer[sid] = 0

            if face_offset > 0.25:
                side_timer[sid] += 1
            else:
                side_timer[sid] = 0

            if speaking:
                talk_timer[sid] += 1
            else:
                talk_timer[sid] = 0

            if movement > 15:
                move_timer[sid] += 1
            else:
                move_timer[sid] = 0

            if eye_closed(pts):
                eye_timer[sid] += 1
            else:
                eye_timer[sid] = 0

            risk = 0

            if talk_timer[sid] > 3:
                risk += min(30, talk_timer[sid]*3)
                add_alert(f"Row {row} Col {col} → Talking")

            if down_timer[sid] > 5:
                risk += min(25, down_timer[sid]*2)
                add_alert(f"Row {row} Col {col} → Looking Down")

            if side_timer[sid] > 4:
                risk += min(20, side_timer[sid]*2)
                add_alert(f"Row {row} Col {col} → Looking Side")

            if move_timer[sid] > 4:
                risk += min(20, move_timer[sid]*2)
                add_alert(f"Row {row} Col {col} → Movement")

            if eye_timer[sid] > 5:
                risk += min(25, eye_timer[sid]*3)
                add_alert(f"Row {row} Col {col} → Eyes Closed")

            for label,(ox1,oy1,ox2,oy2) in objects:
                if oy1 > y2:
                    if label == "cell phone":
                        risk += 40
                        add_alert(f"🚨 Row {row} Col {col} → PHONE")
                    elif label in ["book","notebook","paper"]:
                        risk += 30
                        add_alert(f"🚨 Row {row} Col {col} → MATERIAL")

            if not id_present:
                risk += 10

            risk = min(100, risk)

            color = (0,255,0) if risk <= 40 else (0,0,255)

            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,f"Risk:{int(risk)}%",
                        (x1,y1-10),0,0.6,color,2)

            detections.append((x1,y1,x2,y2,0,0,risk))

    return detections, frame