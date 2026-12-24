import cv2
import os
import time

from StudentEngagementAI.backend.focus_detector import analyze_frame
from StudentEngagementAI.backend.session_tracker import log_class_snapshot, export_summary, start_new_session

SESSION_ROOT = "sessions"


# ======================
# CAMERA MODE
# ======================
def run_camera_session(camera_index=0, mode="class", subject="maths"):

    start_new_session()

    cap = cv2.VideoCapture(camera_index)

    folder = os.path.join(
        SESSION_ROOT,
        f"{mode}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(folder, exist_ok=True)

    last_log = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections, frame = analyze_frame(frame, mode, subject)

        # log every second
        if time.time() - last_log > 1:
            log_class_snapshot(detections, mode)
            last_log = time.time()

        cv2.imshow("AI Classroom", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    return export_summary(folder)


# ======================
# VIDEO MODE (🔥 FIXED)
# ======================
def run_video_session(video_path, mode="class", subject="maths"):

    start_new_session()

    cap = cv2.VideoCapture(video_path)

    folder = os.path.join(
        SESSION_ROOT,
        f"{mode}_video_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(folder, exist_ok=True)

    last_log = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections, _ = analyze_frame(frame, mode, subject)

        # log every second
        if time.time() - last_log > 1:
            log_class_snapshot(detections, mode)
            last_log = time.time()

    cap.release()

    return export_summary(folder)