import numpy as np


def compute_movement(prev_center, current_center):

    if prev_center is None:
        return 0.0

    dx = current_center[0] - prev_center[0]
    dy = current_center[1] - prev_center[1]

    return float(np.sqrt(dx**2 + dy**2))


def compute_mouth_activity(landmarks):

    upper_lip = landmarks[13]
    lower_lip = landmarks[14]

    mouth_distance = abs(upper_lip[1] - lower_lip[1])

    return float(mouth_distance)
