import cv2
import numpy as np


def estimate_head_pose(landmarks, image_shape):

    image_points = np.array([
        landmarks[1],   # Nose tip
        landmarks[33],  # Left eye
        landmarks[263], # Right eye
        landmarks[61],  # Left mouth
        landmarks[291], # Right mouth
        landmarks[199]  # Chin
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (-30.0, -30.0, -30.0),
        (30.0, -30.0, -30.0),
        (-30.0, 30.0, -30.0),
        (30.0, 30.0, -30.0),
        (0.0, 50.0, -30.0)
    ])

    size = image_shape
    focal_length = size[1]
    center = (size[1] / 2, size[0] / 2)

    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]

    return pitch, yaw, roll
