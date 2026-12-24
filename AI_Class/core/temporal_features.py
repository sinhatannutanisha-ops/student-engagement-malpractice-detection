from collections import deque
import numpy as np


class TemporalFeatureEngine:

    def __init__(self, window_size=30):
        self.window_size = window_size

        # Rolling buffers
        self.pitch_buffer = deque(maxlen=window_size)
        self.yaw_buffer = deque(maxlen=window_size)
        self.movement_buffer = deque(maxlen=window_size)
        self.mouth_buffer = deque(maxlen=window_size)

        # Duration counters (frame based)
        self.down_duration = 0
        self.side_duration = 0
        self.movement_duration = 0
        self.speaking_duration = 0

    def update(self, pitch_dev, yaw_dev, movement, mouth_activity):

        # ----------------------------
        # Store values in rolling window
        # ----------------------------
        self.pitch_buffer.append(pitch_dev)
        self.yaw_buffer.append(yaw_dev)
        self.movement_buffer.append(movement)
        self.mouth_buffer.append(mouth_activity)

        # ----------------------------
        # Head Down Detection
        # ----------------------------
        if abs(pitch_dev) > 25:   # looking down strongly
            self.down_duration += 1
        else:
            self.down_duration = 0

        # ----------------------------
        # Side Looking Detection
        # ----------------------------
        if abs(yaw_dev) > 20:   # looking left/right strongly
            self.side_duration += 1
        else:
            self.side_duration = 0

        # ----------------------------
        # Sudden Movement Detection
        # ----------------------------
        if movement > 15:
            self.movement_duration += 1
        else:
            self.movement_duration = 0

        # ----------------------------
        # Speaking Detection
        # ----------------------------
        if mouth_activity > 0.04:
            self.speaking_duration += 1
        else:
            self.speaking_duration = 0

        # ----------------------------
        # Movement Volatility
        # ----------------------------
        if len(self.movement_buffer) > 5:
            movement_volatility = float(np.std(self.movement_buffer))
        else:
            movement_volatility = 0.0

        # ----------------------------
        # RETURN EXACT KEYS (IMPORTANT)
        # ----------------------------
        return {
            "down_duration": int(self.down_duration),
            "side_duration": int(self.side_duration),
            "movement_duration": int(self.movement_duration),
            "speaking_duration": int(self.speaking_duration),
            "movement_volatility": float(movement_volatility)
        }
