import numpy as np


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """Compute EAR from 6 eye landmarks ordered as [p1, p2, p3, p4, p5, p6]."""
    vertical_1 = np.linalg.norm(eye[1] - eye[5])
    vertical_2 = np.linalg.norm(eye[2] - eye[4])
    horizontal = np.linalg.norm(eye[0] - eye[3])
    if horizontal <= 1e-6:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


class BlinkCounter:
    def __init__(self, ear_threshold: float, consecutive_frames: int) -> None:
        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        self.blinks = 0
        self._ear_low_frames = 0

    def update(self, left_eye: np.ndarray, right_eye: np.ndarray) -> int:
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) * 0.5

        if ear < self.ear_threshold:
            self._ear_low_frames += 1
        else:
            if self._ear_low_frames >= self.consecutive_frames:
                self.blinks += 1
            self._ear_low_frames = 0

        return self.blinks
