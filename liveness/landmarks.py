from dataclasses import dataclass
from typing import Any, List, Optional

import cv2
import numpy as np
from mediapipe.python import solutions as mp_solutions


LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
NOSE_IDX = [1, 2, 98, 327]
MOUTH_IDX = [13, 14, 61, 291]
BREATHING_IDX = [1, 13]


@dataclass
class LandmarkSet:
    left_eye: np.ndarray
    right_eye: np.ndarray
    nose: np.ndarray
    mouth: np.ndarray
    breathing: np.ndarray
    all_points: np.ndarray


class FaceLandmarkExtractor:
    def __init__(self) -> None:
        self._mp_face_mesh = mp_solutions.face_mesh
        self._mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    @staticmethod
    def _to_points(face_landmarks: Any, indices: List[int], width: int, height: int) -> np.ndarray:
        points = []
        for idx in indices:
            lm = face_landmarks.landmark[idx]
            points.append((lm.x * width, lm.y * height))
        return np.asarray(points, dtype=np.float32)

    def extract(self, face_roi_bgr: np.ndarray) -> Optional[LandmarkSet]:
        rgb = cv2.cvtColor(face_roi_bgr, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None

        face_landmarks = result.multi_face_landmarks[0]
        h, w = face_roi_bgr.shape[:2]

        left_eye = self._to_points(face_landmarks, LEFT_EYE_IDX, w, h)
        right_eye = self._to_points(face_landmarks, RIGHT_EYE_IDX, w, h)
        nose = self._to_points(face_landmarks, NOSE_IDX, w, h)
        mouth = self._to_points(face_landmarks, MOUTH_IDX, w, h)
        breathing = self._to_points(face_landmarks, BREATHING_IDX, w, h)

        key_indices = sorted(set(LEFT_EYE_IDX + RIGHT_EYE_IDX + NOSE_IDX + MOUTH_IDX))
        all_points = self._to_points(face_landmarks, key_indices, w, h)

        return LandmarkSet(
            left_eye=left_eye,
            right_eye=right_eye,
            nose=nose,
            mouth=mouth,
            breathing=breathing,
            all_points=all_points,
        )

    def close(self) -> None:
        self._mesh.close()
