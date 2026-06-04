from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import AppConfig

Box = Tuple[int, int, int, int]


class FaceDetector:
    def __init__(self, config: AppConfig) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
        self._scale_factor = config.haar_scale_factor
        self._min_neighbors = config.haar_min_neighbors
        self._min_size = config.haar_min_size

    def detect(self, gray: np.ndarray) -> List[Box]:
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if faces is None or len(faces) == 0:
            return []
        return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in faces]

    @staticmethod
    def extract_roi(frame: np.ndarray, box: Box) -> np.ndarray:
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        return frame[y1:y2, x1:x2]

    @staticmethod
    def standardize_roi(roi: np.ndarray, width: int, height: int) -> np.ndarray:
        if roi.size == 0:
            return np.zeros((height, width, 3), dtype=np.uint8)
        return cv2.resize(roi, (width, height), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def draw_boxes(display: np.ndarray, boxes: List[Box], color: Tuple[int, int, int]) -> None:
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
