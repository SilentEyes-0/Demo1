from typing import Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


Box = Tuple[int, int, int, int]


class YoloFaceDetector:
    def __init__(self, model_path: str, conf: float = 0.45, imgsz: int = 320) -> None:
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz

    @staticmethod
    def _clamp(value: int, low: int, high: int) -> int:
        return max(low, min(value, high))

    def detect(self, frame) -> Optional[Box]:
        results = self.model.predict(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device="cpu",
            verbose=False,
            max_det=1,
        )
        if not results:
            return None

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None

        best = boxes.xyxy[0].tolist()
        x1, y1, x2, y2 = (int(best[0]), int(best[1]), int(best[2]), int(best[3]))
        h, w = frame.shape[:2]
        x1 = self._clamp(x1, 0, w - 1)
        y1 = self._clamp(y1, 0, h - 1)
        x2 = self._clamp(x2, 0, w - 1)
        y2 = self._clamp(y2, 0, h - 1)

        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def extract_roi(frame: np.ndarray, box: Box) -> np.ndarray:
        x1, y1, x2, y2 = box
        return frame[y1:y2, x1:x2]

    @staticmethod
    def standardize_roi(face_roi: np.ndarray, width: int, height: int) -> np.ndarray:
        return cv2.resize(face_roi, (width, height), interpolation=cv2.INTER_LINEAR)
