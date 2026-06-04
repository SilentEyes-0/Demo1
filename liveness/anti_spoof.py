from typing import List, Tuple

import cv2
import numpy as np

from .config import AppConfig


class EdgeArtifactDetector:
    def __init__(self, config: AppConfig) -> None:
        self._low = config.edge_canny_low
        self._high = config.edge_canny_high

    def detect(self, frame: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> float:
        if not boxes:
            return 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, self._low, self._high, apertureSize=3)
        h, w = frame.shape[:2]
        scores = []
        for (x1, y1, x2, y2) in boxes:
            margin = 50
            roi_x1 = max(0, x1 - margin)
            roi_y1 = max(0, y1 - margin)
            roi_x2 = min(w, x2 + margin)
            roi_y2 = min(h, y2 + margin)
            surround = edges[roi_y1:roi_y2, roi_x1:roi_x2].copy()
            face_mask = np.zeros_like(surround)
            fx1 = x1 - roi_x1
            fy1 = y1 - roi_y1
            fx2 = x2 - roi_x1
            fy2 = y2 - roi_y1
            cv2.rectangle(face_mask, (fx1, fy1), (fx2, fy2), 255, -1)
            surround_edges = cv2.bitwise_and(surround, cv2.bitwise_not(face_mask))
            total_pixels = surround_edges.size
            if total_pixels == 0:
                scores.append(0.0)
                continue
            edge_ratio = float(np.count_nonzero(surround_edges)) / float(total_pixels)
            scores.append(edge_ratio)
        return max(scores) if scores else 0.0


class TextureAnalyzer:
    def __init__(self, config: AppConfig) -> None:
        self._threshold = config.texture_laplacian_threshold

    def analyze(self, roi_gray: np.ndarray) -> float:
        if roi_gray.size == 0:
            return 0.0
        lap_var = cv2.Laplacian(roi_gray, cv2.CV_64F).var()
        score = min(lap_var / self._threshold, 1.0) if self._threshold > 0 else 0.0
        return float(score)


class MotionConsistencyChecker:
    def __init__(self, config: AppConfig) -> None:
        self._magnitude_threshold = config.consistency_magnitude_threshold
        self._regions = config.spatial_regions

    def check(self, flow: np.ndarray, mu: float) -> float:
        if flow is None:
            return 0.0
        h, w = flow.shape[:2]
        if h < 2 or w < 2:
            return 0.0
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)
        rows = max(2, int(np.sqrt(self._regions)))
        cols = max(2, self._regions // rows)
        rh = h // rows
        cw = w // cols
        region_vars = []
        for r in range(rows):
            for c in range(cols):
                y1 = r * rh
                y2 = min((r + 1) * rh, h)
                x1 = c * cw
                x2 = min((c + 1) * cw, w)
                region = mag[y1:y2, x1:x2]
                if region.size > 0:
                    region_vars.append(float(np.var(region)))
        if not region_vars:
            return 0.0
        spatial_variance = float(np.std(region_vars))
        if mu < self._magnitude_threshold:
            return 0.5
        return float(min(spatial_variance / 2.0, 1.0))
