from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class MotionStats:
    mean_motion: float
    motion_variance: float
    motion_energy: float


class LandmarkMotionAnalyzer:
    def __init__(self) -> None:
        self._prev_points: Optional[np.ndarray] = None

    def update(self, points: np.ndarray) -> float:
        if self._prev_points is None:
            self._prev_points = points.copy()
            return 0.0

        movement = np.linalg.norm(points - self._prev_points, axis=1)
        self._prev_points = points.copy()
        return float(np.mean(movement)) if movement.size else 0.0


class OpticalFlowAnalyzer:
    BREATH_BOX_HALF_WIDTH = 12
    BREATH_BOX_HALF_HEIGHT = 8

    def __init__(
        self,
        pyr_scale: float,
        levels: int,
        winsize: int,
        iterations: int,
        poly_n: int,
        poly_sigma: float,
        breathing_window: int,
        breathing_std_threshold: float,
    ) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._farneback_args = dict(
            pyr_scale=pyr_scale,
            levels=levels,
            winsize=winsize,
            iterations=iterations,
            poly_n=poly_n,
            poly_sigma=poly_sigma,
            flags=0,
        )
        self._breathing_signal = deque(maxlen=breathing_window)
        self._breathing_window = breathing_window
        self._breathing_std_threshold = breathing_std_threshold

    def update(self, gray_roi: np.ndarray, breathing_points: np.ndarray) -> Tuple[MotionStats, float, bool]:
        if self._prev_gray is None:
            self._prev_gray = gray_roi.copy()
            return MotionStats(0.0, 0.0, 0.0), 0.0, False

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray_roi,
            None,
            **self._farneback_args,
        )
        self._prev_gray = gray_roi.copy()

        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)
        mean_motion = float(np.mean(mag))
        motion_variance = float(np.var(mag))
        motion_energy = float(np.mean(mag * mag))

        breathing_value = self._breathing_from_flow(flow, breathing_points)
        self._breathing_signal.append(breathing_value)
        breathing_present = self._is_breathing_present()

        stats = MotionStats(mean_motion, motion_variance, motion_energy)
        return stats, breathing_value, breathing_present

    @staticmethod
    def _safe_box(cx: int, cy: int, half_w: int, half_h: int, width: int, height: int) -> Tuple[int, int, int, int]:
        """Return a boundary-clamped box centered at (cx, cy)."""
        x1 = max(0, cx - half_w)
        y1 = max(0, cy - half_h)
        x2 = min(width, cx + half_w)
        y2 = min(height, cy + half_h)
        return x1, y1, x2, y2

    def _breathing_from_flow(self, flow: np.ndarray, breathing_points: np.ndarray) -> float:
        h, w = flow.shape[:2]
        if breathing_points.shape[0] < 2:
            return 0.0

        samples = []
        for x, y in breathing_points:
            cx, cy = int(x), int(y)
            x1, y1, x2, y2 = self._safe_box(
                cx,
                cy,
                self.BREATH_BOX_HALF_WIDTH,
                self.BREATH_BOX_HALF_HEIGHT,
                w,
                h,
            )
            if x2 <= x1 or y2 <= y1:
                continue
            region_y = flow[y1:y2, x1:x2, 1]
            if region_y.size:
                samples.append(float(np.mean(region_y)))

        if not samples:
            return 0.0
        return float(np.mean(samples))

    def _is_breathing_present(self) -> bool:
        if len(self._breathing_signal) < self._breathing_window:
            return False
        signal = np.asarray(self._breathing_signal, dtype=np.float32)
        centered = signal - np.mean(signal)
        std = float(np.std(centered))
        if std < self._breathing_std_threshold:
            return False

        signs = np.sign(centered)
        zero_crossings = int(np.sum((signs[1:] * signs[:-1]) < 0))
        return zero_crossings >= 2
