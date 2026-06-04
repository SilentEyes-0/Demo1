from typing import Optional, Tuple

import cv2
import numpy as np

from .config import AppConfig


class LucasKanadeTracker:
    def __init__(self, config: AppConfig) -> None:
        self._lk_params = {
            "winSize": config.lk_win_size,
            "maxLevel": config.lk_max_level,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                         config.lk_max_iter, config.lk_eps),
        }
        self._redetect_interval = config.feature_redetect_interval
        self._min_count = config.feature_min_count
        self._max_count = config.feature_max_count
        self._frame_count = 0
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_points: Optional[np.ndarray] = None

    def track(self,
              gray: np.ndarray,
              feature_detector: "ShiTomasiDetector",
              ) -> Tuple[float, int]:
        self._frame_count += 1
        h, w = gray.shape

        need_redetect = (self._prev_points is None
                         or len(self._prev_points) < self._min_count
                         or (self._frame_count % self._redetect_interval == 0
                             and len(self._prev_points) < self._max_count))

        if need_redetect:
            mask = np.ones((h, w), dtype=np.uint8) * 255
            if self._prev_points is not None:
                for p in self._prev_points.reshape(-1, 2):
                    cx, cy = int(p[0]), int(p[1])
                    cv2.circle(mask, (cx, cy), int(self._redetect_interval * 2), 0, -1)
            new_points = feature_detector.detect(gray, mask=mask)
            if new_points is not None:
                self._prev_points = new_points
            elif self._prev_points is None:
                return 0.0, 0

        if self._prev_gray is None or self._prev_points is None:
            self._prev_gray = gray.copy()
            return 0.0, 0

        if len(self._prev_points) < self._min_count:
            new_points = feature_detector.detect(gray)
            if new_points is not None:
                self._prev_points = new_points
            else:
                self._prev_gray = gray.copy()
                return 0.0, 0

        try:
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_points, None, **self._lk_params
            )
        except cv2.error:
            self._prev_gray = gray.copy()
            return 0.0, 0

        status_mask = status.ravel() == 1
        good_prev = self._prev_points[status_mask]
        good_next = next_points[status_mask]

        good_prev = good_prev.reshape(-1, 2)
        good_next = good_next.reshape(-1, 2)

        in_bounds = (
            (good_next[:, 0] >= 0) & (good_next[:, 0] < w) &
            (good_next[:, 1] >= 0) & (good_next[:, 1] < h)
        )
        good_prev = good_prev[in_bounds]
        good_next = good_next[in_bounds]

        if len(good_prev) == 0:
            self._prev_gray = gray.copy()
            return 0.0, 0

        displacement = np.linalg.norm(good_next - good_prev, axis=1)
        d = float(np.mean(displacement))

        self._prev_gray = gray.copy()
        self._prev_points = good_next.reshape(-1, 1, 2)

        return d, len(good_prev)


class FarnebackFlow:
    def __init__(self, config: AppConfig) -> None:
        self._fb_params = {
            "pyr_scale": config.fb_pyr_scale,
            "levels": config.fb_levels,
            "winsize": config.fb_winsize,
            "iterations": config.fb_iterations,
            "poly_n": config.fb_poly_n,
            "poly_sigma": config.fb_poly_sigma,
            "flags": config.fb_flags,
        }
        self._prev_gray: Optional[np.ndarray] = None

    def compute(self, gray: np.ndarray) -> Tuple[float, float, Optional[np.ndarray]]:
        if self._prev_gray is None:
            self._prev_gray = gray.copy()
            return 0.0, 0.0, None

        try:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray, None, **self._fb_params
            )
        except cv2.error:
            self._prev_gray = gray.copy()
            return 0.0, 0.0, None

        self._prev_gray = gray.copy()

        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)
        mu = float(np.mean(mag))
        sigma2 = float(np.var(mag))

        return mu, sigma2, flow

    def reset(self) -> None:
        self._prev_gray = None
