from typing import Optional

import cv2
import numpy as np

from .config import AppConfig


class ShiTomasiDetector:
    def __init__(self, config: AppConfig) -> None:
        self._max_corners = config.st_max_corners
        self._quality_level = config.st_quality_level
        self._min_distance = config.st_min_distance
        self._block_size = config.st_block_size
        self._use_harris = config.st_use_harris
        self._k = config.st_k

    def detect(self, gray: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if gray.size == 0:
            return None
        if gray.dtype != np.uint8:
            gray = cv2.convertScaleAbs(gray)
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self._max_corners,
            qualityLevel=self._quality_level,
            minDistance=self._min_distance,
            blockSize=self._block_size,
            useHarrisDetector=self._use_harris,
            k=self._k,
            mask=mask,
        )
        if points is None or len(points) == 0:
            return None
        return points
