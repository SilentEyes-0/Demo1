import unittest

import cv2
import numpy as np

from liveness.config import AppConfig
from liveness.features import ShiTomasiDetector


class TestShiTomasiDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.detector = ShiTomasiDetector(self.config)

    def test_detect_on_synthetic_pattern(self) -> None:
        gray = np.zeros((200, 200), dtype=np.uint8)
        gray[50:150, 50:150] = 255
        gray[80:120, 80:120] = 0
        corners = self.detector.detect(gray)
        self.assertIsNotNone(corners)
        self.assertGreater(len(corners), 0)

    def test_detect_uniform_returns_none(self) -> None:
        gray = np.zeros((200, 200), dtype=np.uint8)
        corners = self.detector.detect(gray)
        self.assertIsNone(corners)

    def test_detect_with_mask(self) -> None:
        gray = np.zeros((200, 200), dtype=np.uint8)
        gray[50:150, 50:150] = 255
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[60:140, 60:140] = 255
        corners = self.detector.detect(gray, mask=mask)
        if corners is not None:
            for c in corners:
                x, y = c.ravel()
                self.assertGreater(mask[int(y), int(x)], 0)

    def test_detect_empty_gray(self) -> None:
        empty = np.zeros((0, 0), dtype=np.uint8)
        corners = self.detector.detect(empty)
        self.assertIsNone(corners)

    def test_max_corners_respected(self) -> None:
        self.config.st_max_corners = 5
        det = ShiTomasiDetector(self.config)
        gray = np.zeros((200, 200), dtype=np.uint8)
        gray[20:180, 20:180] = 255
        checker = np.indices((160, 160)).sum(0) % 2 * 255
        gray[20:180, 20:180] = checker.astype(np.uint8)
        corners = det.detect(gray)
        if corners is not None:
            self.assertLessEqual(len(corners), 5)

    def test_non_uint8_input(self) -> None:
        gray = np.zeros((100, 100), dtype=np.float64)
        gray[30:70, 30:70] = 255.0
        gray[45:55, 45:55] = 0.0
        corners = self.detector.detect(gray)
        self.assertIsNotNone(corners)


if __name__ == "__main__":
    unittest.main()
