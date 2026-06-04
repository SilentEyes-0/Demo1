import unittest

import cv2
import numpy as np

from liveness.config import AppConfig
from liveness.face_detector import FaceDetector


class TestFaceDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.detector = FaceDetector(self.config)

    def test_extract_roi_valid(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        box = (100, 100, 300, 400)
        roi = self.detector.extract_roi(frame, box)
        self.assertEqual(roi.shape, (300, 200, 3))

    def test_extract_roi_clamped(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        box = (-10, -10, 200, 200)
        roi = self.detector.extract_roi(frame, box)
        self.assertEqual(roi.shape, (100, 100, 3))

    def test_extract_roi_empty(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        box = (50, 50, 50, 50)
        roi = self.detector.extract_roi(frame, box)
        self.assertGreater(roi.size, 0)

    def test_standardize_roi(self) -> None:
        roi = np.ones((200, 150, 3), dtype=np.uint8) * 128
        std = self.detector.standardize_roi(roi, 400, 600)
        self.assertEqual(std.shape, (600, 400, 3))

    def test_standardize_roi_empty(self) -> None:
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        std = self.detector.standardize_roi(empty, 400, 600)
        self.assertEqual(std.shape, (600, 400, 3))

    def test_detect_no_face(self) -> None:
        gray = np.zeros((480, 640), dtype=np.uint8)
        boxes = self.detector.detect(gray)
        self.assertEqual(len(boxes), 0)

    def test_draw_boxes(self) -> None:
        display = np.zeros((100, 100, 3), dtype=np.uint8)
        boxes = [(10, 10, 50, 50)]
        self.detector.draw_boxes(display, boxes, (0, 255, 0))
        self.assertGreater(display[10, 10].sum(), 0)

    def test_init_cascade(self) -> None:
        self.assertIsNotNone(self.detector)


if __name__ == "__main__":
    unittest.main()
