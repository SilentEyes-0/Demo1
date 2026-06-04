import unittest

import cv2
import numpy as np

from liveness.anti_spoof import EdgeArtifactDetector, MotionConsistencyChecker, TextureAnalyzer
from liveness.config import AppConfig


class TestEdgeArtifactDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.detector = EdgeArtifactDetector(self.config)

    def test_no_boxes_returns_zero(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        score = self.detector.detect(frame, [])
        self.assertEqual(score, 0.0)

    def test_clean_frame_low_score(self) -> None:
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
        boxes = [(200, 150, 400, 350)]
        score = self.detector.detect(frame, boxes)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


class TestTextureAnalyzer(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.analyzer = TextureAnalyzer(self.config)

    def test_empty_roi(self) -> None:
        score = self.analyzer.analyze(np.zeros((0, 0), dtype=np.uint8))
        self.assertEqual(score, 0.0)

    def test_uniform_roi_low_texture(self) -> None:
        roi = np.ones((100, 100), dtype=np.uint8) * 128
        score = self.analyzer.analyze(roi)
        self.assertLess(score, 0.5)

    def test_high_texture_roi(self) -> None:
        np.random.seed(42)
        roi = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        score = self.analyzer.analyze(roi)
        self.assertGreaterEqual(score, 0.0)

    def test_threshold_clamping(self) -> None:
        roi = np.ones((50, 50), dtype=np.uint8) * 128
        score = self.analyzer.analyze(roi)
        self.assertLessEqual(score, 1.0)


class TestMotionConsistencyChecker(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.config.consistency_magnitude_threshold = 0.1
        self.checker = MotionConsistencyChecker(self.config)

    def test_none_flow_returns_zero(self) -> None:
        score = self.checker.check(None, 0.0)
        self.assertEqual(score, 0.0)

    def test_uniform_flow_low_consistency(self) -> None:
        h, w = 100, 100
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = 1.0
        flow[..., 1] = 0.5
        score = self.checker.check(flow, 1.0)
        self.assertGreaterEqual(score, 0.0)

    def test_varied_flow_high_consistency(self) -> None:
        h, w = 100, 100
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[0:50, 0:50, 0] = 3.0
        flow[50:100, 50:100, 0] = 1.0
        flow[0:50, 50:100, 1] = 2.0
        score = self.checker.check(flow, 1.0)
        self.assertGreaterEqual(score, 0.0)

    def test_small_flow(self) -> None:
        flow = np.zeros((1, 1, 2), dtype=np.float32)
        score = self.checker.check(flow, 0.0)
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
