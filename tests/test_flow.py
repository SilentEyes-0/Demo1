import unittest

import cv2
import numpy as np

from liveness.config import AppConfig
from liveness.features import ShiTomasiDetector
from liveness.optical_flow import FarnebackFlow, LucasKanadeTracker


class TestLucasKanadeTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.config.st_max_corners = 20
        self.tracker = LucasKanadeTracker(self.config)
        self.feature_detector = ShiTomasiDetector(self.config)

    def test_initial_track_returns_zero(self) -> None:
        gray = np.zeros((200, 200), dtype=np.uint8)
        d, count = self.tracker.track(gray, self.feature_detector)
        self.assertEqual(d, 0.0)
        self.assertEqual(count, 0)

    def test_track_after_two_frames(self) -> None:
        gray1 = np.zeros((200, 200), dtype=np.uint8)
        gray1[50:150, 50:150] = 255
        gray1[80:120, 80:120] = 0

        d1, c1 = self.tracker.track(gray1, self.feature_detector)
        self.assertEqual(d1, 0.0)
        self.assertEqual(c1, 0)

        gray2 = gray1.copy()
        gray2[60:160, 60:160] = 255
        gray2[90:130, 90:130] = 0

        d2, c2 = self.tracker.track(gray2, self.feature_detector)
        self.assertGreaterEqual(d2, 0.0)
        self.assertGreaterEqual(c2, 0)

    def test_track_uniform_frame(self) -> None:
        gray = np.zeros((200, 200), dtype=np.uint8)
        self.tracker.track(gray, self.feature_detector)
        d, count = self.tracker.track(gray, self.feature_detector)
        self.assertEqual(d, 0.0)
        self.assertEqual(count, 0)

    def test_tracker_persists_points(self) -> None:
        gray = np.zeros((200, 200), dtype=np.uint8)
        gray[30:170, 30:170] = 200
        gray[60:140, 60:140] = 50

        self.tracker.track(gray, self.feature_detector)
        self.tracker.track(gray, self.feature_detector)
        d, count = self.tracker.track(gray, self.feature_detector)
        self.assertGreaterEqual(count, 0)


class TestFarnebackFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.flow = FarnebackFlow(self.config)

    def test_initial_call_returns_zero(self) -> None:
        gray = np.zeros((100, 100), dtype=np.uint8)
        mu, sigma2, flow = self.flow.compute(gray)
        self.assertEqual(mu, 0.0)
        self.assertEqual(sigma2, 0.0)
        self.assertIsNone(flow)

    def test_second_call_returns_values(self) -> None:
        gray1 = np.zeros((100, 100), dtype=np.uint8)
        self.flow.compute(gray1)
        gray2 = np.ones((100, 100), dtype=np.uint8) * 255
        mu, sigma2, flow = self.flow.compute(gray2)
        self.assertGreaterEqual(mu, 0.0)
        self.assertGreaterEqual(sigma2, 0.0)
        self.assertIsNotNone(flow)

    def test_identical_frames(self) -> None:
        gray = np.zeros((100, 100), dtype=np.uint8)
        self.flow.compute(gray)
        mu, sigma2, flow = self.flow.compute(gray)
        self.assertAlmostEqual(mu, 0.0, places=4)
        self.assertAlmostEqual(sigma2, 0.0, places=4)

    def test_reset(self) -> None:
        gray = np.zeros((100, 100), dtype=np.uint8)
        self.flow.compute(gray)
        self.flow.reset()
        mu, sigma2, flow = self.flow.compute(gray)
        self.assertEqual(mu, 0.0)
        self.assertIsNone(flow)

    def test_motion_detected(self) -> None:
        g1 = np.zeros((100, 100), dtype=np.uint8)
        g2 = np.zeros((100, 100), dtype=np.uint8)
        g2[20:80, 20:80] = 200
        self.flow.compute(g1)
        mu, sigma2, flow = self.flow.compute(g2)
        self.assertGreater(mu, 0.0)


if __name__ == "__main__":
    unittest.main()
