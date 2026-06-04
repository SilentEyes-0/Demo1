import logging
import time
from typing import Optional

import cv2
import numpy as np

from .anti_spoof import EdgeArtifactDetector, MotionConsistencyChecker, TextureAnalyzer
from .config import AppConfig
from .face_detector import FaceDetector
from .features import ShiTomasiDetector
from .optical_flow import FarnebackFlow, LucasKanadeTracker
from .scorer import LivenessResult, LivenessScorer
from .ui import OverlayRenderer

logger = logging.getLogger(__name__)


class LivenessPipeline:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._face_detector = FaceDetector(config)
        self._feature_detector = ShiTomasiDetector(config)
        self._lk_tracker = LucasKanadeTracker(config)
        self._farneback = FarnebackFlow(config)
        self._edge_detector = EdgeArtifactDetector(config)
        self._texture_analyzer = TextureAnalyzer(config)
        self._consistency_checker = MotionConsistencyChecker(config)
        self._scorer = LivenessScorer(config)
        self._renderer = OverlayRenderer(config)
        self._running = False

    def run(self) -> None:
        cap = cv2.VideoCapture(self._config.camera_index)
        if not cap.isOpened():
            logger.error("Cannot open camera %d", self._config.camera_index)
            raise RuntimeError(
                f"Cannot open camera at index {self._config.camera_index}. "
                "Check camera connection and permissions."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.camera_height)

        self._running = True
        logger.info(
            "Pipeline started (camera=%d, threshold=%.2f)",
            self._config.camera_index,
            self._config.liveness_threshold,
        )

        try:
            self._main_loop(cap)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception:
            logger.exception("Unexpected pipeline error")
            raise
        finally:
            self._running = False
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Pipeline shut down")

    def _main_loop(self, cap: cv2.VideoCapture) -> None:
        fps_timer = _FPSTimer()
        last_result: Optional[LivenessResult] = None
        last_d = 0.0
        last_mu = 0.0
        last_sigma2 = 0.0

        while self._running:
            loop_start = time.perf_counter()

            ok, frame = cap.read()
            if not ok:
                logger.warning("Empty frame from camera")
                time.sleep(0.01)
                continue

            display = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = self._face_detector.detect(gray)

            face_count = len(boxes)
            result: Optional[LivenessResult] = None

            if face_count > 0:
                box = boxes[0]
                FaceDetector.draw_boxes(display, boxes, (0, 255, 0))
                d, mu, sigma2 = self._process_face(frame, gray, box)

                edge_score = 0.0
                texture_score = 0.0
                consistency_score = 0.0

                if self._config.enable_edge_check:
                    edge_score = self._edge_detector.detect(frame, boxes)
                if self._config.enable_texture_check:
                    roi = FaceDetector.extract_roi(frame, box)
                    std_roi = FaceDetector.standardize_roi(
                        roi, self._config.roi_width, self._config.roi_height
                    )
                    roi_gray = cv2.cvtColor(std_roi, cv2.COLOR_BGR2GRAY)
                    texture_score = self._texture_analyzer.analyze(roi_gray)

                result = self._scorer.compute(
                    d=d, mu=mu, sigma2=sigma2,
                    edge_score=edge_score,
                    texture_score=texture_score,
                    consistency_score=consistency_score,
                )

                last_result = result
                last_d = d
                last_mu = mu
                last_sigma2 = sigma2
            else:
                self._lk_tracker = LucasKanadeTracker(self._config)
                self._farneback.reset()
                self._scorer.reset()

            proc_time = (time.perf_counter() - loop_start) * 1000.0
            fps_timer.tick()

            current_result = last_result if last_result is not None else LivenessResult()

            display = self._renderer.render(
                display, current_result,
                fps=fps_timer.fps(),
                face_count=face_count,
                proc_time_ms=proc_time,
                d=last_d,
                mu=last_mu,
                sigma2=last_sigma2,
            )

            cv2.imshow("Face Liveness Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                logger.info("Exit key pressed")
                break

    def _process_face(self,
                      frame: np.ndarray,
                      gray: np.ndarray,
                      box: tuple,
                      ) -> tuple:
        roi = FaceDetector.extract_roi(frame, box)
        std_roi = FaceDetector.standardize_roi(
            roi, self._config.roi_width, self._config.roi_height
        )
        roi_gray = cv2.cvtColor(std_roi, cv2.COLOR_BGR2GRAY) if std_roi.ndim == 3 else std_roi

        d, point_count = self._lk_tracker.track(roi_gray, self._feature_detector)

        mu, sigma2, flow = self._farneback.compute(roi_gray)

        if self._config.enable_consistency_check and flow is not None:
            _ = self._consistency_checker.check(flow, mu)

        return d, mu, sigma2


class _FPSTimer:
    def __init__(self, window: int = 30) -> None:
        self._timestamps = []

    def tick(self) -> None:
        now = time.perf_counter()
        self._timestamps.append(now)
        cutoff = now - 2.0
        self._timestamps = [t for t in self._timestamps if t >= cutoff]

    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
