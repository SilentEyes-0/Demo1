from dataclasses import asdict

import cv2

from .blink import BlinkCounter
from .config import AppConfig
from .face_detector import YoloFaceDetector
from .landmarks import FaceLandmarkExtractor
from .motion import LandmarkMotionAnalyzer, OpticalFlowAnalyzer
from .scoring import LivenessScorer


class LivenessPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.detector = YoloFaceDetector(config.model_path, config.detect_conf, config.detect_imgsz)
        self.landmarks = FaceLandmarkExtractor()
        self.blinks = BlinkCounter(config.ear_threshold, config.blink_consecutive_frames)
        self.landmark_motion = LandmarkMotionAnalyzer()
        self.flow = OpticalFlowAnalyzer(
            pyr_scale=config.flow_pyr_scale,
            levels=config.flow_levels,
            winsize=config.flow_winsize,
            iterations=config.flow_iterations,
            poly_n=config.flow_poly_n,
            poly_sigma=config.flow_poly_sigma,
            breathing_window=config.breathing_window,
            breathing_std_threshold=config.breathing_std_threshold,
        )
        self.scorer = LivenessScorer(config.liveness_threshold)

    def run(self) -> None:
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            raise RuntimeError("Unable to open webcam")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                box = self.detector.detect(frame)
                display = frame.copy()

                if box is not None:
                    x1, y1, x2, y2 = box
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    face_roi = self.detector.extract_roi(frame, box)
                    std_roi = self.detector.standardize_roi(
                        face_roi,
                        self.config.roi_width,
                        self.config.roi_height,
                    )

                    landmark_set = self.landmarks.extract(std_roi)
                    if landmark_set is not None:
                        blink_count = self.blinks.update(landmark_set.left_eye, landmark_set.right_eye)
                        avg_landmark_motion = self.landmark_motion.update(landmark_set.all_points)

                        gray_roi = cv2.cvtColor(std_roi, cv2.COLOR_BGR2GRAY)
                        motion_stats, _, breathing_present = self.flow.update(
                            gray_roi,
                            landmark_set.breathing,
                        )

                        decision = self.scorer.score(
                            blink_count=blink_count,
                            landmark_motion=avg_landmark_motion,
                            motion_stats=motion_stats,
                            breathing_present=breathing_present,
                        )

                        label = "LIVE" if decision.is_live else "SPOOF"
                        color = (0, 255, 0) if decision.is_live else (0, 0, 255)
                        cv2.putText(
                            display,
                            f"{label} score={decision.score:.2f} blinks={blink_count}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                            cv2.LINE_AA,
                        )

                cv2.imshow("Liveness Detection", display)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        finally:
            cap.release()
            self.landmarks.close()
            cv2.destroyAllWindows()
