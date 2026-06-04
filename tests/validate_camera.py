"""
Camera validation script.

Tests:
    1. Camera can be opened
    2. Frames can be read
    3. Frame dimensions are valid
    4. Face detection works (if a face is present)
    5. Pipeline runs without errors for N frames

Usage:
    python -m tests.validate_camera [--camera 0] [--frames 50]
"""
import argparse
import logging
import sys

import cv2  # type: ignore

from liveness.config import AppConfig
from liveness.face_detector import FaceDetector
from liveness.features import ShiTomasiDetector
from liveness.optical_flow import FarnebackFlow, LucasKanadeTracker

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("validate")


def validate(config: AppConfig, num_frames: int) -> bool:
    all_ok = True

    logger.info("Opening camera %d...", config.camera_index)
    cap = cv2.VideoCapture(config.camera_index)
    if not cap.isOpened():
        logger.error("FAIL: Cannot open camera %d", config.camera_index)
        return False
    logger.info("OK: Camera opened")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)

    ok, frame = cap.read()
    if not ok or frame is None:
        logger.error("FAIL: Cannot read initial frame")
        cap.release()
        return False
    logger.info("OK: Frame read - shape=%s, dtype=%s", frame.shape, frame.dtype)

    if frame.shape[0] < 100 or frame.shape[1] < 100:
        logger.warning("WARN: Frame dimensions are very small: %s", frame.shape)

    detector = FaceDetector(config)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detector.detect(gray)
    logger.info("Face detection: %d face(s) found in initial frame", len(boxes))

    features = ShiTomasiDetector(config)
    lk = LucasKanadeTracker(config)
    fb = FarnebackFlow(config)

    logger.info("Running pipeline for %d frames...", num_frames)
    face_count = 0
    errors = 0

    for i in range(num_frames):
        ok, frame = cap.read()
        if not ok:
            logger.warning("WARN: Failed to read frame %d", i)
            errors += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = detector.detect(gray)

        if boxes:
            face_count += 1
            roi = detector.extract_roi(frame, boxes[0])
            roi = detector.standardize_roi(roi, config.roi_width, config.roi_height)
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            try:
                lk.track(roi_gray, features)
                fb.compute(roi_gray)
            except Exception as e:
                logger.error("FAIL: Pipeline error at frame %d: %s", i, e)
                errors += 1
                all_ok = False
        else:
            lk = LucasKanadeTracker(config)
            fb.reset()

    cap.release()

    logger.info("")
    logger.info("=" * 50)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 50)
    logger.info("  Frames processed: %d", num_frames)
    logger.info("  Frames with face: %d", face_count)
    logger.info("  Pipeline errors:  %d", errors)
    logger.info("  Status:           %s", "PASS" if all_ok else "FAIL")
    logger.info("=" * 50)

    if face_count == 0:
        logger.warning("NOTE: No faces detected. Ensure a face is visible to the camera.")
        logger.warning("      This does not indicate a bug - it may be environmental.")

    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Camera validation tool")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    config = AppConfig(
        camera_index=args.camera,
        camera_width=args.width,
        camera_height=args.height,
    )

    success = validate(config, args.frames)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
