"""
FPS benchmark for the face liveness pipeline.

Usage:
    python -m tests.benchmark_fps [--camera 0] [--frames 200] [--width 640] [--height 480]

Measures:
    - Average FPS over N frames
    - Pipeline latency per frame
    - Face detection FPS
    - Optical flow FPS
"""
import argparse
import logging
import sys
import time

import cv2
import numpy as np

from liveness.config import AppConfig
from liveness.face_detector import FaceDetector
from liveness.features import ShiTomasiDetector
from liveness.optical_flow import FarnebackFlow, LucasKanadeTracker

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("benchmark")


def benchmark(config: AppConfig, num_frames: int) -> dict:
    cap = cv2.VideoCapture(config.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {config.camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)

    detector = FaceDetector(config)
    features = ShiTomasiDetector(config)
    lk = LucasKanadeTracker(config)
    fb = FarnebackFlow(config)

    results = {
        "total_frames": 0,
        "face_frames": 0,
        "detect_times": [],
        "lk_times": [],
        "fb_times": [],
        "total_times": [],
        "fps_values": [],
        "feature_counts": [],
    }

    warmup = 30
    logger.info("Warming up (%d frames)...", warmup)
    for _ in range(warmup):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = detector.detect(gray)
        if boxes:
            roi = detector.extract_roi(frame, boxes[0])
            roi = detector.standardize_roi(roi, config.roi_width, config.roi_height)
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            lk.track(roi_gray, features)
            fb.compute(roi_gray)

    logger.info("Benchmarking %d frames...", num_frames)
    for i in range(num_frames):
        t0 = time.perf_counter()

        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        t1 = time.perf_counter()
        boxes = detector.detect(gray)
        t2 = time.perf_counter()

        if boxes:
            results["face_frames"] += 1
            results["feature_counts"].append(len(boxes))
            roi = detector.extract_roi(frame, boxes[0])
            roi = detector.standardize_roi(roi, config.roi_width, config.roi_height)
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            t3 = time.perf_counter()
            lk.track(roi_gray, features)
            t4 = time.perf_counter()

            t5 = time.perf_counter()
            fb.compute(roi_gray)
            t6 = time.perf_counter()

            results["detect_times"].append((t2 - t1) * 1000)
            results["lk_times"].append((t4 - t3) * 1000)
            results["fb_times"].append((t6 - t5) * 1000)
        else:
            lk = LucasKanadeTracker(config)
            fb.reset()

        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000
        results["total_times"].append(total_ms)

        if total_ms > 0:
            results["fps_values"].append(1000.0 / total_ms)

        results["total_frames"] += 1

    cap.release()

    def _avg(vals):
        return float(np.mean(vals)) if vals else 0.0

    result = {
        "total_frames": results["total_frames"],
        "face_frames": results["face_frames"],
        "avg_fps": _avg(results["fps_values"]),
        "avg_total_ms": _avg(results["total_times"]),
        "avg_detect_ms": _avg(results["detect_times"]),
        "avg_lk_ms": _avg(results["lk_times"]),
        "avg_fb_ms": _avg(results["fb_times"]),
        "min_fps": min(results["fps_values"]) if results["fps_values"] else 0,
        "max_fps": max(results["fps_values"]) if results["fps_values"] else 0,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="FPS benchmark for liveness pipeline")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    config = AppConfig(
        camera_index=args.camera,
        camera_width=args.width,
        camera_height=args.height,
    )

    try:
        results = benchmark(config, args.frames)
    except RuntimeError as e:
        logger.error(e)
        sys.exit(1)

    logger.info("")
    logger.info("=" * 50)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 50)
    logger.info("  Frames processed:  %d", results["total_frames"])
    logger.info("  Frames with face:  %d", results["face_frames"])
    logger.info("  Average FPS:       %.1f", results["avg_fps"])
    logger.info("  Min FPS:           %.1f", results["min_fps"])
    logger.info("  Max FPS:           %.1f", results["max_fps"])
    logger.info("  Avg frame time:    %.2f ms", results["avg_total_ms"])
    logger.info("  Avg detect time:   %.2f ms", results["avg_detect_ms"])
    logger.info("  Avg LK time:       %.2f ms", results["avg_lk_ms"])
    logger.info("  Avg FB time:       %.2f ms", results["avg_fb_ms"])
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
