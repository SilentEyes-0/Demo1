import argparse
import logging
import sys

from liveness import AppConfig, LivenessPipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time face liveness detection using classical computer vision",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index")
    parser.add_argument("--threshold", type=float, default=0.40,
                        help="Liveness score threshold (0-1)")
    parser.add_argument("--roi-width", type=int, default=400,
                        help="Face ROI resize width")
    parser.add_argument("--roi-height", type=int, default=600,
                        help="Face ROI resize height")
    parser.add_argument("--camera-width", type=int, default=640,
                        help="Camera capture width")
    parser.add_argument("--camera-height", type=int, default=480,
                        help="Camera capture height")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity")
    return parser


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def main() -> None:
    args = _build_parser().parse_args()
    _setup_logging(args.log_level)

    cfg = AppConfig(
        camera_index=args.camera,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        roi_width=args.roi_width,
        roi_height=args.roi_height,
        liveness_threshold=args.threshold,
    )
    pipeline = LivenessPipeline(cfg)

    try:
        pipeline.run()
    except RuntimeError as exc:
        logging.error("Pipeline error: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
