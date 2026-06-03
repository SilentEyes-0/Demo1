import argparse

from liveness import AppConfig, LivenessPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time face liveness detection and anti-spoofing",
    )
    parser.add_argument("--model", default="models/yolov8n-face.pt", help="Path to YOLOv8n face model")
    parser.add_argument("--camera", type=int, default=0, help="Webcam camera index")
    parser.add_argument("--conf", type=float, default=0.45, help="YOLO confidence threshold")
    parser.add_argument("--threshold", type=float, default=0.55, help="Liveness score threshold")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = AppConfig(
        model_path=args.model,
        camera_index=args.camera,
        detect_conf=args.conf,
        liveness_threshold=args.threshold,
    )
    pipeline = LivenessPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
