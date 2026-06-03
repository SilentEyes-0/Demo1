from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    model_path: str = "models/yolov8n-face.pt"
    camera_index: int = 0
    detect_conf: float = 0.45
    detect_imgsz: int = 320
    roi_width: int = 400
    roi_height: int = 600
    ear_threshold: float = 0.21
    blink_consecutive_frames: int = 2
    flow_pyr_scale: float = 0.5
    flow_levels: int = 3
    flow_winsize: int = 15
    flow_iterations: int = 3
    flow_poly_n: int = 5
    flow_poly_sigma: float = 1.2
    breathing_window: int = 50
    breathing_std_threshold: float = 0.015
    liveness_threshold: float = 0.55
