from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class AppConfig:
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480

    roi_width: int = 400
    roi_height: int = 600

    haar_scale_factor: float = 1.15
    haar_min_neighbors: int = 5
    haar_min_size: Tuple[int, int] = (120, 120)

    st_max_corners: int = 80
    st_quality_level: float = 0.02
    st_min_distance: float = 15.0
    st_block_size: int = 3
    st_use_harris: bool = False
    st_k: float = 0.04

    lk_win_size: Tuple[int, int] = (21, 21)
    lk_max_level: int = 3
    lk_max_iter: int = 30
    lk_eps: float = 0.01

    fb_pyr_scale: float = 0.5
    fb_levels: int = 3
    fb_winsize: int = 15
    fb_iterations: int = 3
    fb_poly_n: int = 5
    fb_poly_sigma: float = 1.2
    fb_flags: int = 0

    feature_redetect_interval: int = 5
    feature_min_count: int = 8
    feature_max_count: int = 200

    d_norm_factor: float = 8.0
    mu_norm_factor: float = 4.0
    sigma2_norm_factor: float = 2.0

    liveness_threshold: float = 0.40
    smoothing_alpha: float = 0.65

    enable_edge_check: bool = True
    enable_texture_check: bool = True
    enable_consistency_check: bool = True
    edge_canny_low: int = 50
    edge_canny_high: int = 150
    texture_laplacian_threshold: float = 12.0
    spatial_regions: int = 4
    consistency_magnitude_threshold: float = 0.3
