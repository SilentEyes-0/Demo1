# Face Liveness Detection

Real-time face liveness detection using **classical computer vision** only — no machine learning, no deep learning, no pretrained models.

Detects whether a face from a webcam is a **live human** or a **spoof attack** (printed photo, screen replay, static image).

## How It Works

### Pipeline

```
Webcam Frame
    ↓
Haar Cascade → Face bounding box
    ↓
ROI extraction & resize to 400×600
    ↓
Shi-Tomasi → Feature corners
    ↓
Lucas-Kanade sparse optical flow → Average displacement D
    ↓
Farneback dense optical flow → Mean motion μ, motion variance σ²
    ↓
Normalize: D_norm = D/8, μ_norm = μ/4, σ²_norm = σ²/2 (clamped [0,1])
    ↓
Liveness Score L = (D_norm + μ_norm + σ²_norm) / 3
    ↓
Score + temporal smoothing + anti-spoof heuristics
    ↓
LIVE  (L ≥ threshold)    |    SPOOF  (L < threshold)
```

### Mathematical Features

| Feature | Symbol | Formula | Meaning |
|---------|--------|---------|---------|
| Avg Point Displacement | D | (1/N) Σ √((x₂−x₁)² + (y₂−y₁)²) | How much Shi-Tomasi features moved between frames |
| Mean Motion | μ | (1/N) Σ √(u² + v²) | Average Farneback flow magnitude |
| Motion Variance | σ² | (1/N) Σ (√(u²+v²) − μ)² | Variation in Farneback flow across the face |

### Anti-Spoofing Heuristics

| Check | Method | Purpose |
|-------|--------|---------|
| Edge Artifacts | Canny + Hough around face bounding box | Detect screen/photo boundary edges |
| Texture | Laplacian variance on face ROI | Detect low-texture printed photos |
| Motion Consistency | Regional flow variance in face quadrants | Detect rigid planar motion vs natural 3D motion |
| Temporal Smoothing | Median + EMA over last 5 frames | Reduce flickering decisions |

## Installation

```bash
# 1. Clone or enter the project directory
cd Demo1

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

**Dependencies (lightweight):**
- `opencv-python` — Haar cascade, optical flow, image processing
- `numpy` — numerical operations

No GPU required. Runs entirely on CPU.

## Usage

```bash
python main.py --camera 0 --threshold 0.40
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--camera` | `0` | Camera device index |
| `--threshold` | `0.40` | Liveness classification threshold (0–1) |
| `--roi-width` | `400` | Face ROI resize width |
| `--roi-height` | `600` | Face ROI resize height |
| `--camera-width` | `640` | Capture width |
| `--camera-height` | `480` | Capture height |
| `--log-level` | `INFO` | Logging verbosity |

**Controls:** Press `q` or `ESC` to quit.

### On-Screen Display

The UI panel shows:
- STATUS (LIVE green / SPOOF red)
- Liveness score with progress bar
- D (Average Point Displacement)
- μ (Mean Motion)
- σ² (Motion Variance)
- Face count
- FPS
- Processing time per frame
- Anti-spoof scores (edge, texture, consistency)

## Project Structure

```
Demo1/
├── liveness/
│   ├── __init__.py        Module exports
│   ├── config.py          AppConfig dataclass
│   ├── face_detector.py   Haar Cascade face detection
│   ├── features.py        Shi-Tomasi corner detection
│   ├── optical_flow.py    Lucas-Kanade + Farneback flow
│   ├── anti_spoof.py      Edge/texture/consistency heuristics
│   ├── scorer.py          Normalization, scoring, smoothing
│   ├── ui.py              Overlay rendering
│   └── pipeline.py        Main orchestration loop
├── tests/
│   ├── test_face_detector.py
│   ├── test_features.py
│   ├── test_flow.py
│   ├── test_scorer.py
│   ├── test_anti_spoof.py
│   ├── benchmark_fps.py   FPS measurement tool
│   └── validate_camera.py Camera connectivity test
├── main.py                Entry point
├── requirements.txt
└── README.md
```

## Testing

```bash
# Run all unit tests
python -m unittest discover tests -v

# Run specific test
python -m unittest tests.test_scorer -v

# Benchmark FPS
python -m tests.benchmark_fps --camera 0 --frames 300

# Validate camera
python -m tests.validate_camera --camera 0 --frames 100
```

## Performance

| Stage | Typical Time (ms) | Notes |
|-------|-------------------|-------|
| Haar Cascade detection | ~15–30 | Scales with image size, min face size |
| Shi-Tomasi + LK | ~5–10 | 80 corners, 3-level pyramid |
| Farneback flow | ~10–20 | 400×600 ROI, 3 levels |
| Scoring + UI | <1 | Pure NumPy |
| **Total per frame** | **~30–60 ms** | **~16–30 FPS** |

Tips for higher FPS:
- Reduce `--camera-width` / `--camera-height`
- Increase `haar_min_size` in config
- Reduce `st_max_corners`
- Reduce `fb_levels` or increase `fb_winsize`

## Architecture

### Design Principles

- **Modular**: Each CV operation is a separate class with a single responsibility
- **Configurable**: All parameters in `AppConfig` dataclass
- **Stateless per component**: Trackers own their state, easy to reset
- **Graceful degradation**: Logs warnings on empty frames, no face, etc.
- **Logging**: Structured logging throughout

### Key Design Decisions

1. **Haar Cascade** over alternatives: CPU-only, no model files, ships with OpenCV
2. **Shi-Tomasi** features: Lightweight, good repeatability, OpenCV built-in
3. **Two optical flows**: LK for sparse tracking (D), Farneback for dense analysis (μ, σ²)
4. **Normalization with clamping**: Ensures stable [0,1] range regardless of input scale
5. **Classical anti-spoof heuristics**: Edge detection, texture analysis, motion consistency — all without ML

## Troubleshooting

| Problem | Possible Cause | Solution |
|---------|---------------|----------|
| "Cannot open camera" | Wrong camera index | Try `--camera 1` or `0` |
| Low FPS | Large camera resolution | Reduce with `--camera-width 320 --camera-height 240` |
| Always SPOOF | Threshold too high | Lower `--threshold` (try 0.30) |
| Always LIVE | Threshold too low | Raise `--threshold` (try 0.50) |
| No face detected | Poor lighting | Improve lighting, increase `haar_min_size` |
| Camera not detected | Driver issue | Run `tests/validate_camera.py` |

## Future Enhancements

- **Frequency-based liveness**: Analyze micro-motion frequency spectrum for pulse detection
- **Color-based spoof detection**: Compare skin color distribution between face ROI and surrounding area
- **Focus-based**: Check focus blur gradient between face and background
- **Specular reflection**: Real skin has characteristic specular highlights
- **Depth from defocus**: Estimate depth from two camera positions

## License

MIT
