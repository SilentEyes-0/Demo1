# Real-Time Face Liveness Detection and Anti-Spoofing

## Project Structure

```text
/tmp/workspace/SilentEyes-0/Demo1
├── liveness
│   ├── __init__.py
│   ├── blink.py
│   ├── config.py
│   ├── face_detector.py
│   ├── landmarks.py
│   ├── motion.py
│   ├── pipeline.py
│   └── scoring.py
├── main.py
├── models
│   └── yolov8n-face.pt   # place model here
├── requirements.txt
└── README.md
```

## Setup

1. Open terminal in repository:
   ```bash
   cd /tmp/workspace/SilentEyes-0/Demo1
   ```
2. Create environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create models folder (if missing):
   ```bash
   mkdir -p models
   ```
5. Download YOLOv8n face model and place it at:
   ```text
   /tmp/workspace/SilentEyes-0/Demo1/models/yolov8n-face.pt
   ```

## Run

```bash
python main.py --model models/yolov8n-face.pt --camera 0 --conf 0.45 --threshold 0.55
```

Press `q` or `ESC` to quit.

## Notes

- CPU-only execution is used (`device="cpu"`).
- Pipeline processes only detected face ROI after resizing to exactly `400x600`.
- Output label: `LIVE` or `SPOOF`.
