from pathlib import Path
import hashlib
from urllib.request import urlretrieve

MODEL_URL = "https://github.com/lindevs/yolov8-face/releases/download/1.0.0/yolov8n-face-lindevs.pt"
MODEL_SHA256 = "a72e65818b9d61b15d6b5f58996b2391c827f4508c5725706cf61d05a9a70e49"


def download_model() -> None:
    model_dir = Path("models")
    model_path = model_dir / "yolov8n-face.pt"

    if model_path.exists():
        print(f"✓ Model already exists at {model_path}")
        return

    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        urlretrieve(MODEL_URL, model_path)
    except Exception as exc:
        print(f"✗ Failed to download model from {MODEL_URL}: {exc}")
        raise

    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if checksum != MODEL_SHA256:
        model_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded model checksum does not match expected value.")

    print(f"✓ Model downloaded successfully to {model_path}")


if __name__ == "__main__":
    download_model()
