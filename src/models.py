"""Automatic downloader for official Google MediaPipe local models (Pose & YAMNet)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
YAMNET_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "audio_classifier/yamnet/float32/latest/yamnet.tflite"
)

POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_full.task"
YAMNET_MODEL_PATH = MODELS_DIR / "yamnet.tflite"


def _download_if_missing(url: str, dest: Path, label: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    print(f"[INFO] Downloading {label} (~few MB) to {dest}...")
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(dest)
    print(f"[INFO] Downloaded {label} ({dest.stat().st_size // 1024} KB).")
    return dest


def ensure_pose_model() -> Path:
    """Return path to local MediaPipe PoseLandmarker Full model, downloading if needed."""
    return _download_if_missing(POSE_MODEL_URL, POSE_MODEL_PATH, "MediaPipe PoseLandmarker (full)")


def ensure_yamnet_model() -> Path:
    """Return path to local MediaPipe YAMNet AudioClassifier model, downloading if needed."""
    return _download_if_missing(YAMNET_MODEL_URL, YAMNET_MODEL_PATH, "MediaPipe YAMNet AudioClassifier")
