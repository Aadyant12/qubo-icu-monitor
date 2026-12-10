#!/usr/bin/env python3
"""Offline verification script: runs local Pose (TubeGuard), local Audio (YAMNet),
and optional Gemini Vitals on captures/test_frame.jpg and captures/test_clip.mp4.

Usage:
    .venv/bin/python scripts/test_detectors.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_monitor import AudioMonitor
from src.gemini_vision import GeminiVisionAnalyzer, annotate_vitals_frame, evaluate_vitals_breaches
from src.tube_guard import TubeGuard


def extract_pcm_16k(clip_path: Path) -> np.ndarray:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(clip_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    frame_path = PROJECT_ROOT / "captures" / "test_frame.jpg"
    clip_path = PROJECT_ROOT / "captures" / "test_clip.mp4"

    print("=== 1. Local Pose Detection (Pan/Tilt-Proof TubeGuard) ===")
    if frame_path.exists():
        frame = cv2.imread(str(frame_path))
        guard = TubeGuard()
        try:
            res = guard.process_frame(frame)
            print(f"  Poses detected     : {res.poses_detected}")
            print(f"  Patient found      : {res.patient_found}")
            print(f"  Caregiver standing : {res.caregiver_detected}")
            print(f"  Hand near face     : {res.hand_near_face} ({res.debug_note})")
        finally:
            guard.close()
    else:
        print(f"  [SKIP] {frame_path} not found. Run scripts/test_stream.py first.")

    print("\n=== 2. Local Audio Classification (YAMNet Cough + Monitor Alarm) ===")
    if clip_path.exists():
        pcm = extract_pcm_16k(clip_path)
        print(f"  Extracted {len(pcm) / 16000:.2f}s of 16kHz mono PCM audio.")
        audio_mon = AudioMonitor()
        try:
            chunk_size = 16000
            for sec_idx in range(0, len(pcm) // chunk_size):
                chunk = pcm[sec_idx * chunk_size : (sec_idx + 1) * chunk_size]
                events, scores = audio_mon.process_chunk(chunk)
                top3 = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
                top_str = ", ".join(f"{k}={v:.2f}" for k, v in top3)
                print(f"  t={sec_idx:02d}s: {top_str}")
                for ev in events:
                    print(f"    -> TRIGGERED {ev.kind.upper()}: {ev.summary}")
        finally:
            audio_mon.close()
    else:
        print(f"  [SKIP] {clip_path} not found. Run scripts/test_stream.py first.")

    print("\n=== 3. Gemini Vision Vitals Check (Optional if GEMINI_API_KEY set) ===")
    if os.getenv("GEMINI_API_KEY") and frame_path.exists():
        import yaml

        cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")) or {}
        vision_cfg = cfg.get("vision") or {}
        model_name = str(vision_cfg.get("model", "gemini-3.5-flash-lite"))
        analyzer = GeminiVisionAnalyzer(
            model=model_name,
            vitals_model=str(vision_cfg.get("vitals_model") or "") or None,
            media_resolution=str(vision_cfg.get("media_resolution", "high")),
            monitor_enhance_enabled=bool(vision_cfg.get("monitor_enhance_enabled", True)),
            monitor_enhance_mode=str(vision_cfg.get("monitor_enhance_mode", "auto")),
        )
        test_bgr = cv2.imread(str(frame_path))
        reading = analyzer.read_vitals(test_bgr)
        print(f"  Model : {model_name}")
        print(f"  Result: {reading}")
        if reading is not None:
            thresholds = (cfg.get("vitals") or {}).get("thresholds", {})
            breaches = evaluate_vitals_breaches(reading, thresholds)
            annotated = annotate_vitals_frame(
                test_bgr, reading, thresholds=thresholds, breaches=breaches
            )
            out_path = PROJECT_ROOT / "captures" / "test_vitals_annotated.jpg"
            cv2.imwrite(str(out_path), annotated)
            print(f"  Annotated image saved to: {out_path}")
    else:
        print("  [SKIP] Set GEMINI_API_KEY in `.env` to test Gemini Vision vitals reading.")


if __name__ == "__main__":
    main()
