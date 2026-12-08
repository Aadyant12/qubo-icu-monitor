#!/usr/bin/env python3
"""Phase 1 Verification Tool: Discover Qubo Smart Cam 360 and capture a live test snapshot + clip.

Usage:
    .venv/bin/python scripts/test_stream.py
    .venv/bin/python scripts/test_stream.py --duration 10 --quality high
    .venv/bin/python scripts/test_stream.py --device-id <camera_uuid>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qubopy.devices import QuboCamera

from src.session import SessionNotFoundError, build_authenticated_client


def parse_ffprobe_summary(probe_data: dict[str, Any]) -> dict[str, Any]:
    """Extract video and audio stream metadata from ffprobe JSON output."""
    streams = probe_data.get("streams", [])
    video_info: dict[str, Any] | None = None
    audio_info: dict[str, Any] | None = None

    for stream in streams:
        codec_type = stream.get("codec_type")
        if codec_type == "video" and video_info is None:
            video_info = {
                "codec": stream.get("codec_name"),
                "width": stream.get("width"),
                "height": stream.get("height"),
                "fps": stream.get("avg_frame_rate") or stream.get("r_frame_rate"),
            }
        elif codec_type == "audio" and audio_info is None:
            audio_info = {
                "codec": stream.get("codec_name"),
                "sample_rate": stream.get("sample_rate"),
                "channels": stream.get("channels"),
            }

    return {
        "video": video_info,
        "audio": audio_info,
        "duration": probe_data.get("format", {}).get("duration"),
    }


def probe_media(clip_path: Path) -> dict[str, Any]:
    """Run ffprobe on a captured clip and return parsed stream metadata."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("ffprobe not found on PATH. Install FFmpeg with: brew install ffmpeg")

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(clip_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return parse_ffprobe_summary(json.loads(result.stdout))


def capture_from_rtsps(
    stream_url: str,
    clip_path: Path,
    frame_path: Path,
    duration_sec: int,
    timeout_sec: int,
) -> None:
    """Capture a short video+audio clip and extract a high-quality JPEG frame via FFmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH. Install FFmpeg with: brew install ffmpeg")

    clip_path.parent.mkdir(parents=True, exist_ok=True)
    frame_path.parent.mkdir(parents=True, exist_ok=True)

    # Qubo's Wowza RTSPS relay requires TCP transport (`-rtsp_transport tcp`).
    # Re-encode audio to AAC if present so MP4 muxing succeeds across PCMA/G.711 streams.
    capture_cmd = [
        ffmpeg_bin,
        "-y",
        "-rtsp_transport",
        "tcp",
        "-i",
        stream_url,
        "-t",
        str(duration_sec),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-movflags",
        "+faststart",
        str(clip_path),
    ]
    print(f"[INFO] Capturing {duration_sec}s test clip over Qubo Cloud RTSPS (TCP)...")
    proc = subprocess.run(
        capture_cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec + duration_sec,
    )
    if proc.returncode != 0 or not clip_path.exists() or clip_path.stat().st_size == 0:
        stderr_tail = "\n".join(proc.stderr.splitlines()[-15:])
        raise RuntimeError(
            f"FFmpeg failed to capture stream (exit {proc.returncode}).\n"
            f"Recent FFmpeg output:\n{stderr_tail}"
        )

    # Extract a crisp JPEG frame ~2 seconds into the clip (after keyframes settle).
    seek_sec = min(2, max(0, duration_sec - 1))
    frame_cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        str(seek_sec),
        "-i",
        str(clip_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(frame_path),
    ]
    subprocess.run(frame_cmd, capture_output=True, text=True, check=True)


async def run_verification(
    device_id: str | None,
    quality: str,
    duration_sec: int,
    timeout_sec: int,
    list_only: bool,
) -> int:
    try:
        client = build_authenticated_client()
    except SessionNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1

    async with client:
        devices = await client.get_all_devices()
        if not devices:
            print("[ERROR] No Qubo devices found on this account.")
            return 1

        cameras = [d for d in devices if isinstance(d, QuboCamera)]
        print(f"\nDiscovered {len(devices)} Qubo device(s) ({len(cameras)} camera/doorbell):\n")
        for idx, dev in enumerate(devices, start=1):
            kind = "CAMERA" if isinstance(dev, QuboCamera) else type(dev).__name__
            print(f"  {idx}. [{kind}] {dev.name} | model={dev.model} | device_id={dev.device_id}")

        if not cameras:
            print("\n[ERROR] No Qubo cameras found on this account.")
            return 1

        if list_only:
            return 0

        target: QuboCamera | None = None
        if device_id:
            for cam in cameras:
                if cam.device_id == device_id:
                    target = cam
                    break
            if target is None:
                print(f"\n[ERROR] Camera with device_id={device_id} not found.")
                return 1
        else:
            target = cameras[0]

        print(f"\n[INFO] Selecting camera: {target.name} ({target.model}) [{target.device_id}]")
        try:
            await target.refresh()
            print(f"       Online        : {target.is_online}")
            print(f"       Privacy Mode  : {target.is_privacy_mode_on}")
            print(f"       Night Mode    : {target.night_mode}")
            print(f"       LAN IP        : {target.lan_ip_address}")
            print(f"       Wi-Fi RSSI    : {target.wifi_rssi} dBm ({target.wifi_ssid})")
        except Exception as exc:
            print(f"[WARN] Could not refresh camera shadow metadata: {exc}")

        if target.is_privacy_mode_on:
            print("[WARN] Camera appears to have Privacy Mode ON — stream may be blank or rejected.")

        clip_path = PROJECT_ROOT / "captures" / "test_clip.mp4"
        frame_path = PROJECT_ROOT / "captures" / "test_frame.jpg"

        print(f"\n[INFO] Requesting cloud RTSPS live stream (quality={quality})...")
        stream_url = await target.start_stream(quality=quality)
        # Mask the ephemeral token in terminal output.
        safe_preview = str(stream_url).split("?")[0] + "?token=***"
        print(f"[INFO] Stream URL minted: {safe_preview}")

        try:
            capture_from_rtsps(
                stream_url=str(stream_url),
                clip_path=clip_path,
                frame_path=frame_path,
                duration_sec=duration_sec,
                timeout_sec=timeout_sec,
            )
        finally:
            try:
                await target.stop_stream(quality=quality)
                print("[INFO] Cleanly closed cloud stream session.")
            except Exception as exc:
                print(f"[WARN] stop_stream returned non-fatal warning: {exc}")

        summary = probe_media(clip_path)
        video = summary["video"]
        audio = summary["audio"]

        print("\n" + "=" * 60)
        print("PHASE 1 READINESS REPORT")
        print("=" * 60)
        print(f"Camera Device ID : {target.device_id}")
        print(f"Snapshot Saved   : {frame_path}")
        print(f"Clip Saved       : {clip_path} ({summary.get('duration')}s)")
        if video:
            print(
                f"Video Stream     : YES — {video['width']}x{video['height']} "
                f"({video['codec']}, fps={video['fps']})"
            )
        else:
            print("Video Stream     : NO (unexpected)")

        if audio:
            print(
                f"Audio Stream     : YES — {audio['codec']} @ {audio['sample_rate']} Hz "
                f"({audio['channels']} ch)  <-- Ready for coughing & alarm detection!"
            )
        else:
            print(
                "Audio Stream     : NO — Audio was not present in the RTSPS stream. "
                "Check microphone settings in the Qubo app."
            )

        print("\nNext Steps:")
        print(f"  1. Open snapshot:  open {frame_path}")
        print("     Verify you can clearly read HR, SpO2, BP numbers and see the patient's hands/bed.")
        print(f"  2. Play clip:      open {clip_path}")
        print("     Verify room audio (voices / monitor beeps / coughing) is audible.")
        print(f"  3. Test AI detectors: .venv/bin/python scripts/test_detectors.py")
        print(f"  4. Run monitor:       .venv/bin/python -m src.main --dry-run")
        print("=" * 60)
        return 0


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Phase 1 Qubo Smart Cam 360 Stream Tester")
    parser.add_argument("--device-id", default=None, help="Specific Qubo camera device_id")
    parser.add_argument(
        "--quality", choices=["high", "low"], default="high", help="Stream quality (default: high)"
    )
    parser.add_argument(
        "--duration", type=int, default=10, help="Clip capture duration in seconds (default: 10)"
    )
    parser.add_argument(
        "--timeout", type=int, default=25, help="Connection timeout in seconds (default: 25)"
    )
    parser.add_argument(
        "--list-only", action="store_true", help="Only list devices without opening a live stream"
    )
    args = parser.parse_args()

    device_id = args.device_id or (os.getenv("QUBO_DEVICE_ID") or "").strip() or None
    if not device_id:
        cfg_path = PROJECT_ROOT / "config.yaml"
        if cfg_path.exists():
            import yaml

            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            configured_id = (cfg.get("camera") or {}).get("device_id") or ""
            if configured_id:
                device_id = configured_id

    exit_code = asyncio.run(
        run_verification(
            device_id=device_id,
            quality=args.quality,
            duration_sec=args.duration,
            timeout_sec=args.timeout,
            list_only=args.list_only,
        )
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
