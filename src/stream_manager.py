"""Continuous Qubo cloud RTSPS stream manager with simultaneous video + 16kHz audio demuxing.

Wraps `python -m qubopy stream --pipe` (which automatically re-mints ephemeral Wowza tokens every
2-5 minutes on EOF/stall) and pipes MPEG-TS into a single FFmpeg process that outputs:
  • Video frames @ configurable FPS (MJPEG over stdout) -> thread-safe ring buffer
  • Audio PCM @ 16kHz mono float32 (s16le over secondary pipe fd) -> callback queue
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Callable

import cv2
import numpy as np

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


class QuboStreamManager:
    """Manages continuous video + audio ingestion from a Qubo camera via qubopy --pipe."""

    def __init__(
        self,
        *,
        device_id: str,
        quality: str = "high",
        video_fps: float = 2.0,
        audio_sample_rate: int = 16000,
        reconnect_delay_sec: int = 5,
        on_audio_chunk: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.device_id = device_id
        self.quality = quality
        self.video_fps = video_fps
        self.audio_sample_rate = audio_sample_rate
        self.reconnect_delay_sec = reconnect_delay_sec
        self.on_audio_chunk = on_audio_chunk

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=12)
        self._last_frame_ts: float = 0.0
        self._started_ts: float = 0.0
        self._last_error_code: str | None = None
        self._last_error_message: str | None = None
        self._last_error_ts: float = 0.0

        self._qubopy_proc: subprocess.Popen[bytes] | None = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._supervisor_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background stream supervisor thread."""
        self._stop_event.clear()
        self._started_ts = time.time()
        self._supervisor_thread = threading.Thread(
            target=self._supervise_loop, name="qubo-stream-supervisor", daemon=True
        )
        self._supervisor_thread.start()

    def stop(self) -> None:
        """Stop all stream processes cleanly."""
        self._stop_event.set()
        self._terminate_children()
        if self._supervisor_thread and self._supervisor_thread.is_alive():
            self._supervisor_thread.join(timeout=5.0)

    def get_latest_frame(self) -> tuple[float, np.ndarray] | None:
        """Return (timestamp, frame_bgr copy) or None if no frame has arrived yet."""
        with self._lock:
            if not self._frames:
                return None
            ts, frame = self._frames[-1]
            return ts, frame.copy()

    def get_recent_frames(self, count: int = 3) -> list[np.ndarray]:
        """Return up to `count` recent frames spaced cleanly across the ring buffer."""
        with self._lock:
            if not self._frames:
                return []
            items = list(self._frames)
        if len(items) <= count:
            return [f.copy() for _, f in items]
        step = max(1, (len(items) - 1) // max(1, count - 1))
        picked = items[-1 - step * (count - 1) :: step][-count:]
        return [f.copy() for _, f in picked]

    def seconds_since_last_frame(self) -> float:
        ref = self._last_frame_ts or self._started_ts
        return max(0.0, time.time() - ref) if ref else 0.0

    def get_last_error(self) -> tuple[str | None, str | None, float]:
        """Return (error_code, error_message, timestamp) for the latest active stream error."""
        with self._lock:
            return self._last_error_code, self._last_error_message, self._last_error_ts

    def is_stream_limit_reached(self) -> bool:
        """Return True if Qubo is currently rejecting stream mints with ERR_STM_003."""
        with self._lock:
            return self._last_error_code == "ERR_STM_003"

    def _terminate_children(self) -> None:
        for proc in (self._ffmpeg_proc, self._qubopy_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self._ffmpeg_proc = None
        self._qubopy_proc = None

    def _supervise_loop(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            print("[ERROR] ffmpeg not found on PATH; cannot start stream.")
            return

        while not self._stop_event.is_set():
            audio_r_fd, audio_w_fd = os.pipe()
            try:
                qubopy_cmd = [
                    sys.executable,
                    "-m",
                    "qubopy",
                    "stream",
                    "--pipe",
                    "--device-id",
                    self.device_id,
                    "--quality",
                    self.quality,
                    "--ffmpeg-bin",
                    ffmpeg_bin,
                ]
                ffmpeg_cmd = [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "mpegts",
                    "-i",
                    "pipe:0",
                    # Output 1: MJPEG frames to stdout
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"fps={self.video_fps}",
                    "-q:v",
                    "4",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "pipe:1",
                    # Output 2: 16kHz mono s16le PCM audio to secondary pipe fd
                    "-map",
                    "0:a:0?",
                    "-ac",
                    "1",
                    "-ar",
                    str(self.audio_sample_rate),
                    "-f",
                    "s16le",
                    f"pipe:{audio_w_fd}",
                ]

                print(f"[INFO] Starting continuous Qubo stream for device {self.device_id}...")
                self._qubopy_proc = subprocess.Popen(
                    qubopy_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                assert self._qubopy_proc.stdout is not None

                self._ffmpeg_proc = subprocess.Popen(
                    ffmpeg_cmd,
                    stdin=self._qubopy_proc.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    pass_fds=(audio_w_fd,),
                )
                # Close parent's copy of write end so EOF propagates when ffmpeg exits.
                os.close(audio_w_fd)
                audio_w_fd = -1
                self._qubopy_proc.stdout.close()

                video_thread = threading.Thread(
                    target=self._read_video_loop,
                    args=(self._ffmpeg_proc.stdout,),
                    daemon=True,
                )
                audio_thread = threading.Thread(
                    target=self._read_audio_loop,
                    args=(audio_r_fd,),
                    daemon=True,
                )
                qubopy_err_thread = threading.Thread(
                    target=self._drain_stderr,
                    args=(self._qubopy_proc.stderr, "qubopy"),
                    daemon=True,
                )
                ffmpeg_err_thread = threading.Thread(
                    target=self._drain_stderr,
                    args=(self._ffmpeg_proc.stderr, "ffmpeg"),
                    daemon=True,
                )
                video_thread.start()
                audio_thread.start()
                qubopy_err_thread.start()
                ffmpeg_err_thread.start()

                # Block until ffmpeg exits or stop requested.
                while not self._stop_event.is_set():
                    if self._ffmpeg_proc.poll() is not None:
                        break
                    time.sleep(0.5)

                self._terminate_children()
                video_thread.join(timeout=2.0)
                audio_thread.join(timeout=2.0)
                qubopy_err_thread.join(timeout=1.0)
                ffmpeg_err_thread.join(timeout=1.0)

            except Exception as exc:
                print(f"[WARN] Stream pipeline error: {exc}")
                self._terminate_children()
            finally:
                if audio_w_fd != -1:
                    try:
                        os.close(audio_w_fd)
                    except OSError:
                        pass

            if not self._stop_event.is_set():
                print(f"[INFO] Stream ended; reconnecting in {self.reconnect_delay_sec}s...")
                self._stop_event.wait(self.reconnect_delay_sec)

    def _inspect_stderr_line(self, label: str, line: str, *, now: float | None = None) -> None:
        """Track notable stream errors (such as Qubo ERR_STM_003 device stream limit)."""
        if label != "qubopy":
            return
        ts = time.time() if now is None else now
        if "ERR_STM_003" in line or "Device stream limit reached" in line:
            with self._lock:
                self._last_error_code = "ERR_STM_003"
                self._last_error_message = line
                self._last_error_ts = ts
        elif "ERR_AUTH_002" in line or "Authentication Error" in line:
            with self._lock:
                self._last_error_code = "ERR_AUTH_002"
                self._last_error_message = line
                self._last_error_ts = ts
        elif "Stream mint failed" in line:
            with self._lock:
                self._last_error_code = "STREAM_MINT_FAILED"
                self._last_error_message = line
                self._last_error_ts = ts

    def _drain_stderr(self, err_pipe, label: str) -> None:
        if err_pipe is None:
            return
        try:
            for raw_line in err_pipe:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or self._stop_event.is_set():
                    continue
                if "Could not find ref with POC" in line or "Error constructing the frame RPS" in line:
                    continue
                self._inspect_stderr_line(label, line)
                print(f"[{label}] {line}")
        except Exception:
            pass

    def _read_video_loop(self, stdout_pipe) -> None:
        buf = bytearray()
        logged_first = False
        try:
            while not self._stop_event.is_set():
                chunk = stdout_pipe.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    start = buf.find(JPEG_SOI)
                    if start == -1:
                        buf.clear()
                        break
                    end = buf.find(JPEG_EOI, start + 2)
                    if end == -1:
                        if start > 0:
                            del buf[:start]
                        break
                    jpg_bytes = bytes(buf[start : end + 2])
                    del buf[: end + 2]

                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        now = time.time()
                        if not logged_first:
                            logged_first = True
                            h, w = frame.shape[:2]
                            print(f"[INFO] Video stream connected! First frame received ({w}x{h}).")
                        with self._lock:
                            self._frames.append((now, frame))
                            self._last_frame_ts = now
                            self._last_error_code = None
                            self._last_error_message = None
                            self._last_error_ts = 0.0
        except Exception as exc:
            if not self._stop_event.is_set():
                print(f"[WARN] Video reader stopped: {exc}")

    def _read_audio_loop(self, audio_r_fd: int) -> None:
        bytes_per_sec = self.audio_sample_rate * 2  # 16-bit mono PCM
        buf = bytearray()
        logged_first = False
        try:
            with os.fdopen(audio_r_fd, "rb", buffering=0) as f:
                while not self._stop_event.is_set():
                    chunk = f.read(8192)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= bytes_per_sec:
                        raw = bytes(buf[:bytes_per_sec])
                        del buf[:bytes_per_sec]
                        if not logged_first:
                            logged_first = True
                            print(f"[INFO] Audio stream connected! Streaming {self.audio_sample_rate}Hz mono PCM.")
                        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if self.on_audio_chunk is not None:
                            try:
                                self.on_audio_chunk(pcm)
                            except Exception as exc:
                                print(f"[WARN] Audio callback error: {exc}")
        except Exception as exc:
            if not self._stop_event.is_set():
                print(f"[WARN] Audio reader stopped: {exc}")
