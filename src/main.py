"""Main 24/7 Home ICU Backup Monitor orchestrator.

Usage:
    .venv/bin/python -m src.main                     # Start 24/7 backup monitoring
    .venv/bin/python -m src.main --dry-run           # Log detections without sending alerts
    .venv/bin/python -m src.main --test-alert        # Send a test notification to ntfy/WhatsApp/Mac
    .venv/bin/python -m src.main --ask "Is the patient resting comfortably?"
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import yaml
from dotenv import load_dotenv

from src.audio_monitor import AudioEvent, AudioMonitor
from src.gemini_vision import (
    GeminiVisionAnalyzer,
    annotate_vitals_frame,
    bgr_to_jpeg_bytes,
    evaluate_vitals_breaches,
    format_vitals_summary,
    has_live_vitals,
    is_confident_patient_absent,
    is_patient_present_signal,
)
from src.notifier import AlertNotifier
from src.session import SessionNotFoundError, build_authenticated_client
from src.storage import MonitorStore
from src.stream_manager import QuboStreamManager
from src.tube_guard import TubeGuard

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class ICUBackupAgent:
    """Coordinates continuous Qubo stream, local Pose/Audio detectors, Gemini verification, and alerts."""

    def __init__(self, cfg: dict[str, Any], *, dry_run: bool = False) -> None:
        self.cfg = cfg
        self.dry_run = dry_run
        self.store = MonitorStore()

        notif_cfg = cfg.get("notifications", {})
        self.notifier = AlertNotifier(
            ntfy_enabled=bool(notif_cfg.get("ntfy_enabled", True)),
            whatsapp_enabled=bool(notif_cfg.get("whatsapp_enabled", True)),
            macos_desktop_enabled=bool(notif_cfg.get("macos_desktop_enabled", True)),
            dry_run=dry_run,
        )

        vision_cfg = cfg.get("vision", {})
        self.vision: GeminiVisionAnalyzer | None = None
        try:
            self.vision = GeminiVisionAnalyzer(
                model=str(vision_cfg.get("model", "gemini-3.5-flash-lite")),
                vitals_model=str(vision_cfg.get("vitals_model") or "") or None,
                daily_budget=int(vision_cfg.get("daily_request_budget", 420)),
                media_resolution=str(vision_cfg.get("media_resolution", "high")),
                monitor_enhance_enabled=bool(vision_cfg.get("monitor_enhance_enabled", True)),
                monitor_enhance_mode=str(vision_cfg.get("monitor_enhance_mode", "auto")),
            )
        except ValueError as exc:
            print(f"[WARN] {exc}")
            print("[WARN] Running in LOCAL-ONLY mode (Audio cough/alarm + Pose tracking active; Gemini disabled).")

        tube_cfg = cfg.get("tube_guard", {})
        self.tube_guard: TubeGuard | None = None
        if tube_cfg.get("enabled", True):
            self.tube_guard = TubeGuard(
                hand_to_face_ratio=float(tube_cfg.get("hand_to_face_ratio", 1.15)),
                dwell_seconds=float(tube_cfg.get("dwell_seconds", 2.5)),
                alert_cooldown_sec=int(tube_cfg.get("alert_cooldown_sec", 120)),
            )

        audio_cfg = cfg.get("audio", {})
        self.audio_monitor: AudioMonitor | None = None
        if audio_cfg.get("enabled", True):
            self.audio_monitor = AudioMonitor(
                sample_rate=int(audio_cfg.get("sample_rate", 16000)),
                cough_score_threshold=float(audio_cfg.get("cough_score_threshold", 0.22)),
                cough_window_sec=int(audio_cfg.get("cough_window_sec", 120)),
                cough_min_hits=int(audio_cfg.get("cough_min_hits", 8)),
                cough_alert_cooldown_sec=int(audio_cfg.get("cough_alert_cooldown_sec", 180)),
                alarm_enabled=bool(audio_cfg.get("alarm_enabled", True)),
                alarm_score_threshold=float(audio_cfg.get("alarm_score_threshold", 0.25)),
                alarm_min_consecutive_sec=int(audio_cfg.get("alarm_min_consecutive_sec", 3)),
                alarm_alert_cooldown_sec=int(audio_cfg.get("alarm_alert_cooldown_sec", 180)),
            )

        self._audio_event_queue: asyncio.Queue[AudioEvent] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

        cam_cfg = cfg.get("camera", {})
        device_id = (os.getenv("QUBO_DEVICE_ID") or str(cam_cfg.get("device_id") or "")).strip()
        if not device_id:
            raise ValueError(
                "Camera device_id is missing. Set QUBO_DEVICE_ID in `.env` or `camera.device_id` in config.yaml "
                "(run `python scripts/test_stream.py --list-only` to discover your camera UUID)."
            )

        self.stream = QuboStreamManager(
            device_id=device_id,
            quality=str(cam_cfg.get("quality", "high")),
            video_fps=float(tube_cfg.get("pose_fps", 2.0)),
            audio_sample_rate=int(audio_cfg.get("sample_rate", 16000)),
            reconnect_delay_sec=int(cam_cfg.get("reconnect_delay_sec", 5)),
            on_audio_chunk=self._handle_audio_chunk,
        )

        # Vitals debounce, periodic summary, bed-presence standby, & live status heartbeat state
        self._vitals_breach_streak = 0
        self._last_vitals_alert_ts = 0.0
        self._last_vitals_poll_ts = 0.0
        self._last_vitals_summary_ts = 0.0
        self._patient_absent = False
        self._absence_candidate_streak = 0
        self._absence_confirm_due_ts = 0.0
        self._last_standby_motion_check_ts = 0.0
        self._standby_motion_since: float | None = None
        self._last_heartbeat_ts = 0.0
        self._last_audio_summary = "waiting..."
        self._last_pose_summary = "waiting..."
        self._stream_offline_alerted = False
        self._last_stream_offline_alert_ts = 0.0
        self._stop_event = asyncio.Event()

    def _handle_audio_chunk(self, pcm_float32) -> None:
        if self.audio_monitor is None or self._loop is None:
            return
        events, scores = self.audio_monitor.process_chunk(pcm_float32)
        if scores:
            top2 = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
            self._last_audio_summary = ", ".join(f"{k}={v:.2f}" for k, v in top2)
        for ev in events:
            self._loop.call_soon_threadsafe(self._audio_event_queue.put_nowait, ev)

    async def _send_and_log(
        self,
        *,
        alert_type: str,
        priority: str,
        title: str,
        message: str,
        tags: str,
        frame_bgr=None,
        meta: dict[str, Any] | None = None,
        channels: Sequence[str] | None = None,
    ) -> None:
        jpeg = bgr_to_jpeg_bytes(frame_bgr) if frame_bgr is not None else None
        self.store.log_alert(
            alert_type=alert_type,
            priority=priority,
            title=title,
            message=message,
            meta=meta,
        )
        print(f"[ALERT][{priority.upper()}] {title} — {message}")
        send_kwargs: dict[str, Any] = {
            "title": title,
            "message": message,
            "priority": priority,
            "tags": tags,
            "image_jpeg": jpeg,
        }
        if channels is not None:
            send_kwargs["channels"] = channels
        await self.notifier.send(**send_kwargs)

    async def _run_vitals_check(
        self, *, reason: str = "scheduled", now: float | None = None
    ) -> None:
        vitals_cfg = self.cfg.get("vitals", {})
        if not vitals_cfg.get("enabled", True) or self.vision is None:
            return

        latest = self.stream.get_latest_frame()
        if latest is None:
            return
        frame_ts, frame = latest
        ts_now = time.time() if now is None else now
        max_frame_age_sec = float(vitals_cfg.get("max_frame_age_sec", 30.0))
        if max_frame_age_sec > 0 and (ts_now - frame_ts) > max_frame_age_sec:
            print(
                f"[INFO] Skipping vitals read ({reason}): latest frame is stale "
                f"({int(ts_now - frame_ts)}s old)."
            )
            return

        vision_cfg = self.cfg.get("vision", {})
        enhance_enabled = bool(vision_cfg.get("monitor_enhance_enabled", True))
        enhance_mode = str(vision_cfg.get("monitor_enhance_mode", "auto"))
        temporal_n = int(vision_cfg.get("temporal_denoise_frames", 5))
        recent_frames = None
        if enhance_enabled and temporal_n > 1 and hasattr(self.stream, "get_recent_frames"):
            recent_frames = self.stream.get_recent_frames(count=temporal_n)

        read_fn = self.vision.read_vitals
        accepts_recent = "recent_frames" in inspect.signature(read_fn).parameters

        try:
            if accepts_recent:
                reading = await asyncio.to_thread(read_fn, frame, recent_frames=recent_frames)
            else:
                reading = await asyncio.to_thread(read_fn, frame)
        except Exception as exc:
            print(f"[WARN] Gemini vitals read failed ({reason}): {exc}")
            if reason == "absence_confirm":
                self._absence_candidate_streak = 0
                self._absence_confirm_due_ts = 0.0
            return

        if reading is None:
            if reason == "absence_confirm":
                self._absence_candidate_streak = 0
                self._absence_confirm_due_ts = 0.0
            return

        self.store.log_vitals(
            readable=reading.readable,
            hr=reading.hr,
            spo2=reading.spo2,
            bp_sys=reading.bp_sys,
            bp_dia=reading.bp_dia,
            notes=reading.notes,
        )
        used_enhance = getattr(self.vision, "_last_enhance_mode", None) or "off"
        banners_str = f" banners={reading.screen_status_banners}" if reading.screen_status_banners else ""
        print(
            f"[VITALS][{reason}] visible={reading.monitor_visible} readable={reading.readable} "
            f"waves={reading.waveforms_active} enhance={used_enhance} "
            f"HR={reading.hr}({reading.hr_raw_text}) SpO2={reading.spo2}({reading.spo2_raw_text}) "
            f"BP={reading.bp_sys}/{reading.bp_dia}({reading.bp_raw_text}){banners_str} "
            f"bed_visible={reading.bed_visible} on_bed={reading.patient_on_bed}({reading.bed_confidence}) "
            f"off_flat={reading.monitor_vitals_off_or_flat} "
            f"(quota {self.vision.quota.used_today}/{self.vision.quota.daily_budget}) {reading.notes}"
        )

        thresholds = vitals_cfg.get("thresholds", {})
        if await self._evaluate_bed_presence(
            reading, frame, thresholds=thresholds, ts_now=ts_now
        ):
            return

        breaches = evaluate_vitals_breaches(reading, thresholds)
        urgent_sent = False

        if breaches:
            self._vitals_breach_streak += 1
            needed = int(vitals_cfg.get("consecutive_breaches_to_alert", 1))
            cooldown = int(vitals_cfg.get("alert_cooldown_sec", 300))
            # Always alert immediately on a monitor alarm or once consecutive breaches threshold is met.
            should_alert = (reason == "monitor_alarm") or (
                self._vitals_breach_streak >= needed
                and (ts_now - self._last_vitals_alert_ts) >= cooldown
            )
            if should_alert:
                self._last_vitals_alert_ts = ts_now
                self._last_vitals_summary_ts = ts_now
                urgent_sent = True
                annotated = annotate_vitals_frame(
                    frame,
                    reading,
                    thresholds=thresholds,
                    breaches=breaches,
                    enhance_monitor_inset=enhance_enabled,
                    enhance_mode=enhance_mode,
                )
                await self._send_and_log(
                    alert_type="vitals",
                    priority="urgent",
                    title="Abnormal Vitals Detected",
                    message=format_vitals_summary(reading, breaches=breaches),
                    tags="rotating_light,heart",
                    frame_bgr=annotated,
                    meta=reading.model_dump(),
                )
        else:
            self._vitals_breach_streak = 0

        # Periodic vitals summary (default every 1 hour) with annotated photo showing Gemini's recognition
        summary_interval = int(vitals_cfg.get("summary_interval_sec", 3600))
        if (
            not urgent_sent
            and not breaches
            and summary_interval > 0
            and (self._last_vitals_summary_ts == 0.0 or (ts_now - self._last_vitals_summary_ts) >= summary_interval)
        ):
            self._last_vitals_summary_ts = ts_now
            annotated = annotate_vitals_frame(
                frame,
                reading,
                thresholds=thresholds,
                breaches=[],
                enhance_monitor_inset=enhance_enabled,
                enhance_mode=enhance_mode,
            )
            title = "Hourly Vitals Update" if summary_interval == 3600 else "Periodic Vitals Update"
            tags = "heart,white_check_mark" if reading.readable else "eyes,warning"
            await self._send_and_log(
                alert_type="vitals_summary",
                priority=str(vitals_cfg.get("summary_priority", "low")),
                title=title,
                message=format_vitals_summary(reading),
                tags=tags,
                frame_bgr=annotated,
                meta=reading.model_dump(),
            )

    async def _evaluate_bed_presence(
        self,
        reading,
        frame,
        *,
        thresholds: dict[str, Any],
        ts_now: float,
    ) -> bool:
        """Manage patient-absent standby transitions.

        Returns True when vitals/summary alerts should be suppressed for this reading
        (either standby is active or an absence confirmation re-check is pending).
        """
        bed_cfg = self.cfg.get("bed_presence", {})
        if not bed_cfg.get("enabled", True):
            return False

        patient_absent = bool(getattr(self, "_patient_absent", False))
        alert_priority = str(bed_cfg.get("alert_priority", "default"))

        if patient_absent:
            if is_patient_present_signal(reading):
                self._patient_absent = False
                self._absence_candidate_streak = 0
                self._absence_confirm_due_ts = 0.0
                self._standby_motion_since = None
                self._vitals_breach_streak = 0
                self._last_vitals_alert_ts = 0.0
                # Avoid sending a redundant low-priority hourly summary right alongside the return alert.
                self._last_vitals_summary_ts = ts_now

                if reading.bed_visible and reading.patient_on_bed is True:
                    msg = (
                        "Patient detected back on bed. Resuming vitals, coughing, and tube-pull monitoring."
                    )
                else:
                    msg = (
                        "Live vitals detected on monitor. Resuming vitals, coughing, and tube-pull monitoring."
                    )

                if has_live_vitals(reading):
                    vision_cfg = self.cfg.get("vision", {})
                    msg = f"{msg} | {format_vitals_summary(reading)}"
                    attach_frame = annotate_vitals_frame(
                        frame,
                        reading,
                        thresholds=thresholds,
                        enhance_monitor_inset=bool(vision_cfg.get("monitor_enhance_enabled", True)),
                        enhance_mode=str(vision_cfg.get("monitor_enhance_mode", "auto")),
                    )
                else:
                    if reading.notes:
                        msg = f"{msg} | Notes: {reading.notes}"
                    attach_frame = frame

                await self._send_and_log(
                    alert_type="patient_returned",
                    priority=alert_priority,
                    title="Patient Back on Bed — Monitoring Resumed",
                    message=msg,
                    tags="bed,white_check_mark",
                    frame_bgr=attach_frame,
                    meta=reading.model_dump(),
                )
                return False

            print("[INFO] Standby active (patient still absent); suppressing patient alerts.")
            return True

        require_high = bool(bed_cfg.get("require_high_confidence", True))
        if is_confident_patient_absent(reading, require_high_confidence=require_high):
            confirm_checks = max(1, int(bed_cfg.get("confirm_checks", 2)))
            confirm_delay_sec = max(5, int(bed_cfg.get("confirm_delay_sec", 45)))
            streak = int(getattr(self, "_absence_candidate_streak", 0)) + 1
            self._absence_candidate_streak = streak

            if streak >= confirm_checks:
                self._patient_absent = True
                self._absence_confirm_due_ts = 0.0
                self._standby_motion_since = None
                self._vitals_breach_streak = 0
                msg = (
                    "Patient is not on bed and monitor vitals are off/flat. "
                    "Pausing vitals, hourly summary, coughing, and tube-pull alerts until patient returns. "
                    "Camera stream alerts remain active."
                )
                if reading.notes:
                    msg = f"{msg} | Notes: {reading.notes}"
                await self._send_and_log(
                    alert_type="patient_absent",
                    priority=alert_priority,
                    title="Patient Not on Bed — Monitoring Paused",
                    message=msg,
                    tags="bed,pause_button",
                    frame_bgr=frame,
                    meta=reading.model_dump(),
                )
                return True

            self._absence_confirm_due_ts = ts_now + confirm_delay_sec
            print(
                f"[INFO] Bed appears empty and monitor vitals off/flat ({streak}/{confirm_checks}); "
                f"confirming in {confirm_delay_sec}s..."
            )
            return True

        # Fail safe: any uncertainty or presence resets candidate streak and keeps monitoring active.
        self._absence_candidate_streak = 0
        self._absence_confirm_due_ts = 0.0
        return False

    async def _maybe_check_return_on_motion(
        self, assessment, *, now: float | None = None
    ) -> bool:
        """While in standby, trigger an early Gemini bed-presence check on sustained bed motion/pose."""
        if not getattr(self, "_patient_absent", False):
            return False
        bed_cfg = self.cfg.get("bed_presence", {})
        if not bed_cfg.get("enabled", True):
            return False

        ts_now = time.time() if now is None else now
        cooldown = max(10, int(bed_cfg.get("return_motion_cooldown_sec", 60)))
        dwell_needed = float(bed_cfg.get("return_motion_dwell_sec", 2.0))
        tube_guard = getattr(self, "tube_guard", None)
        min_motion = getattr(tube_guard, "min_motion_ratio", 0.0025) if tube_guard is not None else 0.0025

        if assessment.camera_panned:
            self._standby_motion_since = None
            return False

        motion_active = assessment.patient_found or (assessment.localized_motion_ratio >= min_motion)
        if not motion_active:
            self._standby_motion_since = None
            return False

        since = getattr(self, "_standby_motion_since", None)
        if since is None:
            self._standby_motion_since = ts_now
            since = ts_now

        sustained = assessment.patient_found or ((ts_now - since) >= dwell_needed)
        last_check = float(getattr(self, "_last_standby_motion_check_ts", 0.0))
        if sustained and (ts_now - last_check) >= cooldown:
            self._standby_motion_since = None
            self._last_standby_motion_check_ts = ts_now
            self._last_vitals_poll_ts = ts_now
            print("[INFO] Bed motion/pose detected during standby; checking Gemini if patient returned...")
            await self._run_vitals_check(reason="standby_motion", now=ts_now)
            return True
        return False

    async def _audio_event_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                ev = await asyncio.wait_for(self._audio_event_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            if getattr(self, "_patient_absent", False):
                print(f"[INFO] Suppressing {ev.kind} audio alert while in standby (patient absent).")
                continue

            latest = self.stream.get_latest_frame()
            frame = latest[1] if latest else None

            summary = ev.summary
            if ev.needs_vlm_verification and self.vision is not None and self.audio_monitor is not None:
                pcm = self.audio_monitor.get_recent_pcm()
                try:
                    verdict = await asyncio.to_thread(
                        self.vision.verify_audio_clip, pcm, self.audio_monitor.sample_rate
                    )
                except Exception as exc:
                    print(f"[WARN] Gemini audio verification failed: {exc}")
                    verdict = None

                if verdict is not None:
                    if ev.kind == "cough" and not verdict.is_prolonged_coughing:
                        print(f"[INFO] Gemini cleared cough audio trigger: {verdict.summary}")
                        continue
                    if ev.kind == "monitor_alarm" and not verdict.is_monitor_alarm:
                        print(f"[INFO] Gemini cleared alarm audio trigger: {verdict.summary}")
                        continue
                    summary = f"{verdict.summary} (confidence: {verdict.confidence})"

            if ev.kind == "cough":
                await self._send_and_log(
                    alert_type="cough",
                    priority="high",
                    title="Prolonged Coughing Detected",
                    message=summary,
                    tags="warning,loud_sound",
                    frame_bgr=frame,
                    meta={"score": ev.score, "label": ev.matched_label},
                )
            elif ev.kind == "monitor_alarm":
                await self._send_and_log(
                    alert_type="monitor_alarm",
                    priority="urgent",
                    title="Patient Monitor Alarm Beep Heard",
                    message=summary,
                    tags="rotating_light,bell",
                    frame_bgr=frame,
                    meta={"score": ev.score, "label": ev.matched_label},
                )
                # Trigger an immediate Gemini vitals check alongside the alarm beep!
                await self._run_vitals_check(reason="monitor_alarm")

    async def _check_stream_health(self, *, now: float | None = None) -> float:
        """Watch stream freshness and send ntfy alerts when unavailable or hitting ERR_STM_003."""
        cam_cfg = self.cfg.get("camera", {})
        offline_limit_sec = int(cam_cfg.get("stream_offline_alert_min", 5)) * 60
        reminder_interval_sec = int(cam_cfg.get("stream_offline_reminder_min", 30)) * 60
        ts_now = time.time() if now is None else now
        gap = self.stream.seconds_since_last_frame()

        if gap >= offline_limit_sec:
            should_alert = (not self._stream_offline_alerted) or (
                reminder_interval_sec > 0
                and (ts_now - self._last_stream_offline_alert_ts) >= reminder_interval_sec
            )
            if should_alert:
                self._stream_offline_alerted = True
                self._last_stream_offline_alert_ts = ts_now
                mins = max(1, int(gap // 60))
                is_limit = bool(getattr(self.stream, "is_stream_limit_reached", lambda: False)())
                err_code, err_msg, _ = getattr(
                    self.stream, "get_last_error", lambda: (None, None, 0.0)
                )()

                if is_limit:
                    title = "Qubo Stream Limit Reached"
                    message = (
                        f"Camera stream has been unavailable for {mins} min "
                        "(ERR_STM_003: device stream limit reached). "
                        "Please clear the Qubo app from background if you are not actively using it "
                        "(or reboot the camera if the session is stuck). Auto-reconnecting..."
                    )
                    tags = "warning,iphone"
                    alert_type = "stream_limit"
                else:
                    title = "Qubo Camera Stream Unavailable"
                    message = (
                        f"Camera stream has been unavailable for {mins} min. "
                        "If the Qubo app is not being used, please clear it from background "
                        "(or check camera Wi-Fi/power). Auto-reconnecting..."
                    )
                    tags = "electric_plug"
                    alert_type = "stream_offline"

                await self._send_and_log(
                    alert_type=alert_type,
                    priority="default",
                    title=title,
                    message=message,
                    tags=tags,
                    meta={"gap_sec": round(gap, 1), "error_code": err_code, "error": err_msg},
                    channels=("ntfy",),
                )
        elif gap < 15 and self._stream_offline_alerted:
            self._stream_offline_alerted = False
            self._last_stream_offline_alert_ts = 0.0
            print("[INFO] Qubo camera stream recovered.")

        return gap

    async def _video_and_vitals_loop(self) -> None:
        tube_cfg = self.cfg.get("tube_guard", {})
        vitals_cfg = self.cfg.get("vitals", {})

        pose_interval = 1.0 / max(0.5, float(tube_cfg.get("pose_fps", 2.0)))
        vitals_interval = int(vitals_cfg.get("poll_interval_sec", 600))
        max_frame_age_sec = float(vitals_cfg.get("max_frame_age_sec", 30.0))
        last_seen_frame_ts = 0.0

        while not self._stop_event.is_set():
            now = time.time()

            # 1. Stream health watchdog (ntfy alert on prolonged outage or ERR_STM_003 stream limit)
            gap = await self._check_stream_health(now=now)

            latest = self.stream.get_latest_frame()
            if latest is not None:
                frame_ts, frame = latest
                # 2. Local pan/tilt-proof Hand-to-Tube Pose Tracking (or standby return-motion check)
                if self.tube_guard is not None and frame_ts > last_seen_frame_ts:
                    last_seen_frame_ts = frame_ts
                    assessment = await asyncio.to_thread(self.tube_guard.process_frame, frame)
                    self._last_pose_summary = assessment.debug_note
                    if self._patient_absent:
                        await self._maybe_check_return_on_motion(assessment, now=now)
                    elif assessment.should_verify_with_vlm:
                        print(
                            f"[INFO] Local trigger ({assessment.trigger_reason or assessment.debug_note}); "
                            "verifying 3-frame burst with Gemini..."
                        )
                        burst = self.stream.get_recent_frames(
                            count=int(tube_cfg.get("verify_frames", 3))
                        )
                        if self.vision is not None:
                            try:
                                verdict = await asyncio.to_thread(
                                    self.vision.verify_tube_pull, burst
                                )
                            except Exception as exc:
                                print(f"[WARN] Gemini tube verification failed: {exc}")
                                verdict = None

                            if verdict and verdict.is_pulling_tube and not verdict.caregiver_assisting:
                                await self._send_and_log(
                                    alert_type="tube_pull",
                                    priority="urgent",
                                    title="Hand Near Tubes / Face Detected",
                                    message=f"{verdict.summary} (confidence: {verdict.confidence})",
                                    tags="rotating_light,raised_hand",
                                    frame_bgr=frame,
                                    meta=verdict.model_dump(),
                                )
                            elif verdict:
                                print(
                                    f"[INFO] Gemini cleared pose trigger: pulling={verdict.is_pulling_tube}, "
                                    f"caregiver={verdict.caregiver_assisting} — {verdict.summary}"
                                )
                        else:
                            # Local-only fallback if Gemini key isn't set
                            await self._send_and_log(
                                alert_type="tube_pull_local",
                                priority="high",
                                title="Hand Near Face Detected (Local Pose)",
                                message=f"Hand stayed near face ({assessment.debug_note}).",
                                tags="raised_hand",
                                frame_bgr=frame,
                            )

                # 3a. Pending bed-absence confirmation check (short delay after first empty-bed reading)
                if (
                    self._absence_confirm_due_ts > 0.0
                    and now >= self._absence_confirm_due_ts
                    and (max_frame_age_sec <= 0 or (now - frame_ts) <= max_frame_age_sec)
                ):
                    self._absence_confirm_due_ts = 0.0
                    self._last_vitals_poll_ts = now
                    await self._run_vitals_check(reason="absence_confirm", now=now)
                # 3b. Scheduled Vitals & Bed-Presence Check (every 10 min by default to stay inside Gemini free tier)
                # Skip when the latest frame is stale so offline stalls never waste Gemini quota.
                elif (now - self._last_vitals_poll_ts) >= vitals_interval and (
                    max_frame_age_sec <= 0 or (now - frame_ts) <= max_frame_age_sec
                ):
                    self._last_vitals_poll_ts = now
                    await self._run_vitals_check(reason="scheduled", now=now)

            # 4. Periodic 30-second health heartbeat so you can see live stream/audio/pose status
            if (now - self._last_heartbeat_ts) >= 30.0:
                self._last_heartbeat_ts = now
                quota_str = (
                    f"{self.vision.quota.used_today}/{self.vision.quota.daily_budget}"
                    if self.vision
                    else "disabled"
                )
                err_code, _, _ = getattr(
                    self.stream, "get_last_error", lambda: (None, None, 0.0)
                )()
                if latest is not None and gap < 10:
                    stream_state = f"OK (age={gap:.1f}s)"
                elif err_code:
                    stream_state = f"waiting ({gap:.0f}s; {err_code})"
                else:
                    stream_state = f"waiting ({gap:.0f}s)"
                mode_str = (
                    "STANDBY(patient absent)"
                    if self._patient_absent
                    else ("confirming_absent" if self._absence_confirm_due_ts > 0.0 else "active")
                )
                print(
                    f"[STATUS] mode={mode_str} | stream={stream_state} | audio=[{self._last_audio_summary}] "
                    f"| pose=[{self._last_pose_summary}] | gemini={quota_str}",
                    flush=True,
                )

            await asyncio.sleep(pose_interval)

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        print("[INFO] Starting Qubo Home ICU Backup Monitor...")
        print("[INFO] Reminder: This is a secondary backup tool only. Press Ctrl+C to stop.")
        self.stream.start()
        try:
            await asyncio.gather(
                self._audio_event_loop(),
                self._video_and_vitals_loop(),
            )
        finally:
            self.stream.stop()
            if self.tube_guard:
                self.tube_guard.close()
            if self.audio_monitor:
                self.audio_monitor.close()

    def request_stop(self) -> None:
        self._stop_event.set()


async def run_test_alert(cfg: dict[str, Any]) -> int:
    notif_cfg = cfg.get("notifications", {})
    notifier = AlertNotifier(
        ntfy_enabled=bool(notif_cfg.get("ntfy_enabled", True)),
        whatsapp_enabled=bool(notif_cfg.get("whatsapp_enabled", True)),
        macos_desktop_enabled=bool(notif_cfg.get("macos_desktop_enabled", True)),
    )
    sample_frame_path = PROJECT_ROOT / "captures" / "test_frame.jpg"
    jpeg = sample_frame_path.read_bytes() if sample_frame_path.exists() else None
    results = await notifier.send(
        title="Qubo ICU Monitor — Test Alert",
        message="Test notification from your Home ICU Backup Monitor. Alerts are connected!",
        priority="high",
        tags="white_check_mark",
        image_jpeg=jpeg,
    )
    print(f"[INFO] Test alert delivery results: {results}")
    return 0


async def run_ask_once(cfg: dict[str, Any], question: str) -> int:
    import cv2

    vision = GeminiVisionAnalyzer(
        model=str((cfg.get("vision") or {}).get("model", "gemini-3.5-flash-lite")),
    )
    # Grab a fresh frame using the existing Phase 1 test_stream capture helper
    from scripts.test_stream import capture_from_rtsps

    cam_cfg = cfg.get("camera", {})
    device_id = (os.getenv("QUBO_DEVICE_ID") or str(cam_cfg.get("device_id") or "")).strip()
    if not device_id:
        print("[ERROR] Camera device_id is missing. Set QUBO_DEVICE_ID in `.env` or `camera.device_id` in config.yaml.")
        return 1
    try:
        client = build_authenticated_client()
    except SessionNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1

    frame_path = PROJECT_ROOT / "captures" / "ask_frame.jpg"
    clip_path = PROJECT_ROOT / "captures" / "ask_clip.mp4"
    async with client:
        devices = await client.get_all_devices()
        target = next((d for d in devices if d.device_id == device_id), None)
        if target is None:
            print(f"[ERROR] Camera {device_id} not found.")
            return 1
        stream_url = await target.start_stream(quality=str(cam_cfg.get("quality", "high")))
        try:
            capture_from_rtsps(str(stream_url), clip_path, frame_path, duration_sec=4, timeout_sec=25)
        finally:
            try:
                await target.stop_stream(quality=str(cam_cfg.get("quality", "high")))
            except Exception:
                pass

    frame = cv2.imread(str(frame_path))
    answer = vision.ask_about_frame(frame, question)
    print(f"\n[AI Answer]\n{answer}\n")
    return 0


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Qubo Smart Cam 360 — Home ICU Backup Monitor")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Log alerts locally without sending")
    parser.add_argument("--test-alert", action="store_true", help="Send a test alert to configured channels")
    parser.add_argument("--ask", type=str, default=None, help="Capture a fresh snapshot and ask Gemini a question")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.test_alert:
        sys.exit(asyncio.run(run_test_alert(cfg)))

    if args.ask:
        sys.exit(asyncio.run(run_ask_once(cfg, args.ask)))

    agent = ICUBackupAgent(cfg, dry_run=args.dry_run)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, agent.request_stop)
        except NotImplementedError:
            pass

    try:
        loop.run_until_complete(agent.run())
    except KeyboardInterrupt:
        agent.request_stop()
    finally:
        loop.close()


if __name__ == "__main__":
    main()
