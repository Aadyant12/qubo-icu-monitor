"""Unit and smoke tests for Qubo Home ICU Backup Monitor (Phase 1 & Phase 2)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from scripts.test_stream import parse_ffprobe_summary
from src.audio_monitor import AudioMonitor
from src.gemini_vision import (
    DailyQuotaTracker,
    GeminiVisionAnalyzer,
    VitalsReading,
    annotate_vitals_frame,
    are_monitor_vitals_off_or_flat,
    bgr_to_jpeg_bytes,
    evaluate_vitals_breaches,
    format_vitals_summary,
    is_confident_patient_absent,
    is_patient_present_signal,
    sanitize_vitals_reading,
)
from src.monitor_enhance import (
    MonitorBoxTracker,
    classify_monitor_lighting,
    denoise_frames_temporal,
    enhance_monitor_crop,
)
from src.notifier import AlertNotifier, parse_whatsapp_recipients
from src.session import SessionNotFoundError, load_session_dict
from src.storage import MonitorStore
from src.tube_guard import (
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_SHOULDER,
    LEFT_WRIST,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    evaluate_landmarks,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class FakeLandmark:
    x: float
    y: float
    visibility: float = 0.95


def _make_pose(overrides: dict[int, tuple[float, float]]) -> list[FakeLandmark]:
    pts = [FakeLandmark(0.5, 0.5, 0.1) for _ in range(33)]
    for idx, (x, y) in overrides.items():
        pts[idx] = FakeLandmark(x, y, 0.95)
    return pts


def test_config_yaml_loads_expected_sections() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert "device_id" in cfg["camera"]
    assert cfg["vitals"]["thresholds"]["spo2_min"] == 87
    assert cfg["vitals"]["summary_interval_sec"] == 3600
    assert cfg["vitals"]["consecutive_breaches_to_alert"] == 1
    assert cfg["bed_presence"]["enabled"] is True
    assert cfg["bed_presence"]["confirm_checks"] == 2
    assert cfg["audio"]["alarm_enabled"] is False
    assert cfg["tube_guard"]["hand_to_face_ratio"] == 1.15
    assert cfg["notifications"]["ntfy_enabled"] is True
    assert cfg["notifications"]["whatsapp_enabled"] is True


def test_load_session_missing_and_valid(tmp_path: Path) -> None:
    with pytest.raises(SessionNotFoundError, match="No Qubo session found"):
        load_session_dict(tmp_path / "missing.json")

    session_file = tmp_path / "session.json"
    session_file.write_text(
        json.dumps({"accessToken": "tok123", "refreshToken": "ref456", "uuid": "u-1"}),
        encoding="utf-8",
    )
    loaded = load_session_dict(session_file)
    assert loaded["accessToken"] == "tok123"


def test_parse_ffprobe_summary_video_and_audio() -> None:
    sample = {
        "streams": [
            {"codec_type": "video", "codec_name": "hevc", "width": 1920, "height": 1080, "avg_frame_rate": "15/1"},
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "16000", "channels": 1},
        ],
        "format": {"duration": "10.04"},
    }
    summary = parse_ffprobe_summary(sample)
    assert summary["video"]["width"] == 1920
    assert summary["audio"]["sample_rate"] == "16000"


def test_evaluate_vitals_breaches_and_unreadable() -> None:
    thresholds = {
        "hr_min": 55,
        "hr_max": 115,
        "spo2_min": 92,
        "bp_sys_min": 90,
        "bp_sys_max": 160,
        "bp_dia_min": 55,
        "bp_dia_max": 100,
    }
    # Unreadable night-glare frame must NEVER alert
    glare = VitalsReading(monitor_visible=True, readable=False, hr=40, spo2=80, notes="IR glare")
    assert evaluate_vitals_breaches(glare, thresholds) == []

    normal = VitalsReading(monitor_visible=True, readable=True, hr=78, spo2=97, bp_sys=125, bp_dia=78)
    assert evaluate_vitals_breaches(normal, thresholds) == []

    abnormal = VitalsReading(monitor_visible=True, readable=True, hr=128, spo2=89, bp_sys=172, bp_dia=85)
    breaches = evaluate_vitals_breaches(abnormal, thresholds)
    assert len(breaches) == 3
    assert any("Low SpO2" in b for b in breaches)
    assert any("High HR" in b for b in breaches)
    assert any("High BP Sys" in b for b in breaches)


def test_daily_quota_tracker() -> None:
    q = DailyQuotaTracker(daily_budget=2)
    assert q.can_spend() is True
    q.record()
    q.record()
    assert q.used_today == 2
    assert q.can_spend() is False


def test_tube_guard_distinguishes_standing_caregiver_and_reclining_patient() -> None:
    # Upright standing caregiver on right (vertical torso) with hands near their own face (e.g. holding phone)
    caregiver = _make_pose(
        {
            NOSE: (0.72, 0.30),
            MOUTH_LEFT: (0.71, 0.32),
            MOUTH_RIGHT: (0.73, 0.32),
            LEFT_SHOULDER: (0.68, 0.38),
            RIGHT_SHOULDER: (0.76, 0.38),
            LEFT_HIP: (0.69, 0.62),
            RIGHT_HIP: (0.75, 0.62),
            LEFT_WRIST: (0.71, 0.31),
            RIGHT_WRIST: (0.74, 0.45),
            LEFT_INDEX: (0.71, 0.30),
            RIGHT_INDEX: (0.74, 0.46),
        }
    )

    # Reclining patient on left (angled/horizontal torso) — hand resting far away
    patient_resting = _make_pose(
        {
            NOSE: (0.26, 0.32),
            MOUTH_LEFT: (0.25, 0.34),
            MOUTH_RIGHT: (0.27, 0.34),
            LEFT_SHOULDER: (0.32, 0.37),
            RIGHT_SHOULDER: (0.22, 0.39),
            LEFT_HIP: (0.44, 0.48),
            RIGHT_HIP: (0.36, 0.50),
            LEFT_WRIST: (0.46, 0.38),
            RIGHT_WRIST: (0.14, 0.46),
            LEFT_INDEX: (0.48, 0.38),
            RIGHT_INDEX: (0.12, 0.47),
        }
    )

    found, near, ratio, caregiver_boxes, _ = evaluate_landmarks([caregiver, patient_resting])
    assert found is True
    assert len(caregiver_boxes) == 1
    assert near is False
    assert ratio is not None and ratio > 1.15

    # Now patient lifts left hand right next to her nose/tubes!
    patient_reaching = _make_pose(
        {
            NOSE: (0.26, 0.32),
            MOUTH_LEFT: (0.25, 0.34),
            MOUTH_RIGHT: (0.27, 0.34),
            LEFT_SHOULDER: (0.32, 0.37),
            RIGHT_SHOULDER: (0.22, 0.39),
            LEFT_HIP: (0.44, 0.48),
            RIGHT_HIP: (0.36, 0.50),
            LEFT_WRIST: (0.28, 0.34),
            RIGHT_WRIST: (0.14, 0.46),
            LEFT_INDEX: (0.27, 0.33),
            RIGHT_INDEX: (0.12, 0.47),
        }
    )
    found2, near2, ratio2, caregiver_boxes2, _ = evaluate_landmarks([caregiver, patient_reaching])
    assert found2 is True
    assert len(caregiver_boxes2) == 1
    assert near2 is True
    assert ratio2 is not None and ratio2 < 0.5


def test_masked_motion_ignores_pan_and_caregiver_but_catches_patient_arm() -> None:
    import numpy as np
    from src.tube_guard import compute_masked_motion

    base = np.full((270, 480), 80, dtype=np.uint8)

    # 1. Global camera pan / light switch (>25% changed) -> flagged as panned
    panned_frame = np.full((270, 480), 180, dtype=np.uint8)
    ratio, panned = compute_masked_motion(base, panned_frame, [])
    assert panned is True and ratio > 0.9

    # 2. Movement strictly inside caregiver bbox on right -> masked out to 0
    caregiver_moved = base.copy()
    caregiver_moved[60:200, 320:420] = 200
    ratio2, panned2 = compute_masked_motion(base, caregiver_moved, [(0.62, 0.15, 0.92, 0.85)])
    assert panned2 is False and ratio2 == 0.0

    # 3. Localized arm movement on bed (left side) outside caregiver bbox -> detected!
    arm_moved = base.copy()
    arm_moved[80:130, 100:155] = 200
    ratio3, panned3 = compute_masked_motion(base, arm_moved, [(0.62, 0.15, 0.92, 0.85)])
    assert panned3 is False and 0.005 < ratio3 < 0.05


def test_audio_monitor_rolling_cough_and_alarm_streak() -> None:
    # Exercise AudioMonitor.evaluate_scores without needing the TFLite binary loaded.
    mon = AudioMonitor.__new__(AudioMonitor)
    mon.cough_score_threshold = 0.22
    mon.cough_window_sec = 60
    mon.cough_min_hits = 3
    mon.cough_alert_cooldown_sec = 180
    mon.alarm_score_threshold = 0.25
    mon.alarm_min_consecutive_sec = 2
    mon.alarm_alert_cooldown_sec = 180
    from collections import deque

    mon._cough_hits = deque()
    mon._last_cough_alert = 0.0
    mon._alarm_streak = 0
    mon._last_alarm_alert = 0.0

    assert mon.evaluate_scores({"Cough": 0.45}, now=1000.0) == []
    assert mon.evaluate_scores({"Cough": 0.30}, now=1005.0) == []
    events = mon.evaluate_scores({"Throat clearing": 0.35}, now=1010.0)
    assert len(events) == 1 and events[0].kind == "cough"
    # Cooldown prevents immediate re-alert
    assert mon.evaluate_scores({"Cough": 0.80}, now=1012.0) == []

    # Monitor alarm requires 2 consecutive seconds
    assert mon.evaluate_scores({"Beep, bleep": 0.50}, now=2000.0) == []
    alarm_events = mon.evaluate_scores({"Alarm": 0.60}, now=2001.0)
    assert len(alarm_events) == 1 and alarm_events[0].kind == "monitor_alarm"

    # Disabling monitor alarm suppresses alarm events without affecting cough detection
    mon.alarm_enabled = False
    assert mon.evaluate_scores({"Beep, bleep": 0.90}, now=3000.0) == []
    assert mon.evaluate_scores({"Alarm": 0.95}, now=3001.0) == []
    assert mon.evaluate_scores({"Alarm": 0.95}, now=3002.0) == []
    assert mon._alarm_streak == 0


def test_whatsapp_parsing_and_dry_run_notifier(tmp_path: Path) -> None:
    recs = parse_whatsapp_recipients("+919876543210:abc123, +15551234567:xyz789 , invalid")
    assert len(recs) == 2
    assert recs[0].phone == "+919876543210"
    assert recs[1].apikey == "xyz789"

    notifier = AlertNotifier(dry_run=True)
    res = asyncio.run(notifier.send(title="Test", message="Hello", priority="high"))
    assert res == {"dry_run": "ok"}

    store = MonitorStore(db_path=tmp_path / "test.db")
    store.log_vitals(readable=True, hr=75, spo2=98, bp_sys=122, bp_dia=76)
    rows = store.recent_vitals(limit=5)
    assert len(rows) == 1 and rows[0]["hr"] == 75


def test_numpy_termux_audio_detector_beep_and_silence() -> None:
    import numpy as np
    from src.audio_monitor import AudioMonitor, analyze_chunk_numpy

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)

    # 1. Near silence
    quiet = np.random.default_rng(0).normal(0, 0.001, sr).astype(np.float32)
    q_scores = analyze_chunk_numpy(quiet, sr)
    assert "Silence" in q_scores

    # 2. 2.5 kHz medical monitor beep
    beep = (0.15 * np.sin(2.0 * np.pi * 2500.0 * t)).astype(np.float32)
    b_scores = analyze_chunk_numpy(beep, sr)
    assert b_scores.get("Beep, bleep", 0.0) >= 0.3

    # 3. AudioMonitor in numpy mode marks alerts as needing Gemini verification
    mon = AudioMonitor(backend="numpy", alarm_min_consecutive_sec=2)
    ev1, _ = mon.process_chunk(beep, now=100.0)
    ev2, _ = mon.process_chunk(beep, now=101.0)
    assert ev1 == []
    assert len(ev2) == 1 and ev2[0].kind == "monitor_alarm" and ev2[0].needs_vlm_verification is True
    assert mon.get_recent_pcm().size == 2 * sr


def test_tube_guard_motion_only_termux_mode() -> None:
    import numpy as np
    from src.tube_guard import TubeGuard

    guard = TubeGuard(use_pose=False, dwell_seconds=1.0, alert_cooldown_sec=60)
    base = np.full((270, 480, 3), 80, dtype=np.uint8)
    moved = base.copy()
    moved[80:140, 100:160] = 200

    a0 = guard.process_frame(base, now=100.0)
    assert a0.should_verify_with_vlm is False
    a1 = guard.process_frame(moved, now=100.5)
    assert a1.should_verify_with_vlm is False
    a2 = guard.process_frame(base, now=101.6)
    assert a2.should_verify_with_vlm is True
    guard.close()


def test_annotate_vitals_frame_and_summary() -> None:
    import numpy as np

    frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    original_copy = frame.copy()

    reading = VitalsReading(
        monitor_visible=True,
        readable=True,
        hr=82,
        spo2=97,
        bp_sys=124,
        bp_dia=78,
        monitor_box=[180, 120, 420, 380],
        hr_box=[210, 150, 260, 230],
        spo2_box=[270, 150, 320, 230],
        bp_box=[330, 150, 390, 280],
        notes="clear daytime view",
    )
    summary = format_vitals_summary(reading)
    assert "HR: 82 bpm" in summary and "SpO2: 97%" in summary and "BP: 124/78 mmHg" in summary

    annotated = annotate_vitals_frame(frame, reading, breaches=[])
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, original_copy)  # original frame is not mutated
    assert not np.array_equal(annotated, frame)  # overlays, boxes, and zoom inset drawn
    jpeg = bgr_to_jpeg_bytes(annotated)
    assert len(jpeg) > 1000

    # Also verify unreadable frame with no boxes works cleanly
    unreadable = VitalsReading(monitor_visible=True, readable=False, notes="night vision glare")
    unreadable_summary = format_vitals_summary(unreadable)
    assert "unreadable" in unreadable_summary.lower() and "night vision glare" in unreadable_summary
    annotated_unreadable = annotate_vitals_frame(frame, unreadable)
    assert annotated_unreadable.shape == frame.shape


def test_vitals_hourly_summary_and_guaranteed_breach_alert(tmp_path: Path) -> None:
    import numpy as np
    from src.main import ICUBackupAgent

    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    sent_alerts: list[dict] = []

    class FakeNotifier:
        async def send(self, **kwargs):
            sent_alerts.append(kwargs)
            return {"fake": "ok"}

    class FakeStream:
        def __init__(self) -> None:
            self.frame_ts = 1000.0

        def get_latest_frame(self):
            return (self.frame_ts, frame)

    class FakeVision:
        def __init__(self, readings: list[VitalsReading]) -> None:
            self._readings = list(readings)
            self.quota = DailyQuotaTracker(daily_budget=220)

        def read_vitals(self, _frame):
            self.quota.record()
            return self._readings.pop(0)

    normal = VitalsReading(
        monitor_visible=True,
        readable=True,
        hr=76,
        spo2=98,
        bp_sys=120,
        bp_dia=78,
        monitor_box=[200, 100, 450, 360],
        hr_box=[220, 120, 270, 200],
        spo2_box=[280, 120, 330, 200],
        bp_box=[340, 120, 410, 260],
    )
    breached = VitalsReading(
        monitor_visible=True,
        readable=True,
        hr=132,
        spo2=88,
        bp_sys=122,
        bp_dia=80,
        monitor_box=[200, 100, 450, 360],
        hr_box=[220, 120, 270, 200],
        spo2_box=[280, 120, 330, 200],
    )

    agent = ICUBackupAgent.__new__(ICUBackupAgent)
    agent.cfg = {
        "vitals": {
            "enabled": True,
            "summary_interval_sec": 3600,
            "summary_priority": "low",
            "consecutive_breaches_to_alert": 1,
            "alert_cooldown_sec": 300,
            "thresholds": {
                "hr_min": 55,
                "hr_max": 115,
                "spo2_min": 92,
                "bp_sys_min": 90,
                "bp_sys_max": 160,
                "bp_dia_min": 55,
                "bp_dia_max": 100,
            },
        }
    }
    agent.store = MonitorStore(db_path=tmp_path / "vitals_test.db")
    agent.notifier = FakeNotifier()
    agent.stream = FakeStream()
    agent.vision = FakeVision([normal, normal, breached, normal, normal])
    agent._vitals_breach_streak = 0
    agent._last_vitals_alert_ts = 0.0
    agent._last_vitals_summary_ts = 0.0

    async def scenario() -> None:
        # 1. Startup check (t=1000) -> sends initial hourly summary with annotated image
        agent.stream.frame_ts = 999.0
        await agent._run_vitals_check(reason="scheduled", now=1000.0)
        assert len(sent_alerts) == 1
        assert sent_alerts[0]["title"] == "Hourly Vitals Update"
        assert sent_alerts[0]["priority"] == "low"
        assert sent_alerts[0]["image_jpeg"] is not None

        # 2. 10 min later (t=1600) -> normal vitals, no summary yet
        agent.stream.frame_ts = 1599.0
        await agent._run_vitals_check(reason="scheduled", now=1600.0)
        assert len(sent_alerts) == 1

        # 3. 20 min later (t=2200) -> threshold breach MUST immediately send urgent alert (no double summary)
        agent.stream.frame_ts = 2199.0
        await agent._run_vitals_check(reason="scheduled", now=2200.0)
        assert len(sent_alerts) == 2
        assert sent_alerts[1]["title"] == "Abnormal Vitals Detected"
        assert sent_alerts[1]["priority"] == "urgent"
        assert "High HR" in sent_alerts[1]["message"] and "Low SpO2" in sent_alerts[1]["message"]
        assert sent_alerts[1]["image_jpeg"] is not None

        # 4. 30 min after breach (t=4000) -> normal, still within 1 hour of last vitals notification
        agent.stream.frame_ts = 3999.0
        await agent._run_vitals_check(reason="scheduled", now=4000.0)
        assert len(sent_alerts) == 2

        # 5. 1 hour after breach (t=5800) -> sends next hourly vitals summary with annotated image
        agent.stream.frame_ts = 5799.0
        await agent._run_vitals_check(reason="scheduled", now=5800.0)
        assert len(sent_alerts) == 3
        assert sent_alerts[2]["title"] == "Hourly Vitals Update"
        assert sent_alerts[2]["priority"] == "low"
        assert sent_alerts[2]["image_jpeg"] is not None

    asyncio.run(scenario())


def test_vitals_check_skips_stale_frame(tmp_path: Path) -> None:
    import numpy as np
    from src.main import ICUBackupAgent

    frame = np.full((360, 640, 3), 25, dtype=np.uint8)
    calls = 0

    class FakeStream:
        def get_latest_frame(self):
            return (1000.0, frame)

    class FakeVision:
        def __init__(self) -> None:
            self.quota = DailyQuotaTracker(daily_budget=220)

        def read_vitals(self, _frame):
            nonlocal calls
            calls += 1
            self.quota.record()
            return VitalsReading(monitor_visible=True, readable=True, hr=75, spo2=98)

    agent = ICUBackupAgent.__new__(ICUBackupAgent)
    agent.cfg = {"vitals": {"enabled": True, "max_frame_age_sec": 30}}
    agent.store = MonitorStore(db_path=tmp_path / "stale_vitals.db")
    agent.notifier = AlertNotifier(dry_run=True)
    agent.stream = FakeStream()
    agent.vision = FakeVision()
    agent._vitals_breach_streak = 0
    agent._last_vitals_alert_ts = 0.0
    agent._last_vitals_summary_ts = 0.0

    # Frame is 120s old (> 30s) -> must be skipped without calling Gemini
    asyncio.run(agent._run_vitals_check(reason="scheduled", now=1120.0))
    assert calls == 0
    assert agent.vision.quota.used_today == 0


def test_stream_manager_detects_err_stm_003_and_watchdog_notifies_via_ntfy(tmp_path: Path) -> None:
    from src.main import ICUBackupAgent
    from src.stream_manager import QuboStreamManager

    mgr = QuboStreamManager(device_id="dev-123")
    assert mgr.is_stream_limit_reached() is False

    mgr._inspect_stderr_line(
        "qubopy",
        "Stream mint failed (Qubo API error (HTTP 400: ERR_STM_003 - Device stream limit reached) on POST ...); retrying in 30s...",
        now=500.0,
    )
    assert mgr.is_stream_limit_reached() is True
    code, msg, ts = mgr.get_last_error()
    assert code == "ERR_STM_003"
    assert "Device stream limit reached" in (msg or "")
    assert ts == 500.0

    # Now verify ICUBackupAgent._check_stream_health dispatches ntfy-only alerts & reminders
    sent_alerts: list[dict] = []

    class FakeNotifier:
        async def send(self, **kwargs):
            sent_alerts.append(kwargs)
            return {"ntfy": "ok"}

    class FakeStream:
        def __init__(self) -> None:
            self.gap = 60.0
            self.limit_reached = True

        def seconds_since_last_frame(self) -> float:
            return self.gap

        def is_stream_limit_reached(self) -> bool:
            return self.limit_reached

        def get_last_error(self):
            return ("ERR_STM_003", "Device stream limit reached", 500.0) if self.limit_reached else (None, None, 0.0)

    agent = ICUBackupAgent.__new__(ICUBackupAgent)
    agent.cfg = {
        "camera": {
            "stream_offline_alert_min": 5,
            "stream_offline_reminder_min": 30,
        }
    }
    agent.store = MonitorStore(db_path=tmp_path / "watchdog.db")
    agent.notifier = FakeNotifier()
    agent.stream = FakeStream()
    agent._stream_offline_alerted = False
    agent._last_stream_offline_alert_ts = 0.0

    async def scenario() -> None:
        # 1. Under 5 min -> no alert
        await agent._check_stream_health(now=1000.0)
        assert len(sent_alerts) == 0

        # 2. At 5 min with ERR_STM_003 -> ntfy-only alert asking to clear Qubo app from background
        agent.stream.gap = 305.0
        await agent._check_stream_health(now=1300.0)
        assert len(sent_alerts) == 1
        assert sent_alerts[0]["channels"] == ("ntfy",)
        assert "ERR_STM_003" in sent_alerts[0]["message"]
        assert "background" in sent_alerts[0]["message"].lower()

        # 3. 10 min later -> still within 30-min reminder window, no duplicate
        agent.stream.gap = 905.0
        await agent._check_stream_health(now=1900.0)
        assert len(sent_alerts) == 1

        # 4. 30 min after first alert -> reminder fires via ntfy
        agent.stream.gap = 2105.0
        await agent._check_stream_health(now=3100.0)
        assert len(sent_alerts) == 2
        assert sent_alerts[1]["channels"] == ("ntfy",)

        # 5. Stream recovers -> alert state resets
        agent.stream.gap = 1.0
        agent.stream.limit_reached = False
        await agent._check_stream_health(now=3120.0)
        assert agent._stream_offline_alerted is False

        # 6. Generic outage without ERR_STM_003 -> still alerts via ntfy asking to clear app from background
        agent.stream.gap = 310.0
        await agent._check_stream_health(now=3500.0)
        assert len(sent_alerts) == 3
        assert sent_alerts[2]["channels"] == ("ntfy",)
        assert "background" in sent_alerts[2]["message"].lower()

    asyncio.run(scenario())


def test_notifier_channels_filter_only_invokes_selected_channel(monkeypatch) -> None:
    called: list[str] = []

    notifier = AlertNotifier(
        ntfy_enabled=True,
        whatsapp_enabled=True,
        macos_desktop_enabled=True,
        ntfy_topic="test-topic",
        whatsapp_recipients=parse_whatsapp_recipients("+15551234567:abc"),
        dry_run=False,
    )

    async def fake_ntfy(**_kwargs) -> str:
        called.append("ntfy")
        return "ok"

    async def fake_wa(**_kwargs) -> str:
        called.append("whatsapp")
        return "sent:1"

    def fake_macos(*_args) -> str:
        called.append("macos")
        return "ok"

    monkeypatch.setattr(notifier, "_send_ntfy", fake_ntfy)
    monkeypatch.setattr(notifier, "_send_whatsapp_all", fake_wa)
    monkeypatch.setattr(notifier, "_send_macos", fake_macos)

    res = asyncio.run(
        notifier.send(title="Stream Limit", message="Clear app", priority="default", channels=("ntfy",))
    )
    assert res == {"ntfy": "ok"}
    assert called == ["ntfy"]


def test_qubopy_stop_stream_patched_to_v1() -> None:
    import qubopy.client
    import qubopy.const
    from src.session import patch_qubopy_stop_stream

    patch_qubopy_stop_stream()
    assert "/stream-manager/api/v1/" in qubopy.const.PATH_STOP_STREAM
    assert qubopy.client.PATH_STOP_STREAM == qubopy.const.PATH_START_STREAM


def test_bed_presence_predicates_fail_safe() -> None:
    empty_and_off = VitalsReading(
        monitor_visible=True,
        readable=False,
        bed_visible=True,
        patient_on_bed=False,
        bed_confidence="high",
        monitor_vitals_off_or_flat=True,
    )
    assert are_monitor_vitals_off_or_flat(empty_and_off) is True
    assert is_confident_patient_absent(empty_and_off) is True
    assert is_patient_present_signal(empty_and_off) is False

    # Must fail safe if monitor is NOT confirmed off/flat (e.g. IR glare or live waveforms)
    empty_but_glare = empty_and_off.model_copy(update={"monitor_vitals_off_or_flat": False})
    assert is_confident_patient_absent(empty_but_glare) is False

    # Must fail safe if live positive vitals contradict monitor_vitals_off_or_flat
    contradictory_live = empty_and_off.model_copy(update={"readable": True, "hr": 74})
    assert are_monitor_vitals_off_or_flat(contradictory_live) is False
    assert is_confident_patient_absent(contradictory_live) is False
    assert is_patient_present_signal(contradictory_live) is True

    # Must fail safe if confidence is not high or bed is not visible
    low_conf = empty_and_off.model_copy(update={"bed_confidence": "medium"})
    assert is_confident_patient_absent(low_conf, require_high_confidence=True) is False
    not_visible = empty_and_off.model_copy(update={"bed_visible": False})
    assert is_confident_patient_absent(not_visible) is False

    # Present signal when patient is back on bed
    back_on_bed = VitalsReading(
        monitor_visible=True,
        readable=False,
        bed_visible=True,
        patient_on_bed=True,
        bed_confidence="high",
        monitor_vitals_off_or_flat=True,
    )
    assert is_patient_present_signal(back_on_bed) is True


def test_bed_presence_standby_confirm_suppress_and_resume(tmp_path: Path) -> None:
    import numpy as np
    from src.audio_monitor import AudioEvent
    from src.main import ICUBackupAgent
    from src.tube_guard import PoseAssessment

    frame = np.full((360, 640, 3), 50, dtype=np.uint8)
    sent_alerts: list[dict] = []

    class FakeNotifier:
        async def send(self, **kwargs):
            sent_alerts.append(kwargs)
            return {"fake": "ok"}

    class FakeStream:
        def __init__(self) -> None:
            self.frame_ts = 1000.0
            self.gap = 1.0

        def get_latest_frame(self):
            return (self.frame_ts, frame)

        def seconds_since_last_frame(self) -> float:
            return self.gap

        def is_stream_limit_reached(self) -> bool:
            return False

        def get_last_error(self):
            return (None, None, 0.0)

    class FakeVision:
        def __init__(self, readings: list[VitalsReading]) -> None:
            self._readings = list(readings)
            self.quota = DailyQuotaTracker(daily_budget=420)

        def read_vitals(self, _frame):
            self.quota.record()
            return self._readings.pop(0)

    empty_off = VitalsReading(
        monitor_visible=True,
        readable=False,
        bed_visible=True,
        patient_on_bed=False,
        bed_confidence="high",
        monitor_vitals_off_or_flat=True,
        notes="bed empty, monitor powered off",
    )
    uncertain = VitalsReading(
        monitor_visible=True,
        readable=False,
        bed_visible=False,
        patient_on_bed=None,
        bed_confidence="low",
        monitor_vitals_off_or_flat=False,
        notes="camera panned",
    )
    returned_breach = VitalsReading(
        monitor_visible=True,
        readable=True,
        hr=82,
        spo2=84,
        bp_sys=120,
        bp_dia=76,
        bed_visible=True,
        patient_on_bed=True,
        bed_confidence="high",
        monitor_vitals_off_or_flat=False,
        notes="patient back under blanket",
    )

    agent = ICUBackupAgent.__new__(ICUBackupAgent)
    agent.cfg = {
        "camera": {"stream_offline_alert_min": 5, "stream_offline_reminder_min": 30},
        "vitals": {
            "enabled": True,
            "summary_interval_sec": 3600,
            "summary_priority": "low",
            "consecutive_breaches_to_alert": 1,
            "alert_cooldown_sec": 300,
            "thresholds": {"hr_min": 55, "hr_max": 115, "spo2_min": 87},
        },
        "bed_presence": {
            "enabled": True,
            "require_high_confidence": True,
            "confirm_checks": 2,
            "confirm_delay_sec": 45,
            "return_motion_dwell_sec": 2.0,
            "return_motion_cooldown_sec": 60,
            "alert_priority": "default",
        },
    }
    agent.store = MonitorStore(db_path=tmp_path / "standby_test.db")
    agent.notifier = FakeNotifier()
    agent.stream = FakeStream()
    agent.vision = FakeVision([empty_off, uncertain, empty_off, empty_off, empty_off, returned_breach])
    agent.audio_monitor = None
    agent.tube_guard = None
    agent._audio_event_queue = asyncio.Queue()
    agent._stop_event = asyncio.Event()
    agent._vitals_breach_streak = 0
    agent._last_vitals_alert_ts = 0.0
    agent._last_vitals_poll_ts = 0.0
    agent._last_vitals_summary_ts = 0.0
    agent._patient_absent = False
    agent._absence_candidate_streak = 0
    agent._absence_confirm_due_ts = 0.0
    agent._last_standby_motion_check_ts = 0.0
    agent._standby_motion_since = None
    agent._stream_offline_alerted = False
    agent._last_stream_offline_alert_ts = 0.0

    async def scenario() -> None:
        # 1. First empty-bed + off-monitor check schedules confirmation 45s later, no alert yet
        agent.stream.frame_ts = 999.0
        await agent._run_vitals_check(reason="scheduled", now=1000.0)
        assert agent._patient_absent is False
        assert agent._absence_candidate_streak == 1
        assert agent._absence_confirm_due_ts == 1045.0
        assert len(sent_alerts) == 0

        # 2. Uncertain confirmation check fails safe -> resets streak, stays active (and sends hourly summary)
        agent.stream.frame_ts = 1044.0
        await agent._run_vitals_check(reason="absence_confirm", now=1045.0)
        assert agent._patient_absent is False
        assert agent._absence_candidate_streak == 0
        assert agent._absence_confirm_due_ts == 0.0
        assert len(sent_alerts) == 1
        assert sent_alerts[0]["title"] == "Hourly Vitals Update"

        # 3. Two confirmed empty-bed + off-monitor checks -> enters standby and alerts once with photo
        agent.stream.frame_ts = 1644.0
        await agent._run_vitals_check(reason="scheduled", now=1645.0)
        assert agent._patient_absent is False
        assert agent._absence_confirm_due_ts == 1690.0
        assert len(sent_alerts) == 1

        agent.stream.frame_ts = 1689.0
        await agent._run_vitals_check(reason="absence_confirm", now=1690.0)
        assert agent._patient_absent is True
        assert len(sent_alerts) == 2
        assert sent_alerts[1]["title"] == "Patient Not on Bed — Monitoring Paused"
        assert sent_alerts[1]["image_jpeg"] is not None

        # 4. Subsequent check while still absent stays silent (no hourly vitals summary)
        agent.stream.frame_ts = 5500.0
        await agent._run_vitals_check(reason="scheduled", now=5501.0)
        assert agent._patient_absent is True
        assert len(sent_alerts) == 2

        # 5. Audio events (cough / monitor_alarm) are suppressed while in standby
        agent._audio_event_queue.put_nowait(
            AudioEvent(kind="cough", score=0.7, matched_label="Cough", summary="Coughing")
        )
        audio_task = asyncio.create_task(agent._audio_event_loop())
        await asyncio.sleep(0.05)
        agent._stop_event.set()
        await audio_task
        agent._stop_event.clear()
        assert len(sent_alerts) == 2

        # 6. Stream offline watchdog (#6) STILL fires via ntfy during standby
        agent.stream.gap = 310.0
        await agent._check_stream_health(now=5600.0)
        assert len(sent_alerts) == 3
        assert sent_alerts[2]["channels"] == ("ntfy",)
        assert "Unavailable" in sent_alerts[2]["title"]
        agent.stream.gap = 1.0

        # 7. Sustained localized motion during standby triggers early Gemini check & auto-resumes!
        motion_assessment = PoseAssessment(
            poses_detected=0,
            patient_found=False,
            hand_near_face=False,
            min_hand_face_ratio=None,
            localized_motion_ratio=0.03,
            camera_panned=False,
            dwell_sec=0.0,
            should_verify_with_vlm=False,
            caregiver_detected=False,
        )
        agent.stream.frame_ts = 5699.0
        # First motion tick starts dwell timer
        assert await agent._maybe_check_return_on_motion(motion_assessment, now=5700.0) is False
        assert agent._patient_absent is True
        # 2.5s later -> triggers standby_motion check -> patient back with Low SpO2 (84%)!
        agent.stream.frame_ts = 5702.0
        assert await agent._maybe_check_return_on_motion(motion_assessment, now=5702.5) is True
        assert agent._patient_absent is False
        # Must send BOTH "Patient Back on Bed — Monitoring Resumed" AND urgent "Abnormal Vitals Detected"
        assert len(sent_alerts) == 5
        assert sent_alerts[3]["title"] == "Patient Back on Bed — Monitoring Resumed"
        assert sent_alerts[3]["image_jpeg"] is not None
        assert sent_alerts[4]["title"] == "Abnormal Vitals Detected"
        assert sent_alerts[4]["priority"] == "urgent"
        assert "Low SpO2" in sent_alerts[4]["message"]

    asyncio.run(scenario())


def test_monitor_enhance_lighting_modes_and_temporal_denoise() -> None:
    import cv2
    import numpy as np

    # 1. Daytime color frame with heavy blue LCD backlight wash (BGR ≈ 232, 136, 15) + white dashes
    day_room = np.full((360, 640, 3), (180, 190, 200), dtype=np.uint8)
    blue_screen = np.full((120, 180, 3), (232, 136, 15), dtype=np.uint8)
    cv2.putText(blue_screen, "-- / --", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2)
    assert classify_monitor_lighting(blue_screen, frame_bgr=day_room) == "day_color"

    enh_day, mode_day = enhance_monitor_crop(blue_screen, frame_bgr=day_room, mode="auto", target_width=360)
    assert mode_day == "day_color"
    assert enh_day.shape[1] == 360
    # Background blue wash should be pulled far down from 232 while bright text stays bright
    assert float(np.median(enh_day[:, :, 0])) < 80.0
    assert int(enh_day.max()) > 220

    # 2. Powered-off black screen must stay dark (no noise blow-up)
    off_screen = np.full((120, 180, 3), (14, 15, 16), dtype=np.uint8)
    enh_off, _ = enhance_monitor_crop(off_screen, frame_bgr=day_room, mode="day_color", target_width=180)
    assert float(np.mean(enh_off)) < 25.0

    # 3. Dark color room -> dark_color mode
    dark_room = np.full((360, 640, 3), (20, 25, 35), dtype=np.uint8)
    dark_room[100:220, 200:380] = (180, 230, 190)  # colored glowing screen
    assert classify_monitor_lighting(dark_room[100:220, 200:380], frame_bgr=dark_room) == "dark_color"
    enh_dark, mode_dark = enhance_monitor_crop(dark_room[100:220, 200:380], frame_bgr=dark_room, mode="auto", target_width=360)
    assert mode_dark == "dark_color"
    assert enh_dark.shape[1] == 360

    # 4. IR monochrome night frame -> ir_night mode
    ir_room = np.full((360, 640, 3), 90, dtype=np.uint8)
    ir_crop = np.full((120, 180, 3), 110, dtype=np.uint8)
    cv2.putText(ir_crop, "98", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    assert classify_monitor_lighting(ir_crop, frame_bgr=ir_room) == "ir_night"
    enh_ir, mode_ir = enhance_monitor_crop(ir_crop, frame_bgr=ir_room, mode="auto", target_width=360)
    assert mode_ir == "ir_night"
    assert enh_ir.shape[1] == 360

    # 5. Temporal median suppresses single-frame speckle noise and ignores panned frames
    rng = np.random.default_rng(42)
    clean = np.full((80, 120, 3), 100, dtype=np.uint8)
    panned = np.full((80, 120, 3), 220, dtype=np.uint8)
    noisy_frames = [panned]
    for _ in range(5):
        noise = rng.integers(-15, 16, size=clean.shape)
        noisy_frames.append(np.clip(clean.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    denoised = denoise_frames_temporal(noisy_frames, max_frames=5, max_scene_diff=12.0)
    assert float(np.std(denoised.astype(np.float32) - 100.0)) < float(
        np.std(noisy_frames[-1].astype(np.float32) - 100.0)
    )
    assert abs(float(np.mean(denoised)) - 100.0) < 3.0


def test_monitor_box_tracker_follows_monitor_and_resets_on_pan() -> None:
    import cv2
    import numpy as np

    frame1 = np.full((360, 640, 3), 210, dtype=np.uint8)
    # Draw distinctive dark monitor bezel + blue screen with text at y=[144..288], x=[96..256] -> [400, 150, 800, 400]
    cv2.rectangle(frame1, (96, 144), (256, 288), (20, 20, 20), -1)
    cv2.rectangle(frame1, (108, 156), (244, 276), (220, 130, 20), -1)
    cv2.line(frame1, (118, 190), (200, 190), (245, 245, 245), 2)
    cv2.line(frame1, (118, 225), (200, 225), (245, 245, 245), 2)

    tracker = MonitorBoxTracker()
    assert tracker.locate(frame1) is None
    tracker.update(frame1, [400, 150, 800, 400])

    # Slightly shifted frame -> tracker still finds the monitor
    frame2 = np.full((360, 640, 3), 210, dtype=np.uint8)
    frame2[:, 16:] = frame1[:, :-16]
    found = tracker.locate(frame2)
    assert found is not None
    assert abs(found[0] - 400) < 25 and abs(found[1] - 175) < 25

    # Completely panned empty wall -> tracker returns None (pan-proof fallback)
    wall = np.full((360, 640, 3), 205, dtype=np.uint8)
    assert tracker.locate(wall) is None


def test_sanitize_vitals_reading_blocks_hallucinations_and_standing_staff() -> None:
    # Hallucinated values despite dashes/Leads Off and hidden mattress behind footboard
    hallucinated = VitalsReading(
        monitor_visible=True,
        screen_status_banners=["ECG Leads Off"],
        waveforms_active=False,
        hr_raw_text="--",
        spo2_raw_text="--",
        bp_raw_text="--/--",
        monitor_vitals_off_or_flat=True,
        readable=True,
        hr=89,
        spo2=99,
        bp_sys=134,
        bp_dia=78,
        monitor_box=[460, 150, 630, 380],
        hr_box=[500, 310, 530, 360],
        spo2_box=[530, 310, 560, 360],
        bp_box=[560, 310, 590, 360],
        people_summary="house help standing behind bed holding white sheet; mattress hidden by footboard",
        bed_visible=False,
        patient_on_bed=True,
        bed_confidence="high",
    )
    cleaned = sanitize_vitals_reading(hallucinated)
    assert cleaned.readable is False
    assert cleaned.hr is None and cleaned.spo2 is None
    assert cleaned.bp_sys is None and cleaned.bp_dia is None
    assert cleaned.hr_box is None and cleaned.spo2_box is None and cleaned.bp_box is None
    assert cleaned.monitor_vitals_off_or_flat is True
    assert cleaned.patient_on_bed is None and cleaned.bed_confidence == "low"
    assert "off/flat" in format_vitals_summary(cleaned).lower()

    # Valid sharp reading matching raw text is preserved cleanly
    valid = VitalsReading(
        monitor_visible=True,
        waveforms_active=True,
        hr_raw_text="84",
        spo2_raw_text="97%",
        bp_raw_text="124/78",
        monitor_vitals_off_or_flat=False,
        readable=True,
        hr=84,
        spo2=97,
        bp_sys=124,
        bp_dia=78,
        hr_box=[500, 310, 530, 360],
        bed_visible=True,
        patient_on_bed=True,
        bed_confidence="high",
    )
    cleaned_valid = sanitize_vitals_reading(valid)
    assert cleaned_valid.readable is True
    assert cleaned_valid.hr == 84 and cleaned_valid.spo2 == 97
    assert cleaned_valid.bp_sys == 124 and cleaned_valid.bp_dia == 78
    assert cleaned_valid.patient_on_bed is True


def test_gemini_vision_two_image_enhanced_crop_caching() -> None:
    import cv2
    import numpy as np

    frame = np.full((360, 640, 3), (190, 195, 200), dtype=np.uint8)
    cv2.rectangle(frame, (96, 144), (256, 288), (20, 20, 20), -1)
    cv2.rectangle(frame, (108, 156), (244, 276), (230, 135, 18), -1)
    cv2.putText(frame, "--/--", (140, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 250, 250), 2)

    calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append({"model": model, "num_parts": len(contents), "config": config})
            reply = VitalsReading(
                monitor_visible=True,
                screen_status_banners=["ECG Leads Off"],
                waveforms_active=False,
                hr_raw_text="--",
                spo2_raw_text="--",
                bp_raw_text="--/--",
                monitor_vitals_off_or_flat=True,
                readable=False,
                monitor_box=[400, 150, 800, 400],
                bed_visible=False,
                patient_on_bed=None,
                bed_confidence="low",
            )

            class Resp:
                text = reply.model_dump_json()

            return Resp()

    class FakeClient:
        models = FakeModels()

    analyzer = GeminiVisionAnalyzer.__new__(GeminiVisionAnalyzer)
    analyzer.client = FakeClient()
    analyzer.model = "gemini-3.5-flash-lite"
    analyzer.vitals_model = "gemini-3.5-flash-lite"
    analyzer.quota = DailyQuotaTracker(daily_budget=420)
    analyzer.media_resolution = "high"
    analyzer.monitor_enhance_enabled = True
    analyzer.monitor_enhance_mode = "auto"
    analyzer._monitor_tracker = MonitorBoxTracker()
    analyzer._last_enhance_mode = None

    # 1st call (cold cache): discovery pass (prompt + full) + close-up pass (prompt + full + enhanced crop)
    r1 = analyzer.read_vitals(frame, recent_frames=[frame, frame])
    assert r1 is not None and r1.monitor_vitals_off_or_flat is True and r1.readable is False
    assert len(calls) == 2
    assert calls[0]["num_parts"] == 2
    assert calls[1]["num_parts"] == 3
    assert analyzer._last_enhance_mode == "day_color"

    # 2nd call (warm cache): single Gemini call directly sending [prompt, full, enhanced_crop]!
    r2 = analyzer.read_vitals(frame, recent_frames=[frame, frame])
    assert r2 is not None and r2.monitor_vitals_off_or_flat is True
    assert len(calls) == 3
    assert calls[2]["num_parts"] == 3
