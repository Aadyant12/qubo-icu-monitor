"""Local audio monitor for prolonged coughing and patient monitor alarm beeps.

Supports two backends automatically:
  1. `yamnet` (macOS / Linux / Raspberry Pi): Uses Google MediaPipe YAMNet AudioClassifier locally.
  2. `numpy`  (Android Termux — zero MediaPipe/TFLite needed!): Uses pure-NumPy FFT tonal beep
     detection + impulsive cough-burst pre-filtering, and flags triggered events for a 10-second
     WAV confirmation via Gemini multimodal audio (`verify_audio_clip`).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import audio as mp_audio
    from mediapipe.tasks.python.components.containers import audio_data as mp_audio_data

    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

# AudioSet / YAMNet category names relevant to coughing & ICU monitor alarms.
COUGH_LABELS = frozenset({"Cough", "Throat clearing", "Wheezing", "Snort"})
ALARM_LABELS = frozenset(
    {
        "Alarm",
        "Beep, bleep",
        "Buzzer",
        "Alarm clock",
        "Smoke detector, smoke alarm",
        "Fire alarm",
        "Siren",
    }
)


@dataclass
class AudioEvent:
    kind: str  # "cough" | "monitor_alarm"
    score: float
    matched_label: str
    summary: str
    needs_vlm_verification: bool = False


def analyze_chunk_numpy(
    pcm_float32: np.ndarray,
    sample_rate: int = 16000,
    noise_floor_rms: float = 0.008,
) -> dict[str, float]:
    """Pure-NumPy acoustic feature detector for Android Termux (no MediaPipe required).

    Detects:
      - Narrowband tonal medical monitor beeps (1.5 kHz - 4.5 kHz high crest-factor spectral peak)
      - Impulsive cough-like bursts (short sharp amplitude spikes in 250 Hz - 3.0 kHz well above floor)
    Returns synthetic scores keyed under YAMNet-compatible labels (`Beep, bleep`, `Cough`, `Silence`).
    """
    if pcm_float32.size < sample_rate // 2:
        return {"Silence": 1.0}

    rms = float(np.sqrt(np.mean(pcm_float32 * pcm_float32)) + 1e-9)
    if rms < max(0.004, noise_floor_rms * 1.4):
        return {"Silence": 0.9}

    # 1. FFT tonal beep check across 100ms sub-windows (catches intermittent monitor beeps too)
    win_len = max(256, sample_rate // 10)
    max_tonality = 0.0
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sample_rate)
    beep_band = (freqs >= 1500.0) & (freqs <= 4500.0)
    cough_band = (freqs >= 250.0) & (freqs <= 3000.0)

    burst_windows = 0
    window_rms_list: list[float] = []
    for start in range(0, pcm_float32.size - win_len + 1, win_len):
        seg = pcm_float32[start : start + win_len]
        seg_rms = float(np.sqrt(np.mean(seg * seg)) + 1e-9)
        window_rms_list.append(seg_rms)

        spec = np.abs(np.fft.rfft(seg * np.hanning(win_len))) ** 2 + 1e-12
        band_spec = spec[beep_band]
        if band_spec.size > 4 and seg_rms > max(0.012, noise_floor_rms * 2.2):
            peak = float(np.max(band_spec))
            median = float(np.median(band_spec))
            # Pure monitor alarm tone concentrates energy into 1-2 narrow frequency bins.
            tonality = peak / (median * 60.0)
            if tonality > max_tonality:
                max_tonality = tonality

        # Cough burst: impulsive energy in 250-3000Hz well above adaptive floor.
        cough_energy = float(np.sum(spec[cough_band])) / float(np.sum(spec))
        if seg_rms > max(0.025, noise_floor_rms * 3.5) and cough_energy > 0.60:
            burst_windows += 1

    scores: dict[str, float] = {}
    if max_tonality >= 0.4:
        scores["Beep, bleep"] = min(0.95, round(max_tonality * 0.5, 2))

    # Cough bursts typically show impulsive peak-to-median RMS ratio (not flat continuous hum).
    if window_rms_list:
        med_rms = float(np.median(window_rms_list)) + 1e-9
        peak_rms = float(np.max(window_rms_list))
        impulsiveness = peak_rms / med_rms
        if 1 <= burst_windows <= 6 and impulsiveness >= 1.8:
            scores["Cough"] = min(0.85, round(0.20 + 0.08 * burst_windows, 2))

    if not scores:
        scores["Room sound"] = min(0.9, round(rms * 5.0, 2))
    return scores


class AudioMonitor:
    """Classifies 1-second 16kHz mono PCM chunks for sustained coughing and monitor alarm beeps."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        cough_score_threshold: float = 0.22,
        cough_window_sec: int = 120,
        cough_min_hits: int = 8,
        cough_alert_cooldown_sec: int = 180,
        alarm_enabled: bool = True,
        alarm_score_threshold: float = 0.25,
        alarm_min_consecutive_sec: int = 3,
        alarm_alert_cooldown_sec: int = 180,
        backend: str = "auto",  # "auto" | "yamnet" | "numpy"
        model_path: Path | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.cough_score_threshold = cough_score_threshold
        self.cough_window_sec = cough_window_sec
        self.cough_min_hits = cough_min_hits
        self.cough_alert_cooldown_sec = cough_alert_cooldown_sec
        self.alarm_enabled = alarm_enabled
        self.alarm_score_threshold = alarm_score_threshold
        self.alarm_min_consecutive_sec = alarm_min_consecutive_sec
        self.alarm_alert_cooldown_sec = alarm_alert_cooldown_sec

        use_yamnet = (backend == "yamnet") or (backend == "auto" and HAS_MEDIAPIPE)
        self.backend = "yamnet" if use_yamnet else "numpy"
        self._classifier = None

        if use_yamnet:
            if not HAS_MEDIAPIPE:
                raise RuntimeError("Audio backend 'yamnet' requested, but mediapipe is not installed.")
            from src.models import ensure_yamnet_model

            resolved_model = model_path or ensure_yamnet_model()
            base_opts = mp_python.BaseOptions(model_asset_path=str(resolved_model))
            options = mp_audio.AudioClassifierOptions(
                base_options=base_opts,
                max_results=8,
                score_threshold=0.08,
            )
            self._classifier = mp_audio.AudioClassifier.create_from_options(options)
        else:
            print("[INFO] AudioMonitor running in lightweight NumPy mode (Android/Termux compatible).")

        # Adaptive noise floor for NumPy mode + rolling 10s PCM buffer for Gemini confirmation.
        self._noise_floor_rms: float = 0.008
        self._pcm_ring: deque[np.ndarray] = deque(maxlen=10)

        # Rolling timestamps of 1-second windows containing coughing.
        self._cough_hits: deque[float] = deque()
        self._last_cough_alert: float = -1e9

        # Consecutive seconds of alarm/beep detections.
        self._alarm_streak: int = 0
        self._last_alarm_alert: float = -1e9

    def get_recent_pcm(self) -> np.ndarray:
        """Return up to the last 10 seconds of 16kHz float32 audio concatenated."""
        if not self._pcm_ring:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(list(self._pcm_ring))

    def classify_chunk(self, pcm_float32: np.ndarray) -> dict[str, float]:
        """Classify a 1D float32 audio array (-1.0..1.0) and return top {label: score}."""
        if pcm_float32.size < self.sample_rate // 2:
            return {}
        if self._classifier is not None:
            data = mp_audio_data.AudioData.create_from_array(
                pcm_float32.astype(np.float32, copy=False), self.sample_rate
            )
            results = self._classifier.classify(data)
            best_scores: dict[str, float] = {}
            for res in results:
                for cls in res.classifications:
                    for cat in cls.categories:
                        name = cat.category_name
                        score = float(cat.score)
                        if score > best_scores.get(name, 0.0):
                            best_scores[name] = score
            return best_scores

        # Pure NumPy fallback (Android / Termux)
        rms = float(np.sqrt(np.mean(pcm_float32 * pcm_float32)) + 1e-9)
        scores = analyze_chunk_numpy(pcm_float32, self.sample_rate, self._noise_floor_rms)
        # Slowly adapt room background noise floor on quiet windows.
        if rms < self._noise_floor_rms * 2.0:
            self._noise_floor_rms = 0.92 * self._noise_floor_rms + 0.08 * rms
        return scores

    def process_chunk(
        self, pcm_float32: np.ndarray, *, now: float | None = None
    ) -> tuple[list[AudioEvent], dict[str, float]]:
        """Process one ~1s audio window and return (triggered_events, raw_scores)."""
        ts = now if now is not None else time.time()
        self._pcm_ring.append(pcm_float32.astype(np.float32, copy=True))
        scores = self.classify_chunk(pcm_float32)
        events = self.evaluate_scores(scores, now=ts)
        return events, scores

    def evaluate_scores(self, scores: dict[str, float], *, now: float | None = None) -> list[AudioEvent]:
        """Stateful rolling-window evaluation (separated for deterministic unit testing)."""
        ts = now if now is not None else time.time()
        events: list[AudioEvent] = []
        needs_verify = getattr(self, "backend", "yamnet") == "numpy"

        # 1. Coughing detection (rolling window)
        best_cough_label, best_cough_score = "", 0.0
        for label in COUGH_LABELS:
            sc = scores.get(label, 0.0)
            if sc > best_cough_score:
                best_cough_label, best_cough_score = label, sc

        if best_cough_score >= self.cough_score_threshold:
            self._cough_hits.append(ts)

        cutoff = ts - self.cough_window_sec
        while self._cough_hits and self._cough_hits[0] < cutoff:
            self._cough_hits.popleft()

        if (
            len(self._cough_hits) >= self.cough_min_hits
            and (ts - self._last_cough_alert) >= self.cough_alert_cooldown_sec
        ):
            self._last_cough_alert = ts
            hit_count = len(self._cough_hits)
            events.append(
                AudioEvent(
                    kind="cough",
                    score=best_cough_score,
                    matched_label=best_cough_label or "Cough",
                    summary=(
                        f"Prolonged coughing detected ({hit_count}s of coughing in the last "
                        f"{self.cough_window_sec}s; top audio match: {best_cough_label} "
                        f"{best_cough_score:.2f})."
                    ),
                    needs_vlm_verification=needs_verify,
                )
            )

        # 2. Monitor alarm beep detection (consecutive streak)
        if getattr(self, "alarm_enabled", True):
            best_alarm_label, best_alarm_score = "", 0.0
            for label in ALARM_LABELS:
                sc = scores.get(label, 0.0)
                if sc > best_alarm_score:
                    best_alarm_label, best_alarm_score = label, sc

            if best_alarm_score >= self.alarm_score_threshold:
                self._alarm_streak += 1
            else:
                self._alarm_streak = 0

            if (
                self._alarm_streak >= self.alarm_min_consecutive_sec
                and (ts - self._last_alarm_alert) >= self.alarm_alert_cooldown_sec
            ):
                self._last_alarm_alert = ts
                streak = self._alarm_streak
                self._alarm_streak = 0
                events.append(
                    AudioEvent(
                        kind="monitor_alarm",
                        score=best_alarm_score,
                        matched_label=best_alarm_label or "Alarm",
                        summary=(
                            f"Patient monitor alarm/beep heard for {streak} consecutive seconds "
                            f"({best_alarm_label} {best_alarm_score:.2f}). Please check vitals!"
                        ),
                        needs_vlm_verification=needs_verify,
                    )
                )
        else:
            self._alarm_streak = 0

        return events

    def close(self) -> None:
        if self._classifier is not None:
            self._classifier.close()
