"""Free-tier-budgeted Gemini Vision analyzer for vitals reading, tube-pull verification, and Q&A."""

from __future__ import annotations

import datetime
import io
import json
import os
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field


class VitalsReading(BaseModel):
    """Structured output returned by Gemini when inspecting the multiparameter monitor."""

    monitor_visible: bool = Field(
        description="True if a patient vital-signs monitor screen is visible anywhere in the frame."
    )
    readable: bool = Field(
        description=(
            "True ONLY if at least one numeric vital sign is genuinely sharp and legible. "
            "Must be False if digits are overexposed/bloomed into white blobs or obstructed."
        )
    )
    hr: int | None = Field(default=None, description="Heart rate (bpm), or null if unreadable.")
    spo2: int | None = Field(default=None, description="Oxygen saturation SpO2 (%), or null if unreadable.")
    bp_sys: int | None = Field(default=None, description="Systolic blood pressure (mmHg), or null if unreadable.")
    bp_dia: int | None = Field(default=None, description="Diastolic blood pressure (mmHg), or null if unreadable.")
    notes: str = Field(
        default="",
        description="Brief reason if unreadable (e.g. 'night vision glare', 'caregiver blocking') or brief observation.",
    )


class TubeCheckResult(BaseModel):
    """Structured output returned by Gemini when verifying a hand-near-tube pose trigger."""

    is_pulling_tube: bool = Field(
        description=(
            "True ONLY if the reclining patient appears to be raising/moving their own hand "
            "toward their face, neck, nose, mouth, or medical tubes/lines in a way that risks plucking them."
        )
    )
    caregiver_assisting: bool = Field(
        description="True if a caregiver is visibly standing/leaning beside the bed assisting the patient."
    )
    confidence: str = Field(description="'high', 'medium', or 'low'")
    summary: str = Field(description="1-sentence factual description of what is happening across the frames.")


class AudioCheckResult(BaseModel):
    """Structured output returned by Gemini when verifying an audio trigger clip."""

    is_prolonged_coughing: bool = Field(
        description="True ONLY if someone in the room is genuinely coughing repeatedly or clearing their throat heavily."
    )
    is_monitor_alarm: bool = Field(
        description="True ONLY if a medical patient monitor alarm / continuous warning beep is audible."
    )
    confidence: str = Field(description="'high', 'medium', or 'low'")
    summary: str = Field(description="1-sentence factual description of the sounds heard in the clip.")


@dataclass
class DailyQuotaTracker:
    """Simple UTC-day counter to keep Gemini usage comfortably inside free-tier RPD limits."""

    daily_budget: int = 220
    _day: str = ""
    _used: int = 0

    def _roll_if_needed(self) -> None:
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self._used = 0

    def can_spend(self) -> bool:
        self._roll_if_needed()
        return self._used < self.daily_budget

    def record(self) -> int:
        self._roll_if_needed()
        self._used += 1
        return self._used

    @property
    def used_today(self) -> int:
        self._roll_if_needed()
        return self._used


def bgr_to_pil(frame_bgr: np.ndarray, max_width: int = 1280) -> Image.Image:
    """Convert OpenCV BGR frame to RGB PIL image, optionally downscaling very large images."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(frame_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def bgr_to_jpeg_bytes(frame_bgr: np.ndarray, quality: int = 85) -> bytes:
    """Encode an OpenCV BGR frame to JPEG bytes for push notifications."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame")
    return buf.tobytes()


def evaluate_vitals_breaches(reading: VitalsReading, thresholds: dict[str, Any]) -> list[str]:
    """Compare a readable VitalsReading against configured thresholds and return breach strings."""
    if not reading.readable:
        return []

    breaches: list[str] = []
    if reading.hr is not None:
        if reading.hr < thresholds.get("hr_min", 55):
            breaches.append(f"Low HR: {reading.hr} bpm (< {thresholds.get('hr_min', 55)})")
        elif reading.hr > thresholds.get("hr_max", 115):
            breaches.append(f"High HR: {reading.hr} bpm (> {thresholds.get('hr_max', 115)})")

    if reading.spo2 is not None:
        if reading.spo2 < thresholds.get("spo2_min", 92):
            breaches.append(f"Low SpO2: {reading.spo2}% (< {thresholds.get('spo2_min', 92)}%)")

    if reading.bp_sys is not None:
        if reading.bp_sys < thresholds.get("bp_sys_min", 90):
            breaches.append(f"Low BP Sys: {reading.bp_sys} (< {thresholds.get('bp_sys_min', 90)})")
        elif reading.bp_sys > thresholds.get("bp_sys_max", 160):
            breaches.append(f"High BP Sys: {reading.bp_sys} (> {thresholds.get('bp_sys_max', 160)})")

    if reading.bp_dia is not None:
        if reading.bp_dia < thresholds.get("bp_dia_min", 55):
            breaches.append(f"Low BP Dia: {reading.bp_dia} (< {thresholds.get('bp_dia_min', 55)})")
        elif reading.bp_dia > thresholds.get("bp_dia_max", 100):
            breaches.append(f"High BP Dia: {reading.bp_dia} (> {thresholds.get('bp_dia_max', 100)})")

    return breaches


class GeminiVisionAnalyzer:
    """Wrapper around Google GenAI SDK with strict schemas and free-tier quota guard."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        daily_budget: int = 220,
    ) -> None:
        key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Get a free key at https://aistudio.google.com/apikey "
                "and put it in your `.env` file."
            )
        self.client = genai.Client(api_key=key)
        self.model = model
        self.quota = DailyQuotaTracker(daily_budget=daily_budget)

    def read_vitals(self, frame_bgr: np.ndarray) -> VitalsReading | None:
        """Locate the patient monitor anywhere in the frame and extract legible vital signs."""
        if not self.quota.can_spend():
            print(f"[WARN] Daily Gemini budget ({self.quota.daily_budget}) reached; skipping vitals read.")
            return None

        # Keep full native resolution (up to 2560px QHD) so small monitor numbers stay sharp.
        img = bgr_to_pil(frame_bgr, max_width=2560)
        prompt = (
            "You are assisting a family with a home ICU backup camera monitor.\n"
            "Locate the multiparameter patient monitor screen anywhere in this room photo "
            "(the camera can rotate, so the screen position may vary).\n"
            "CRITICAL SAFETY RULE:\n"
            "- Only report numeric values for HR (heart rate), SpO2 (oxygen %), and BP (systolic/diastolic) "
            "if the individual digits are genuinely sharp and unmistakable.\n"
            "- If the digits are blurred, too small, blocked by a person, or overexposed/bloomed into "
            "solid white blobs (common in infrared night vision), you MUST return readable=false and null "
            "for those fields. NEVER guess or hallucinate medical numbers.\n"
        )

        self.quota.record()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[prompt, img],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VitalsReading,
                temperature=0.0,
            ),
        )
        return VitalsReading.model_validate_json(response.text)

    def verify_tube_pull(self, frames_bgr: Sequence[np.ndarray]) -> TubeCheckResult | None:
        """Inspect a short 2-3 frame sequence to confirm whether the patient is reaching for tubes."""
        if not frames_bgr:
            return None
        if not self.quota.can_spend():
            print(f"[WARN] Daily Gemini budget ({self.quota.daily_budget}) reached; skipping tube verify.")
            return None

        pil_frames = [bgr_to_pil(f, max_width=1024) for f in frames_bgr]
        prompt = (
            "These sequential frames (~0.75s apart) are from a home ICU camera monitoring a reclining "
            "patient on a hospital bed (they may wear a safety mitt on one hand, and there may be a "
            "caregiver resting or standing nearby).\n"
            "Answer carefully:\n"
            "1. Is the RECLINING PATIENT actively raising/moving their hand toward their face, nose, mouth, "
            "neck, or medical tubes/lines (risk of plucking tubes)?\n"
            "2. Is a caregiver standing/leaning right over the bed actively assisting the patient?\n"
            "Ignore normal caregiver movement away from the bed."
        )

        self.quota.record()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[prompt, *pil_frames],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TubeCheckResult,
                temperature=0.0,
            ),
        )
        return TubeCheckResult.model_validate_json(response.text)

    def verify_audio_clip(
        self, pcm_float32: np.ndarray, sample_rate: int = 16000
    ) -> AudioCheckResult | None:
        """Send a short (~10s) WAV audio clip to Gemini to confirm coughing or monitor alarm beeps."""
        if pcm_float32.size < sample_rate:
            return None
        if not self.quota.can_spend():
            print(f"[WARN] Daily Gemini budget ({self.quota.daily_budget}) reached; skipping audio verify.")
            return None

        import wave

        pcm_int16 = np.clip(pcm_float32 * 32767.0, -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_int16.tobytes())
        wav_bytes = buf.getvalue()

        prompt = (
            "Listen carefully to this short room audio clip from a home ICU camera monitoring a "
            "bedridden patient.\n"
            "1. Is there genuine repeated/prolonged coughing?\n"
            "2. Is a medical patient monitor alarm beep/tone sounding?\n"
            "Ignore normal conversation, phone audio, fan/AC hum, or a single mild throat clear."
        )

        self.quota.record()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                prompt,
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AudioCheckResult,
                temperature=0.0,
            ),
        )
        return AudioCheckResult.model_validate_json(response.text)

    def ask_about_frame(self, frame_bgr: np.ndarray, question: str) -> str:
        """Answer an on-demand user question about the current room snapshot."""
        img = bgr_to_pil(frame_bgr, max_width=1280)
        prompt = (
            "You are a helpful home-care camera assistant. Be factual, concise, and never guess "
            "unreadable monitor digits.\n"
            f"User question: {question}"
        )
        self.quota.record()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[prompt, img],
            config=types.GenerateContentConfig(temperature=0.2),
        )
        return (response.text or "").strip()
