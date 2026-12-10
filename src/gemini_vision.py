"""Free-tier-budgeted Gemini Vision analyzer for vitals reading, tube-pull verification, and Q&A."""

from __future__ import annotations

import datetime
import io
import os
import re
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from src.monitor_enhance import (
    MonitorBoxTracker,
    box_iou,
    crop_monitor_region,
    denoise_frames_temporal,
    enhance_monitor_crop,
    parse_norm_box_px,
)


class VitalsReading(BaseModel):
    """Structured output returned by Gemini when inspecting the multiparameter monitor & bed.

    Fields are intentionally ordered evidence-first (status banners, waveforms, raw literal text,
    and people postures BEFORE parsed numbers and bed determinations) to prevent autoregressive
    hallucination of typical vital signs or mistaking standing staff for the patient.
    """

    # --- 1. Monitor visual evidence (generated FIRST) ---
    monitor_visible: bool = Field(
        description="True if a patient vital-signs monitor screen is visible anywhere in the frame."
    )
    screen_status_banners: list[str] = Field(
        default_factory=list,
        description=(
            "Exact warning/status text visibly printed on the monitor screen, e.g. "
            "['ECG Leads Off', 'SpO2 Sensor Off', 'Standby']. Empty list if none visible."
        ),
    )
    waveforms_active: bool = Field(
        default=False,
        description=(
            "True ONLY if at least one waveform trace on the monitor shows live oscillating peaks/waves "
            "(heartbeat spikes, pleth pulses, breathing waves). False if all traces are flat horizontal "
            "lines, dashed lines, blank, off, or unreadable."
        ),
    )
    hr_raw_text: str | None = Field(
        default=None,
        description=(
            "Exact literal characters printed in the HR/ECG numeric slot (e.g. '82', '--', '---', "
            "'blank', 'unreadable'). Never invent digits when dashes or blank space are shown."
        ),
    )
    spo2_raw_text: str | None = Field(
        default=None,
        description=(
            "Exact literal characters printed in the SpO2 numeric slot (e.g. '98', '--', '---', "
            "'blank', 'unreadable'). Never invent digits when dashes or blank space are shown."
        ),
    )
    bp_raw_text: str | None = Field(
        default=None,
        description=(
            "Exact literal characters printed in the NIBP/BP numeric slot (e.g. '124/78', '--/--', "
            "'blank', 'unreadable'). Never invent digits when dashes or blank space are shown."
        ),
    )

    # --- 2. Monitor state & parsed numeric vitals ---
    monitor_vitals_off_or_flat: bool = Field(
        default=False,
        description=(
            "True ONLY if you can clearly verify that all vitals on the patient monitor are off or flat — "
            "i.e., the monitor screen is powered off/blank/dark OR shows only flatlines, dashes ('--', '--/--'), "
            "zeros, or detached-sensor/standby state with NO active waveforms or live HR/SpO2/BP readings. "
            "Must be False if ANY live vital sign number or active waveform is visible, OR if the monitor "
            "is unreadable due to glare/bloom/blur/obstruction or not visible in the frame."
        ),
    )
    readable: bool = Field(
        description=(
            "True ONLY if at least one numeric vital sign is genuinely sharp, positive, and unmistakable "
            "(matching hr_raw_text/spo2_raw_text/bp_raw_text). Must be False if slots show dashes ('--'), "
            "are blank, or are overexposed/bloomed into white blobs or obstructed."
        )
    )
    hr: int | None = Field(
        default=None,
        description="Heart rate (bpm) matching hr_raw_text, or null if dashes/blank/unreadable.",
    )
    spo2: int | None = Field(
        default=None,
        description="Oxygen saturation SpO2 (%) matching spo2_raw_text, or null if dashes/blank/unreadable.",
    )
    bp_sys: int | None = Field(
        default=None,
        description="Systolic blood pressure (mmHg) matching bp_raw_text, or null if dashes/blank/unreadable.",
    )
    bp_dia: int | None = Field(
        default=None,
        description="Diastolic blood pressure (mmHg) matching bp_raw_text, or null if dashes/blank/unreadable.",
    )

    # --- 3. Bounding boxes (0-1000 normalized to Image 1 full room frame) ---
    monitor_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized to Image 1) of the patient monitor screen, or null.",
    )
    hr_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized to Image 1) of the HR digits read as `hr`, or null.",
    )
    spo2_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized to Image 1) of the SpO2 digits read as `spo2`, or null.",
    )
    bp_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized to Image 1) of the BP digits read as `bp_sys`/`bp_dia`, or null.",
    )

    # --- 4. People & bed presence (evidence FIRST, then determination) ---
    people_summary: str = Field(
        default="",
        description=(
            "Brief factual description of every person visible and their posture/location, e.g. "
            "'standing person behind bed holding a sheet (house help/caregiver); mattress surface hidden behind footboard' "
            "or 'patient lying horizontally on bed under blanket; caregiver seated beside bed'."
        ),
    )
    bed_visible: bool = Field(
        default=False,
        description=(
            "True ONLY if the top mattress/sleeping surface of the hospital bed is clearly visible in the frame "
            "(NOT hidden behind the footboard, monitor, or a standing person, and not panned away or dark)."
        ),
    )
    patient_on_bed: bool | None = Field(
        default=None,
        description=(
            "True ONLY if a person is visibly LYING/RECLINING horizontally on the hospital bed mattress "
            "(including under blankets/sheets). NEVER count a standing or walking person near/behind the bed "
            "(house help, caregiver, visitor) as the patient. "
            "False ONLY if the bed mattress surface is clearly visible and unmistakably empty with no patient on it. "
            "Null if uncertain, obscured by the footboard/monitor, or bed_visible is False."
        ),
    )
    bed_confidence: str = Field(
        default="low",
        description="'high', 'medium', or 'low' confidence for the patient_on_bed determination.",
    )
    notes: str = Field(
        default="",
        description="Brief reason if unreadable/off/flat (e.g. 'ECG Leads Off, dashes shown', 'night vision glare') or brief observation.",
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

    daily_budget: int = 420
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


_NON_READING_TOKENS = ("unreadable", "blank", "none", "null", "off", "n/a", "?", "dash")


def _extract_raw_ints(raw_text: str | None) -> list[int]:
    """Extract positive integer tokens from a literal slot transcription, returning [] for dashes/unreadable."""
    if not raw_text:
        return []
    lowered = raw_text.strip().lower()
    if not lowered or any(tok in lowered for tok in _NON_READING_TOKENS):
        return []
    return [int(tok) for tok in re.findall(r"\d+", lowered)]


def sanitize_vitals_reading(reading: VitalsReading) -> VitalsReading:
    """Apply deterministic cross-checks against raw screen evidence to suppress hallucinated vitals.

    Clears any numeric vital whose value is physiologically impossible or not backed by its
    transcribed `*_raw_text`, and reconciles `readable`, `monitor_vitals_off_or_flat`, and
    `bed_visible`/`patient_on_bed` consistency.
    """
    updates: dict[str, Any] = {}

    hr = reading.hr
    hr_box = reading.hr_box
    hr_ints = _extract_raw_ints(reading.hr_raw_text)
    if hr is not None and (not (20 <= hr <= 260) or hr not in hr_ints):
        hr = None
        hr_box = None

    spo2 = reading.spo2
    spo2_box = reading.spo2_box
    spo2_ints = _extract_raw_ints(reading.spo2_raw_text)
    if spo2 is not None and (not (40 <= spo2 <= 100) or spo2 not in spo2_ints):
        spo2 = None
        spo2_box = None

    bp_sys = reading.bp_sys
    bp_dia = reading.bp_dia
    bp_box = reading.bp_box
    bp_ints = _extract_raw_ints(reading.bp_raw_text)
    if bp_sys is not None and (not (40 <= bp_sys <= 260) or bp_sys not in bp_ints):
        bp_sys = None
    if bp_dia is not None and (not (20 <= bp_dia <= 180) or bp_dia not in bp_ints):
        bp_dia = None
    if bp_sys is not None and bp_dia is not None and bp_sys <= bp_dia:
        bp_sys = None
        bp_dia = None
    if bp_sys is None and bp_dia is None:
        bp_box = None

    if not reading.monitor_visible:
        hr = spo2 = bp_sys = bp_dia = None
        hr_box = spo2_box = bp_box = None

    has_any_valid_vital = any(val is not None for val in (hr, spo2, bp_sys, bp_dia))
    readable = bool(reading.readable and reading.monitor_visible and has_any_valid_vital)
    if not readable:
        hr = spo2 = bp_sys = bp_dia = None
        hr_box = spo2_box = bp_box = None

    monitor_off_flat = bool(reading.monitor_vitals_off_or_flat)
    if not reading.monitor_visible or readable or reading.waveforms_active:
        monitor_off_flat = False

    # Cannot determine patient presence/absence on the bed when the mattress surface isn't visible.
    patient_on_bed = reading.patient_on_bed
    bed_confidence = (reading.bed_confidence or "low").strip().lower()
    if bed_confidence not in ("high", "medium", "low"):
        bed_confidence = "low"
    if not reading.bed_visible:
        patient_on_bed = None
        bed_confidence = "low"

    updates.update(
        {
            "readable": readable,
            "hr": hr,
            "spo2": spo2,
            "bp_sys": bp_sys,
            "bp_dia": bp_dia,
            "hr_box": hr_box,
            "spo2_box": spo2_box,
            "bp_box": bp_box,
            "monitor_vitals_off_or_flat": monitor_off_flat,
            "patient_on_bed": patient_on_bed,
            "bed_confidence": bed_confidence,
        }
    )
    return reading.model_copy(update=updates)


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
        if reading.spo2 < thresholds.get("spo2_min", 87):
            breaches.append(f"Low SpO2: {reading.spo2}% (< {thresholds.get('spo2_min', 87)}%)")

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


def has_live_vitals(reading: VitalsReading) -> bool:
    """Return True if Gemini read at least one positive live numeric vital sign."""
    if not reading.readable:
        return False
    return any(
        val is not None and val > 0
        for val in (reading.hr, reading.spo2, reading.bp_sys, reading.bp_dia)
    )


def are_monitor_vitals_off_or_flat(reading: VitalsReading) -> bool:
    """Return True only when Gemini confirms the monitor is off/flat AND no live vitals were read."""
    if not reading.monitor_vitals_off_or_flat:
        return False
    if has_live_vitals(reading):
        return False
    return True


def is_confident_patient_absent(
    reading: VitalsReading,
    *,
    require_high_confidence: bool = True,
) -> bool:
    """Fail-safe predicate: True ONLY if bed is clearly empty AND monitor vitals are confirmed off/flat."""
    if not reading.bed_visible or reading.patient_on_bed is not False:
        return False
    if not are_monitor_vitals_off_or_flat(reading):
        return False
    conf = (reading.bed_confidence or "").strip().lower()
    if require_high_confidence:
        return conf == "high"
    return conf in ("high", "medium")


def is_patient_present_signal(reading: VitalsReading) -> bool:
    """Return True if the patient is seen back on the bed OR live vitals are active on the monitor."""
    if reading.bed_visible and reading.patient_on_bed is True:
        return True
    if has_live_vitals(reading):
        return True
    return False


def format_vitals_summary(
    reading: VitalsReading,
    breaches: Sequence[str] | None = None,
) -> str:
    """Build a concise human-readable summary of what Gemini recognized."""
    parts: list[str] = []
    if reading.readable:
        parts.append(f"HR: {reading.hr} bpm" if reading.hr is not None else "HR: --")
        parts.append(f"SpO2: {reading.spo2}%" if reading.spo2 is not None else "SpO2: --")
        if reading.bp_sys is not None and reading.bp_dia is not None:
            parts.append(f"BP: {reading.bp_sys}/{reading.bp_dia} mmHg")
        elif reading.bp_sys is not None:
            parts.append(f"BP: {reading.bp_sys}/-- mmHg")
        elif reading.bp_dia is not None:
            parts.append(f"BP: --/{reading.bp_dia} mmHg")
        else:
            parts.append("BP: --")
        summary = " | ".join(parts)
    elif reading.monitor_visible and reading.monitor_vitals_off_or_flat:
        banners = ", ".join(reading.screen_status_banners[:2])
        summary = f"Monitor vitals off/flat ({banners})" if banners else "Monitor visible, vitals off/flat"
    elif reading.monitor_visible:
        summary = "Monitor visible, digits unreadable"
    else:
        summary = "Patient monitor not visible in frame"

    if breaches:
        summary = f"BREACH: {'; '.join(breaches)} | Recognized: {summary}"
    if reading.notes:
        summary = f"{summary} | Notes: {reading.notes}"
    return summary


def _parse_norm_box(
    box: Sequence[int] | None, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """Convert normalized [ymin, xmin, ymax, xmax] (0-1000) to pixel (x1, y1, x2, y2)."""
    return parse_norm_box_px(box, width, height)


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.6,
    thickness: int = 2,
) -> None:
    """Draw a high-contrast text label pill clamped inside image bounds."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 6, 4
    box_w = tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    bx1 = max(0, min(w - box_w, x))
    by1 = max(0, min(h - box_h, y))
    bx2 = min(w, bx1 + box_w)
    by2 = min(h, by1 + box_h)

    cv2.rectangle(img, (bx1, by1), (bx2, by2), bg_bgr, -1)
    cv2.putText(
        img,
        text,
        (bx1 + pad_x, by1 + pad_y + th),
        font,
        font_scale,
        fg_bgr,
        thickness,
        cv2.LINE_AA,
    )


def annotate_vitals_frame(
    frame_bgr: np.ndarray,
    reading: VitalsReading,
    *,
    thresholds: dict[str, Any] | None = None,
    breaches: Sequence[str] | None = None,
    max_width: int = 1600,
    enhance_monitor_inset: bool = True,
    enhance_mode: str = "auto",
) -> np.ndarray:
    """Render bounding boxes, an enhanced zoomed monitor inset, and a top HUD of Gemini's reading."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        canvas = cv2.resize(canvas, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = canvas.shape[:2]

    # Keep a clean copy before drawing full-frame boxes so the zoomed monitor crop is crisp.
    clean_base = canvas.copy()

    breach_list = (
        list(breaches)
        if breaches is not None
        else (evaluate_vitals_breaches(reading, thresholds) if thresholds is not None else [])
    )
    hr_breached = any("HR" in b for b in breach_list)
    spo2_breached = any("SpO2" in b for b in breach_list)
    bp_breached = any("BP" in b for b in breach_list)

    # BGR colors
    color_red = (45, 45, 240)
    color_green = (70, 210, 80)
    color_cyan = (235, 200, 45)
    color_yellow = (45, 205, 250)
    color_amber = (35, 165, 245)
    color_slate = (170, 175, 185)
    color_monitor = (230, 230, 230)

    # Build recognized metric overlays: (box_norm, label, bgr_color)
    metric_items: list[tuple[Sequence[int] | None, str, tuple[int, int, int]]] = []
    if reading.readable and reading.hr is not None:
        metric_items.append(
            (reading.hr_box, f"HR: {reading.hr} bpm", color_red if hr_breached else color_green)
        )
    if reading.readable and reading.spo2 is not None:
        metric_items.append(
            (reading.spo2_box, f"SpO2: {reading.spo2}%", color_red if spo2_breached else color_cyan)
        )
    if reading.readable and (reading.bp_sys is not None or reading.bp_dia is not None):
        bp_s = str(reading.bp_sys) if reading.bp_sys is not None else "--"
        bp_d = str(reading.bp_dia) if reading.bp_dia is not None else "--"
        metric_items.append(
            (reading.bp_box, f"BP: {bp_s}/{bp_d}", color_red if bp_breached else color_yellow)
        )

    line_thick = max(2, int(round(w / 550.0)))
    font_scale = max(0.48, min(0.85, w / 1800.0))

    # 1. Draw monitor screen box on full frame
    mon_px = _parse_norm_box(reading.monitor_box, w, h)
    if mon_px is not None:
        mx1, my1, mx2, my2 = mon_px
        cv2.rectangle(canvas, (mx1, my1), (mx2, my2), color_monitor, max(2, line_thick))
        _draw_label_pill(
            canvas,
            "Monitor",
            mx1,
            max(0, my1 - 26),
            bg_bgr=(50, 50, 50),
            fg_bgr=color_monitor,
            font_scale=font_scale * 0.9,
            thickness=1,
        )

    # 2. Draw each recognized vital box + label on full frame
    for box_norm, label, color in metric_items:
        px = _parse_norm_box(box_norm, w, h)
        if px is None:
            continue
        x1, y1, x2, y2 = px
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line_thick)
        _draw_label_pill(
            canvas,
            label,
            x1,
            max(0, y1 - 26),
            bg_bgr=color,
            fg_bgr=(15, 15, 15) if color in (color_green, color_cyan, color_yellow) else (255, 255, 255),
            font_scale=font_scale * 0.9,
            thickness=2,
        )

    # 3. Top HUD banner showing exact recognized values, status, and legend
    banner_lines: list[tuple[str, tuple[int, int, int]]] = []
    if breach_list:
        status_tag = "BREACH"
        status_color = color_red
    elif reading.readable:
        status_tag = "VITALS OK"
        status_color = color_green
    elif reading.monitor_visible and reading.monitor_vitals_off_or_flat:
        status_tag = "OFF / FLAT"
        status_color = color_slate
    elif reading.monitor_visible:
        status_tag = "UNREADABLE"
        status_color = color_amber
    else:
        status_tag = "NO MONITOR"
        status_color = color_amber

    hr_txt = f"{reading.hr} bpm" if (reading.readable and reading.hr is not None) else "--"
    spo2_txt = f"{reading.spo2}%" if (reading.readable and reading.spo2 is not None) else "--"
    if reading.readable and (reading.bp_sys is not None or reading.bp_dia is not None):
        bp_txt = f"{reading.bp_sys or '--'}/{reading.bp_dia or '--'} mmHg"
    else:
        bp_txt = "--"

    banner_lines.append(
        (f"Gemini Recognized ->  HR: {hr_txt}  |  SpO2: {spo2_txt}  |  BP: {bp_txt}", (245, 245, 245))
    )
    if breach_list:
        banner_lines.append((f"ALERT: {'; '.join(breach_list)}"[:120], (110, 120, 255)))
    elif reading.notes:
        banner_lines.append((f"Notes: {reading.notes}"[:120], (210, 210, 210)))
    else:
        banner_lines.append(
            ("Boxes: Green=HR  Cyan=SpO2  Yellow=BP  Red=Breach", (195, 195, 195))
        )

    banner_font_scale = max(0.50, min(0.78, w / 1700.0))
    line_step = int(round(30 * (banner_font_scale / 0.6)))
    banner_h = min(h // 3, 18 + line_step * len(banner_lines))

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    # Status badge on left of banner
    _draw_label_pill(
        canvas,
        status_tag,
        10,
        10,
        bg_bgr=status_color,
        fg_bgr=(15, 15, 15) if status_color in (color_green, color_amber, color_slate) else (255, 255, 255),
        font_scale=banner_font_scale,
        thickness=2,
    )
    (badge_w, _), _ = cv2.getTextSize(status_tag, cv2.FONT_HERSHEY_SIMPLEX, banner_font_scale, 2)
    text_x = badge_w + 32
    y_cursor = 10 + int(round(line_step * 0.75))
    for idx, (line_text, line_color) in enumerate(banner_lines):
        cv2.putText(
            canvas,
            line_text,
            (text_x if idx == 0 else 12, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            banner_font_scale * (1.0 if idx == 0 else 0.88),
            line_color,
            2 if idx == 0 else 1,
            cv2.LINE_AA,
        )
        y_cursor += line_step

    # 4. Zoomed Picture-in-Picture inset of the monitor (enhanced to match Gemini's close-up view)
    if mon_px is not None:
        mx1, my1, mx2, my2 = mon_px
        mw = mx2 - mx1
        mh = my2 - my1
        if mw > 10 and mh > 10 and (mw < int(w * 0.55) or mh < int(h * 0.55)):
            pad_x = max(8, int(round(mw * 0.08)))
            pad_y = max(8, int(round(mh * 0.08)))
            cx1 = max(0, mx1 - pad_x)
            cy1 = max(0, my1 - pad_y)
            cx2 = min(w, mx2 + pad_x)
            cy2 = min(h, my2 + pad_y)
            crop = clean_base[cy1:cy2, cx1:cx2]
            ch, cw = crop.shape[:2]
            if cw > 0 and ch > 0:
                target_w = max(200, min(int(w * 0.40), 520))
                zoom_scale = target_w / float(cw)
                target_h = int(round(ch * zoom_scale))
                max_inset_h = max(120, int((h - banner_h - 36) * 0.55))
                if target_h > max_inset_h:
                    zoom_scale = max_inset_h / float(ch)
                    target_h = max_inset_h
                    target_w = max(120, int(round(cw * zoom_scale)))

                if target_w < w - 24 and target_h < h - banner_h - 36:
                    inset_title = "Monitor Zoom (Gemini View)"
                    if enhance_monitor_inset:
                        enhanced_crop, resolved_mode = enhance_monitor_crop(
                            crop, frame_bgr=clean_base, mode=enhance_mode, target_width=target_w
                        )
                        inset = cv2.resize(
                            enhanced_crop, (target_w, target_h), interpolation=cv2.INTER_AREA
                            if enhanced_crop.shape[1] >= target_w
                            else cv2.INTER_CUBIC,
                        )
                        inset_title = f"Monitor Zoom (Enhanced: {resolved_mode})"
                    else:
                        inset = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

                    # Draw metric boxes translated into zoomed inset coordinates
                    for box_norm, label, color in metric_items:
                        px = _parse_norm_box(box_norm, w, h)
                        if px is None:
                            continue
                        ix1 = int(round((px[0] - cx1) * zoom_scale))
                        iy1 = int(round((px[1] - cy1) * zoom_scale))
                        ix2 = int(round((px[2] - cx1) * zoom_scale))
                        iy2 = int(round((px[3] - cy1) * zoom_scale))
                        ix1 = max(0, min(target_w - 1, ix1))
                        iy1 = max(0, min(target_h - 1, iy1))
                        ix2 = max(0, min(target_w - 1, ix2))
                        iy2 = max(0, min(target_h - 1, iy2))
                        if ix2 > ix1 + 1 and iy2 > iy1 + 1:
                            cv2.rectangle(inset, (ix1, iy1), (ix2, iy2), color, 2)
                            _draw_label_pill(
                                inset,
                                label,
                                ix1,
                                max(0, iy1 - 22),
                                bg_bgr=color,
                                fg_bgr=(15, 15, 15)
                                if color in (color_green, color_cyan, color_yellow)
                                else (255, 255, 255),
                                font_scale=0.52,
                                thickness=1,
                            )

                    # Place inset on opposite horizontal side of monitor, just below top banner
                    mon_center_x = (mx1 + mx2) / 2.0
                    margin = 12
                    hdr_h = 24
                    if mon_center_x < w / 2.0:
                        px_left = w - target_w - margin
                    else:
                        px_left = margin
                    px_top = banner_h + margin

                    if px_left >= 0 and (px_top + hdr_h + target_h) <= h - 4:
                        cv2.rectangle(
                            canvas,
                            (px_left - 2, px_top - 2),
                            (px_left + target_w + 2, px_top + hdr_h + target_h + 2),
                            color_monitor,
                            2,
                        )
                        cv2.rectangle(
                            canvas,
                            (px_left, px_top),
                            (px_left + target_w, px_top + hdr_h),
                            (25, 28, 34),
                            -1,
                        )
                        cv2.putText(
                            canvas,
                            inset_title,
                            (px_left + 8, px_top + 17),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.50,
                            (235, 235, 235),
                            1,
                            cv2.LINE_AA,
                        )
                        canvas[
                            px_top + hdr_h : px_top + hdr_h + target_h,
                            px_left : px_left + target_w,
                        ] = inset

    return canvas


def _resolve_media_resolution(level: str | None) -> Any | None:
    """Map config string ('high'/'medium'/'low') to google.genai.types.MediaResolution enum."""
    enum_cls = getattr(types, "MediaResolution", None)
    if enum_cls is None or not level:
        return None
    mapping = {
        "high": getattr(enum_cls, "MEDIA_RESOLUTION_HIGH", None),
        "medium": getattr(enum_cls, "MEDIA_RESOLUTION_MEDIUM", None),
        "low": getattr(enum_cls, "MEDIA_RESOLUTION_LOW", None),
    }
    return mapping.get(level.strip().lower())


def _build_vitals_prompt(*, has_enhanced_crop: bool, lighting_mode: str | None = None) -> str:
    if has_enhanced_crop:
        image_intro = (
            "You are given TWO images of the same moment from a home ICU backup camera:\n"
            "- Image 1: Full room view (use this for bed presence, people in the room, and ALL bounding boxes).\n"
            f"- Image 2: Zoomed, contrast-enhanced close-up of the patient monitor screen "
            f"(lighting mode: {lighting_mode or 'auto'}). Use Image 2 as your primary source to read "
            "status text, waveforms, dashes, and vital digits.\n"
        )
    else:
        image_intro = (
            "Locate the multiparameter patient monitor screen and inspect the hospital bed in this room photo "
            "(the camera can rotate, so positions may vary).\n"
        )

    return (
        "You are assisting a family with a home ICU backup camera monitor.\n"
        f"{image_intro}"
        "CRITICAL SAFETY RULES — VITALS (FOLLOW IN ORDER):\n"
        "1. First inspect the monitor screen for status banners (e.g. 'ECG Leads Off', 'SpO2 Sensor Off', 'Standby') "
        "and whether any waveform trace shows live oscillating peaks/waves vs flat horizontal lines.\n"
        "2. Transcribe the EXACT literal characters printed in each numeric slot (`hr_raw_text`, `spo2_raw_text`, "
        "`bp_raw_text`) — e.g. '84', '--', '---', '--/--', 'blank', or 'unreadable'.\n"
        "3. If a slot shows dashes ('--', '--/--'), is blank, shows 'Leads Off' / flatlines, or is blurred / "
        "overexposed into white blobs, you MUST put null for that numeric field and NEVER guess or hallucinate "
        "typical medical numbers (like 89, 99, 120/80, 134/78).\n"
        "4. Set `readable=true` ONLY if at least one numeric vital sign has genuinely sharp, positive, unmistakable "
        "digits matching its `*_raw_text`.\n"
        "5. Set `monitor_vitals_off_or_flat=true` ONLY if you can clearly see the monitor screen and confirm it is "
        "powered OFF (blank/dark) OR powered ON with all waveforms flat/absent and numeric slots showing only "
        "dashes ('--', '--/--'), blank, zeros, or sensor-off/standby state. If the monitor is out of frame, "
        "blocked, blurred, or white-glared so you cannot tell, set `monitor_vitals_off_or_flat=false`.\n"
        "CRITICAL SAFETY RULES — PEOPLE & BED PRESENCE:\n"
        "1. First describe every visible person and their posture in `people_summary` (standing/walking vs lying horizontally).\n"
        "2. A person STANDING, walking, leaning, or working near/behind the bed (house help, caregiver, nurse, family "
        "holding sheets/cleaning/assisting) is NEVER the patient. NEVER set `patient_on_bed=true` for a standing person.\n"
        "3. Set `bed_visible=true` ONLY if the top mattress/sleeping surface of the hospital bed is clearly visible. "
        "If the camera is positioned behind the footboard and the footboard/monitor hides the mattress surface, "
        "you MUST set `bed_visible=false`, `patient_on_bed=null`, and `bed_confidence='low'`.\n"
        "4. Set `patient_on_bed=true` ONLY if someone is visibly LYING or RECLINING horizontally on the mattress "
        "(even if mostly covered by blankets).\n"
        "5. Set `patient_on_bed=false` ONLY if the top mattress surface is clearly visible and unmistakably empty.\n"
        "BOUNDING BOXES (for visual verification overlay):\n"
        "- ALL boxes (`monitor_box`, `hr_box`, `spo2_box`, `bp_box`) MUST use integer [ymin, xmin, ymax, xmax] "
        "coordinates normalized 0-1000 relative to Image 1 (the full room frame).\n"
        "- Return `monitor_box` whenever the monitor screen is visible; return `hr_box`/`spo2_box`/`bp_box` ONLY "
        "around sharp digits you actually read (otherwise null).\n"
    )


class GeminiVisionAnalyzer:
    """Wrapper around Google GenAI SDK with strict schemas, monitor enhancement, and quota guard."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        vitals_model: str | None = None,
        daily_budget: int = 420,
        media_resolution: str = "high",
        monitor_enhance_enabled: bool = True,
        monitor_enhance_mode: str = "auto",
    ) -> None:
        key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Get a free key at https://aistudio.google.com/apikey "
                "and put it in your `.env` file."
            )
        self.client = genai.Client(api_key=key)
        self.model = model
        self.vitals_model = (vitals_model or "").strip() or model
        self.quota = DailyQuotaTracker(daily_budget=daily_budget)
        self.media_resolution = media_resolution
        self.monitor_enhance_enabled = monitor_enhance_enabled
        self.monitor_enhance_mode = monitor_enhance_mode
        self._monitor_tracker = MonitorBoxTracker()
        self._last_enhance_mode: str | None = None

    def _prepare_enhanced_monitor_crop(
        self,
        frame_bgr: np.ndarray,
        monitor_box: Sequence[int],
        recent_frames: Sequence[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, str] | None:
        """Crop the monitor (with fast per-crop temporal denoising if recent frames exist) and enhance it."""
        cropped = crop_monitor_region(frame_bgr, monitor_box, pad_ratio=0.08)
        if cropped is None:
            return None
        base_crop, (cx1, cy1, cx2, cy2) = cropped

        if recent_frames and len(recent_frames) > 1:
            fh, fw = frame_bgr.shape[:2]
            crop_stack = [
                f[cy1:cy2, cx1:cx2]
                for f in recent_frames
                if f.shape[0] == fh and f.shape[1] == fw
            ]
            if len(crop_stack) > 1:
                base_crop = denoise_frames_temporal(crop_stack, max_frames=5, max_scene_diff=12.0)

        enhanced, resolved_mode = enhance_monitor_crop(
            base_crop,
            frame_bgr=frame_bgr,
            mode=self.monitor_enhance_mode,
            target_width=960,
        )
        self._last_enhance_mode = resolved_mode
        return enhanced, resolved_mode

    def _request_vitals(
        self,
        full_img: Image.Image,
        *,
        enhanced_crop_img: Image.Image | None = None,
        lighting_mode: str | None = None,
    ) -> VitalsReading:
        prompt = _build_vitals_prompt(
            has_enhanced_crop=enhanced_crop_img is not None,
            lighting_mode=lighting_mode,
        )
        contents: list[Any] = [prompt, full_img]
        if enhanced_crop_img is not None:
            contents.append(enhanced_crop_img)

        cfg_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": VitalsReading,
            "temperature": 0.0,
        }
        med_res = _resolve_media_resolution(self.media_resolution)
        if med_res is not None:
            cfg_kwargs["media_resolution"] = med_res

        self.quota.record()
        response = self.client.models.generate_content(
            model=self.vitals_model,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        raw_reading = VitalsReading.model_validate_json(response.text)
        return sanitize_vitals_reading(raw_reading)

    def read_vitals(
        self,
        frame_bgr: np.ndarray,
        *,
        recent_frames: Sequence[np.ndarray] | None = None,
    ) -> VitalsReading | None:
        """Locate the patient monitor, enhance its close-up crop, and extract verified vital signs."""
        if not self.quota.can_spend():
            print(f"[WARN] Daily Gemini budget ({self.quota.daily_budget}) reached; skipping vitals read.")
            return None

        self._last_enhance_mode = None
        cached_box = self._monitor_tracker.locate(frame_bgr) if self.monitor_enhance_enabled else None

        if cached_box is not None:
            prep = self._prepare_enhanced_monitor_crop(frame_bgr, cached_box, recent_frames)
            if prep is not None:
                enhanced_bgr, mode = prep
                full_img = bgr_to_pil(frame_bgr, max_width=1600)
                crop_img = bgr_to_pil(enhanced_bgr, max_width=1024)
                reading = self._request_vitals(
                    full_img, enhanced_crop_img=crop_img, lighting_mode=mode
                )
                if reading.monitor_visible and reading.monitor_box:
                    self._monitor_tracker.update(frame_bgr, reading.monitor_box)
                    # If the monitor actually shifted substantially from our cached crop, do 1 refine pass.
                    if box_iou(cached_box, reading.monitor_box) < 0.55 and self.quota.can_spend():
                        prep2 = self._prepare_enhanced_monitor_crop(
                            frame_bgr, reading.monitor_box, recent_frames
                        )
                        if prep2 is not None:
                            enh2, mode2 = prep2
                            reading = self._request_vitals(
                                full_img,
                                enhanced_crop_img=bgr_to_pil(enh2, max_width=1024),
                                lighting_mode=mode2,
                            )
                            if reading.monitor_visible and reading.monitor_box:
                                self._monitor_tracker.update(frame_bgr, reading.monitor_box)
                return reading

        # Discovery pass (first call after startup, or after a major camera pan):
        # Keep full native resolution (up to 2560px QHD) to find monitor_box accurately.
        full_img_hi = bgr_to_pil(frame_bgr, max_width=2560)
        reading = self._request_vitals(full_img_hi)

        if (
            self.monitor_enhance_enabled
            and reading.monitor_visible
            and reading.monitor_box
            and self.quota.can_spend()
        ):
            self._monitor_tracker.update(frame_bgr, reading.monitor_box)
            prep = self._prepare_enhanced_monitor_crop(frame_bgr, reading.monitor_box, recent_frames)
            if prep is not None:
                enhanced_bgr, mode = prep
                full_img = bgr_to_pil(frame_bgr, max_width=1600)
                crop_img = bgr_to_pil(enhanced_bgr, max_width=1024)
                refined = self._request_vitals(
                    full_img, enhanced_crop_img=crop_img, lighting_mode=mode
                )
                if refined.monitor_visible and refined.monitor_box:
                    self._monitor_tracker.update(frame_bgr, refined.monitor_box)
                return refined

        return reading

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
            "caregiver or house help resting, standing, or working nearby).\n"
            "Answer carefully:\n"
            "1. Is the RECLINING PATIENT actively raising/moving their hand toward their face, nose, mouth, "
            "neck, or medical tubes/lines (risk of plucking tubes)?\n"
            "2. Is a caregiver standing/leaning right over the bed actively assisting the patient?\n"
            "Ignore normal movement by standing caregivers or house help away from the patient."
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
            "unreadable monitor digits. Do not confuse standing house help or caregivers with the reclining patient.\n"
            f"User question: {question}"
        )
        self.quota.record()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[prompt, img],
            config=types.GenerateContentConfig(temperature=0.2),
        )
        return (response.text or "").strip()
