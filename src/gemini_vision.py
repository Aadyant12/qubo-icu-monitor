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
    monitor_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized) of the patient monitor screen, or null.",
    )
    hr_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized) of the HR digits read as `hr`, or null.",
    )
    spo2_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized) of the SpO2 digits read as `spo2`, or null.",
    )
    bp_box: list[int] | None = Field(
        default=None,
        description="Bounding box [ymin, xmin, ymax, xmax] (0-1000 normalized) of the BP digits read as `bp_sys`/`bp_dia`, or null.",
    )
    bed_visible: bool = Field(
        default=False,
        description=(
            "True if the patient's hospital bed surface is clearly visible in the frame "
            "(not panned away, not completely dark, and not heavily obstructed)."
        ),
    )
    patient_on_bed: bool | None = Field(
        default=None,
        description=(
            "True if the patient is visibly lying or resting on the hospital bed (including under blankets/sheets). "
            "False ONLY if the bed is clearly visible and unmistakably empty with no patient on it. "
            "Null if uncertain, obscured, or bed_visible is False."
        ),
    )
    bed_confidence: str = Field(
        default="low",
        description="'high', 'medium', or 'low' confidence for the patient_on_bed determination.",
    )
    monitor_vitals_off_or_flat: bool = Field(
        default=False,
        description=(
            "True ONLY if you can clearly verify that all vitals on the patient monitor are off or flat — "
            "i.e., the monitor screen is powered off/blank/dark OR shows only flatlines, dashes ('--'), "
            "zeros, or detached-sensor/standby state with NO active waveforms or live HR/SpO2/BP readings. "
            "Must be False if ANY live vital sign number or active waveform is visible, OR if the monitor "
            "is unreadable due to glare/bloom/blur/obstruction or not visible in the frame."
        ),
    )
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
    if not box or len(box) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = (int(v) for v in box)
    except (TypeError, ValueError):
        return None
    ymin = max(0, min(1000, ymin))
    xmin = max(0, min(1000, xmin))
    ymax = max(0, min(1000, ymax))
    xmax = max(0, min(1000, xmax))
    if ymax <= ymin or xmax <= xmin:
        return None
    x1 = int(round(xmin * width / 1000.0))
    y1 = int(round(ymin * height / 1000.0))
    x2 = int(round(xmax * width / 1000.0))
    y2 = int(round(ymax * height / 1000.0))
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None
    return (x1, y1, x2, y2)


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
) -> np.ndarray:
    """Render bounding boxes, a zoomed monitor inset, and a top HUD showing what Gemini recognized."""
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
        fg_bgr=(15, 15, 15) if status_color in (color_green, color_amber) else (255, 255, 255),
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

    # 4. Zoomed Picture-in-Picture inset of the monitor when monitor is small in the room view
    if mon_px is not None:
        mx1, my1, mx2, my2 = mon_px
        mw = mx2 - mx1
        mh = my2 - my1
        if mw > 10 and mh > 10 and (mw < int(w * 0.55) or mh < int(h * 0.55)):
            pad_x = max(8, int(round(mw * 0.12)))
            pad_y = max(8, int(round(mh * 0.12)))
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
                            "Monitor Zoom (Gemini View)",
                            (px_left + 8, px_top + 17),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.52,
                            (235, 235, 235),
                            1,
                            cv2.LINE_AA,
                        )
                        canvas[
                            px_top + hdr_h : px_top + hdr_h + target_h,
                            px_left : px_left + target_w,
                        ] = inset

    return canvas


class GeminiVisionAnalyzer:
    """Wrapper around Google GenAI SDK with strict schemas and free-tier quota guard."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        daily_budget: int = 420,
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
            "Locate the multiparameter patient monitor screen and inspect the hospital bed in this room photo "
            "(the camera can rotate, so positions may vary).\n"
            "CRITICAL SAFETY RULES — VITALS:\n"
            "- Only report numeric values for HR (heart rate), SpO2 (oxygen %), and BP (systolic/diastolic) "
            "if the individual digits are genuinely sharp and unmistakable.\n"
            "- If the digits are blurred, too small, blocked by a person, or overexposed/bloomed into "
            "solid white blobs (common in infrared night vision), you MUST return readable=false and null "
            "for those fields. NEVER guess or hallucinate medical numbers.\n"
            "- Set monitor_vitals_off_or_flat=true ONLY if you can clearly see the patient monitor screen "
            "and confirm it is either powered OFF (blank/dark screen) OR powered ON with all vital signs "
            "off/flatlined/dashed ('--')/zero and NO active waveforms or live numbers. "
            "If the monitor is out of frame, blocked, blurred, or white-glared so you cannot tell, "
            "you MUST set monitor_vitals_off_or_flat=false.\n"
            "CRITICAL SAFETY RULES — BED PRESENCE:\n"
            "- Set bed_visible=true if the hospital bed surface is clearly visible in the frame.\n"
            "- Set patient_on_bed=true if the patient is lying/resting on the bed (even if mostly covered by blankets).\n"
            "- Set patient_on_bed=false ONLY if the bed is clearly visible and unmistakably empty with no patient on it.\n"
            "- If you are unsure or the bed is obstructed/out of view, return patient_on_bed=null and bed_confidence='low'.\n"
            "BOUNDING BOXES (for visual verification overlay):\n"
            "- All boxes use [ymin, xmin, ymax, xmax] integer coordinates normalized to 0-1000.\n"
            "- If the patient monitor screen is visible, return its box in monitor_box.\n"
            "- For each vital you successfully read (hr, spo2, bp_sys/bp_dia), return the tight box around "
            "those exact digits on the monitor screen in hr_box, spo2_box, and bp_box; otherwise null.\n"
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
