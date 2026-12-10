"""Monitor crop tracking, temporal denoising, and adaptive lighting enhancement for vitals OCR.

Designed for home-ICU camera streams where a multiparameter patient monitor occupies a small
portion of a wide room view and faces very different optical issues across lighting regimes:
  • day_color  — bright room ambient light / LCD backlight wash (heavy blue/cyan haze)
  • dark_color — dark room in color mode (self-luminous screen bloom / glowing digit halos)
  • ir_night   — monochrome infrared night vision (white highlight bloom + camera edge ringing)
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

VALID_ENHANCE_MODES = ("auto", "day_color", "dark_color", "ir_night", "off")


def parse_norm_box_px(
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


def box_iou(box_a: Sequence[int] | None, box_b: Sequence[int] | None) -> float:
    """Compute IoU between two normalized [ymin, xmin, ymax, xmax] boxes."""
    if not box_a or not box_b or len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ay1, ax1, ay2, ax2 = (float(v) for v in box_a)
    by1, bx1, by2, bx2 = (float(v) for v in box_b)
    iy1 = max(ay1, by1)
    ix1 = max(ax1, bx1)
    iy2 = min(ay2, by2)
    ix2 = min(ax2, bx2)
    inter = max(0.0, iy2 - iy1) * max(0.0, ix2 - ix1)
    area_a = max(0.0, ay2 - ay1) * max(0.0, ax2 - ax1)
    area_b = max(0.0, by2 - by1) * max(0.0, bx2 - bx1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def denoise_frames_temporal(
    frames_bgr: Sequence[np.ndarray],
    *,
    max_frames: int = 5,
    max_scene_diff: float = 12.0,
) -> np.ndarray:
    """Compute a pixel-wise median across recent static frames to suppress compression/IR noise.

    Older frames whose global grayscale difference against the latest frame exceeds
    `max_scene_diff` (e.g. due to camera pan or lighting switch) are excluded so
    moving scenes never ghost.
    """
    if not frames_bgr:
        raise ValueError("frames_bgr must not be empty")
    latest = frames_bgr[-1]
    if len(frames_bgr) == 1 or max_frames <= 1:
        return latest.copy()

    target_shape = latest.shape
    ref_gray = cv2.resize(
        cv2.cvtColor(latest, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA
    ).astype(np.float32)

    kept: list[np.ndarray] = [latest]
    for candidate in reversed(frames_bgr[:-1]):
        if len(kept) >= max_frames:
            break
        if candidate.shape != target_shape:
            continue
        cand_gray = cv2.resize(
            cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        if float(np.mean(np.abs(cand_gray - ref_gray))) <= max_scene_diff:
            kept.append(candidate)

    if len(kept) == 1:
        return latest.copy()
    stack = np.stack(kept, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def crop_monitor_region(
    frame_bgr: np.ndarray,
    monitor_box: Sequence[int] | None,
    *,
    pad_ratio: float = 0.08,
    min_pad_px: int = 8,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Crop the monitor screen region with small padding, returning (crop_bgr, (cx1, cy1, cx2, cy2))."""
    h, w = frame_bgr.shape[:2]
    px = parse_norm_box_px(monitor_box, w, h)
    if px is None:
        return None
    mx1, my1, mx2, my2 = px
    mw = mx2 - mx1
    mh = my2 - my1
    if mw < 12 or mh < 12:
        return None
    pad_x = max(min_pad_px, int(round(mw * pad_ratio)))
    pad_y = max(min_pad_px, int(round(mh * pad_ratio)))
    cx1 = max(0, mx1 - pad_x)
    cy1 = max(0, my1 - pad_y)
    cx2 = min(w, mx2 + pad_x)
    cy2 = min(h, my2 + pad_y)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    return crop.copy(), (cx1, cy1, cx2, cy2)


def _interior_slice(img: np.ndarray) -> np.ndarray:
    """Return the inner 60% of a monitor crop to exclude the dark plastic bezel from stats."""
    h, w = img.shape[:2]
    y1, y2 = max(0, h // 5), min(h, (4 * h) // 5)
    x1, x2 = max(0, w // 5), min(w, (4 * w) // 5)
    if (y2 - y1) < 4 or (x2 - x1) < 4:
        return img
    return img[y1:y2, x1:x2]


def estimate_clipping_ratio(crop_bgr: np.ndarray, threshold: int = 248) -> float:
    """Return the fraction of interior monitor pixels clipped near pure white."""
    interior = _interior_slice(crop_bgr)
    if interior.size == 0:
        return 0.0
    clipped = np.all(interior >= threshold, axis=2)
    return float(np.mean(clipped))


def classify_monitor_lighting(
    crop_bgr: np.ndarray,
    *,
    frame_bgr: np.ndarray | None = None,
) -> str:
    """Classify the monitor lighting regime into 'ir_night', 'dark_color', or 'day_color'."""
    ref = frame_bgr if frame_bgr is not None and frame_bgr.size > 0 else crop_bgr
    # Downscale for cheap statistics
    small = cv2.resize(ref, (min(320, ref.shape[1]), min(180, ref.shape[0])), interpolation=cv2.INTER_AREA)
    b = small[:, :, 0].astype(np.float32)
    g = small[:, :, 1].astype(np.float32)
    r = small[:, :, 2].astype(np.float32)
    chroma_diff = float(np.mean(np.abs(b - g)) + np.mean(np.abs(g - r)))
    if chroma_diff < 10.0:
        return "ir_night"

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    room_median = float(np.median(gray))
    if frame_bgr is not None and room_median < 65.0:
        return "dark_color"
    if frame_bgr is None and room_median < 55.0 and estimate_clipping_ratio(crop_bgr) > 0.05:
        return "dark_color"
    return "day_color"


def _apply_gamma(img_bgr: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma curve (gamma > 1.0 darkens midtones/bloom halos while keeping peak contrast)."""
    lut = np.array([min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_bgr, lut)


def _upscale_if_small(img_bgr: np.ndarray, *, target_width: int = 960, max_scale: float = 3.0) -> np.ndarray:
    if target_width <= 0:
        return img_bgr
    h, w = img_bgr.shape[:2]
    if w >= target_width or w <= 0:
        return img_bgr
    scale = min(max_scale, target_width / float(w))
    if scale <= 1.05:
        return img_bgr
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def _unsharp_mask(img_bgr: np.ndarray, *, sigma: float = 1.1, amount: float = 0.45) -> np.ndarray:
    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigma)
    return cv2.addWeighted(img_bgr, 1.0 + amount, blur, -amount, 0)


def enhance_monitor_crop(
    crop_bgr: np.ndarray,
    *,
    frame_bgr: np.ndarray | None = None,
    mode: str = "auto",
    target_width: int = 960,
) -> tuple[np.ndarray, str]:
    """Enhance a cropped patient-monitor image adaptively for Gemini digit/waveform legibility.

    Returns (enhanced_bgr, resolved_mode).
    """
    chosen = (mode or "auto").strip().lower()
    if chosen not in VALID_ENHANCE_MODES:
        chosen = "auto"

    if chosen == "off":
        return _upscale_if_small(crop_bgr.copy(), target_width=target_width), "off"

    resolved = classify_monitor_lighting(crop_bgr, frame_bgr=frame_bgr) if chosen == "auto" else chosen
    interior = _interior_slice(crop_bgr)

    if resolved == "day_color":
        # Remove bright blue/cyan LCD backlight haze & ambient wash so digits and '--/--' pop cleanly.
        bg_med = np.percentile(interior.reshape(-1, 3), 50, axis=0).astype(np.float32)
        p995 = np.percentile(interior.reshape(-1, 3), 99.5, axis=0).astype(np.float32)

        if float(bg_med.max()) > 55.0:
            # Per-channel black-point pull proportional to the measured screen background haze.
            lo = np.where(
                bg_med > 120.0,
                bg_med * 0.98,
                np.where(bg_med > 45.0, bg_med * 0.94, bg_med * 0.60),
            )
            # Keep a minimum dynamic-range floor so powered-off/blank screens never turn into static.
            hi = np.maximum(p995, np.minimum(255.0, lo + 90.0))
            denom = np.maximum(hi - lo, 40.0)
            out = np.clip((crop_bgr.astype(np.float32) - lo) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            # Already dark screen background — gentle stretch only if dynamic range is compressed.
            p05 = np.percentile(interior.reshape(-1, 3), 5, axis=0).astype(np.float32)
            hi = np.maximum(p995, np.minimum(255.0, p05 + 100.0))
            denom = np.maximum(hi - p05, 80.0)
            out = np.clip((crop_bgr.astype(np.float32) - p05) / denom * 255.0, 0.0, 255.0).astype(np.uint8)

        out = _upscale_if_small(out, target_width=target_width)
        out = _unsharp_mask(out, sigma=1.1, amount=0.45)
        return out, resolved

    if resolved == "dark_color":
        # Dark room in color mode: tame luminous digit halos via gamma compression + gentle LAB CLAHE.
        out = _apply_gamma(crop_bgr, gamma=1.55)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        out = _upscale_if_small(out, target_width=target_width)
        out = _unsharp_mask(out, sigma=1.0, amount=0.25)
        return out, resolved

    # resolved == "ir_night":
    # Monochrome IR night vision: smooth sensor grain, darken bloom halos, avoid ringing-amplifying sharpen.
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=22, sigmaSpace=22)
    lut = np.array([min(255, int(round(((i / 255.0) ** 1.45) * 255.0))) for i in range(256)], dtype=np.uint8)
    darkened = cv2.LUT(smooth, lut)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    balanced = clahe.apply(darkened)
    out = cv2.cvtColor(balanced, cv2.COLOR_GRAY2BGR)
    out = _upscale_if_small(out, target_width=target_width)
    return out, resolved


class MonitorBoxTracker:
    """Tracks the last Gemini-located patient monitor box across frames via lightweight template matching.

    Avoids spending an extra Gemini call on every vitals poll while remaining pan/tilt-proof:
    if the camera pans away or someone blocks the monitor, template correlation drops below
    `min_score` and `locate()` returns None so Gemini falls back to full-frame discovery.
    """

    def __init__(self, *, work_width: int = 480, min_score: float = 0.55) -> None:
        self.work_width = work_width
        self.min_score = min_score
        self._last_box: list[int] | None = None
        self._template_gray: np.ndarray | None = None

    def _to_work_gray(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self.work_width / float(max(1, w)))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        small = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale

    def reset(self) -> None:
        self._last_box = None
        self._template_gray = None

    def update(self, frame_bgr: np.ndarray, monitor_box: Sequence[int] | None) -> None:
        """Store a fresh reference template from a verified Gemini monitor_box."""
        if not monitor_box or len(monitor_box) != 4:
            return
        gray, _ = self._to_work_gray(frame_bgr)
        gh, gw = gray.shape[:2]
        px = parse_norm_box_px(monitor_box, gw, gh)
        if px is None:
            return
        x1, y1, x2, y2 = px
        if (x2 - x1) < 16 or (y2 - y1) < 12:
            return
        tmpl = gray[y1:y2, x1:x2]
        if float(np.std(tmpl)) < 4.0:
            return
        self._last_box = [int(v) for v in monitor_box]
        self._template_gray = tmpl.copy()

    def locate(self, frame_bgr: np.ndarray) -> list[int] | None:
        """Return updated normalized [ymin, xmin, ymax, xmax] if monitor is still found, else None."""
        if self._template_gray is None or self._last_box is None:
            return None
        gray, _ = self._to_work_gray(frame_bgr)
        gh, gw = gray.shape[:2]
        th, tw = self._template_gray.shape[:2]
        if th >= gh or tw >= gw or th < 12 or tw < 16:
            return None
        res = cv2.matchTemplate(gray, self._template_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < self.min_score:
            return None
        mx, my = max_loc
        ymin = max(0, min(1000, int(round(my * 1000.0 / gh))))
        xmin = max(0, min(1000, int(round(mx * 1000.0 / gw))))
        ymax = max(0, min(1000, int(round((my + th) * 1000.0 / gh))))
        xmax = max(0, min(1000, int(round((mx + tw) * 1000.0 / gw))))
        if ymax <= ymin or xmax <= xmin:
            return None
        return [ymin, xmin, ymax, xmax]
