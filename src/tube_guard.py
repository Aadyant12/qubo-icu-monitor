"""Pan/tilt-proof hybrid hand-to-tube guard (MediaPipe Pose + Localized Motion Trigger).

Why hybrid?
- Pure MediaPipe Pose works great on upright/unblanketed people, but often misses elderly patients
  lying horizontally under patterned blankets in IR night vision.
- Pure motion triggers on camera pan/tilt or a standing caregiver walking around.

This module combines both (0 Gemini API calls/day until triggered):
1. Pan/tilt & lighting-change immunity: ignores frames where >25% of pixels shift globally.
2. Caregiver masking: masks out detected upright/standing caregiver bounding boxes from motion.
3. Dual trigger -> sends a 3-frame burst to Gemini Vision for high-accuracy confirmation:
   (a) Body-relative pose trigger (if patient pose is detected and wrist approaches face/neck), OR
   (b) Sustained localized motion cluster (0.25%..15% of frame area persisting >= dwell_seconds),
       which reliably catches arm/mitt lifting even under blankets in night vision.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

# Standard MediaPipe 33-landmark indices
NOSE = 0
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_HIP = 23
RIGHT_HIP = 24


@dataclass
class PoseAssessment:
    poses_detected: int
    patient_found: bool
    hand_near_face: bool
    min_hand_face_ratio: float | None
    localized_motion_ratio: float
    camera_panned: bool
    dwell_sec: float
    should_verify_with_vlm: bool
    caregiver_detected: bool
    trigger_reason: str = ""
    debug_note: str = ""


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)


def _pose_bbox(lm: list[Any], pad: float = 0.05) -> tuple[float, float, float, float]:
    xs = [p.x for p in lm if getattr(p, "visibility", 1.0) > 0.3]
    ys = [p.y for p in lm if getattr(p, "visibility", 1.0) > 0.3]
    if not xs or not ys:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        max(0.0, min(xs) - pad),
        max(0.0, min(ys) - pad),
        min(1.0, max(xs) + pad),
        min(1.0, max(ys) + pad),
    )


def evaluate_landmarks(
    poses: list[Any],
    *,
    hand_to_face_ratio: float = 1.15,
    min_visibility: float = 0.35,
) -> tuple[bool, bool, float | None, list[tuple[float, float, float, float]], str]:
    """Identify reclining patient vs standing caregiver(s) and check wrist-to-face ratio.

    Returns:
        (patient_found, hand_near_face, best_ratio, caregiver_bboxes, debug_note)
    """
    if not poses:
        return False, False, None, [], "no poses detected"

    scored_candidates: list[tuple[float, Any, bool]] = []
    caregiver_bboxes: list[tuple[float, float, float, float]] = []

    for lm in poses:
        l_sh, r_sh = lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER]
        l_hip, r_hip = lm[LEFT_HIP], lm[RIGHT_HIP]
        nose = lm[NOSE]

        sh_mid = _midpoint((l_sh.x, l_sh.y), (r_sh.x, r_sh.y))
        hip_mid = _midpoint((l_hip.x, l_hip.y), (r_hip.x, r_hip.y))

        dx = abs(hip_mid[0] - sh_mid[0])
        dy = abs(hip_mid[1] - sh_mid[1])
        hip_vis = max(getattr(l_hip, "visibility", 1.0), getattr(r_hip, "visibility", 1.0))

        is_standing = hip_vis > 0.5 and dy > max(dx * 1.45, 0.14) and (nose.y < sh_mid[1] < hip_mid[1])
        if is_standing:
            caregiver_bboxes.append(_pose_bbox(lm, pad=0.06))
            recline_score = -1.0
        else:
            head_vis = getattr(nose, "visibility", 1.0)
            sh_vis = (getattr(l_sh, "visibility", 1.0) + getattr(r_sh, "visibility", 1.0)) * 0.5
            recline_score = head_vis + sh_vis + (0.5 if dx >= dy * 0.6 else 0.0)
        scored_candidates.append((recline_score, lm, is_standing))

    reclining = [c for c in scored_candidates if not c[2]]
    if not reclining:
        return False, False, None, caregiver_bboxes, "only upright caregiver pose visible"

    reclining.sort(key=lambda item: item[0], reverse=True)
    patient_lm = reclining[0][1]

    l_sh, r_sh = patient_lm[LEFT_SHOULDER], patient_lm[RIGHT_SHOULDER]
    nose = patient_lm[NOSE]
    m_l, m_r = patient_lm[MOUTH_LEFT], patient_lm[MOUTH_RIGHT]

    sh_width = _dist((l_sh.x, l_sh.y), (r_sh.x, r_sh.y))
    if sh_width < 0.03:
        return True, False, None, caregiver_bboxes, "shoulder width too small/occluded"

    sh_mid = _midpoint((l_sh.x, l_sh.y), (r_sh.x, r_sh.y))
    mouth_mid = _midpoint((m_l.x, m_l.y), (m_r.x, m_r.y))
    face_anchors = [(nose.x, nose.y), mouth_mid, sh_mid]

    hand_points = [
        patient_lm[LEFT_WRIST],
        patient_lm[RIGHT_WRIST],
        patient_lm[LEFT_INDEX],
        patient_lm[RIGHT_INDEX],
    ]

    best_ratio: float | None = None
    for pt in hand_points:
        vis = getattr(pt, "visibility", 1.0)
        if vis < min_visibility:
            continue
        min_d = min(_dist((pt.x, pt.y), anchor) for anchor in face_anchors)
        ratio = min_d / sh_width
        if best_ratio is None or ratio < best_ratio:
            best_ratio = ratio

    if best_ratio is None:
        return True, False, None, caregiver_bboxes, "patient hands occluded/under blanket"

    near = best_ratio <= hand_to_face_ratio
    note = f"hand_face_ratio={best_ratio:.2f} (threshold={hand_to_face_ratio:.2f})"
    return True, near, best_ratio, caregiver_bboxes, note


def compute_masked_motion(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    caregiver_bboxes: list[tuple[float, float, float, float]],
    *,
    pixel_diff_threshold: int = 24,
    global_pan_ratio: float = 0.25,
) -> tuple[float, bool]:
    """Compute localized motion fraction outside upright caregiver bboxes.

    Returns:
        (localized_motion_ratio, camera_panned)
    """
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 0.0, False

    diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(diff, pixel_diff_threshold, 255, cv2.THRESH_BINARY)

    total_pixels = float(thresh.shape[0] * thresh.shape[1])
    raw_ratio = float(np.count_nonzero(thresh)) / total_pixels
    if raw_ratio >= global_pan_ratio:
        # Whole frame shifted (camera rotated or lights switched on/off).
        return raw_ratio, True

    # Mask out standing/walking caregiver bounding boxes so their movement doesn't trigger alerts.
    h, w = thresh.shape
    for x1, y1, x2, y2 in caregiver_bboxes:
        px1, py1 = int(x1 * w), int(y1 * h)
        px2, py2 = int(x2 * w), int(y2 * h)
        thresh[py1:py2, px1:px2] = 0

    # Morphological open removes tiny IR sensor speckle while preserving arm/hand motion blobs.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    masked_ratio = float(np.count_nonzero(cleaned)) / total_pixels
    return masked_ratio, False


class TubeGuard:
    """Pan/tilt-proof local tracker combining MediaPipe Pose and caregiver-masked motion."""

    def __init__(
        self,
        *,
        hand_to_face_ratio: float = 1.15,
        dwell_seconds: float = 2.5,
        alert_cooldown_sec: int = 120,
        min_motion_ratio: float = 0.0025,
        max_motion_ratio: float = 0.15,
        use_pose: bool = True,
        model_path: Path | None = None,
    ) -> None:
        self.hand_to_face_ratio = hand_to_face_ratio
        self.dwell_seconds = dwell_seconds
        self.alert_cooldown_sec = alert_cooldown_sec
        self.min_motion_ratio = min_motion_ratio
        self.max_motion_ratio = max_motion_ratio

        self._landmarker = None
        if use_pose and HAS_MEDIAPIPE:
            from src.models import ensure_pose_model

            resolved_model = model_path or ensure_pose_model()
            base_opts = mp_python.BaseOptions(model_asset_path=str(resolved_model))
            options = mp_vision.PoseLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=3,
                min_pose_detection_confidence=0.35,
                min_pose_presence_confidence=0.35,
                min_tracking_confidence=0.35,
            )
            self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        else:
            print("[INFO] TubeGuard running in lightweight OpenCV motion mode (Android/Termux compatible).")

        self._prev_gray: np.ndarray | None = None
        self._active_since: float | None = None
        self._last_verify_ts: float = 0.0

    def process_frame(self, frame_bgr: np.ndarray, *, now: float | None = None) -> PoseAssessment:
        """Analyze one BGR video frame for either hand-near-face pose OR sustained bed motion."""
        ts = now if now is not None else time.time()

        # 1. Pose detection when MediaPipe is installed (macOS / Linux); skipped on Termux.
        if self._landmarker is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            poses = list(result.pose_landmarks or [])
            patient_found, near, ratio, caregiver_bboxes, pose_note = evaluate_landmarks(
                poses,
                hand_to_face_ratio=self.hand_to_face_ratio,
            )
        else:
            poses = []
            patient_found, near, ratio, caregiver_bboxes, pose_note = (
                False,
                False,
                None,
                [],
                "motion-only mode",
            )

        # 2. Downscaled grayscale motion (works reliably on blanketed patients in IR night vision)
        small = cv2.resize(frame_bgr, (480, 270), interpolation=cv2.INTER_AREA)
        curr_gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
        motion_ratio, panned = compute_masked_motion(self._prev_gray, curr_gray, caregiver_bboxes)
        self._prev_gray = curr_gray

        if panned:
            self._active_since = None
            return PoseAssessment(
                poses_detected=len(poses),
                patient_found=patient_found,
                hand_near_face=False,
                min_hand_face_ratio=ratio,
                localized_motion_ratio=motion_ratio,
                camera_panned=True,
                dwell_sec=0.0,
                should_verify_with_vlm=False,
                caregiver_detected=bool(caregiver_bboxes),
                debug_note=f"camera pan/light shift ignored (delta={motion_ratio:.2%})",
            )

        motion_triggered = self.min_motion_ratio <= motion_ratio <= self.max_motion_ratio
        is_active = near or motion_triggered

        if is_active:
            if self._active_since is None:
                self._active_since = ts
            dwell = ts - self._active_since
        else:
            self._active_since = None
            dwell = 0.0

        should_verify = (
            is_active
            and dwell >= self.dwell_seconds
            and (ts - self._last_verify_ts) >= self.alert_cooldown_sec
        )
        reason = ""
        if should_verify:
            self._last_verify_ts = ts
            self._active_since = None
            reason = "pose_hand_near_face" if near else f"localized_bed_motion({motion_ratio:.2%})"

        note = f"{pose_note}; masked_motion={motion_ratio:.2%}"
        return PoseAssessment(
            poses_detected=len(poses),
            patient_found=patient_found,
            hand_near_face=near,
            min_hand_face_ratio=ratio,
            localized_motion_ratio=motion_ratio,
            camera_panned=False,
            dwell_sec=dwell,
            should_verify_with_vlm=should_verify,
            caregiver_detected=bool(caregiver_bboxes),
            trigger_reason=reason,
            debug_note=note,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
