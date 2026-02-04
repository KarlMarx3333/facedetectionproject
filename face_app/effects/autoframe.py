"""Auto-frame effect implementation."""

from __future__ import annotations

import math
from typing import Optional, Tuple

from .base import Effect
from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket
from ..detection.types import FaceDetection
from ..tracking.face_tracker import TrackedFaceState

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


class AutoframeEffect(Effect):
    """Auto-frame effect with smooth crop/zoom and deadzone."""

    name = "Autoframe"

    def __init__(self) -> None:
        self._have_state = False
        self._cx_px = 0.0
        self._cy_px = 0.0
        self._cw_px = 0.0
        self._ch_px = 0.0
        self._last_face_ms: Optional[int] = None

    def apply(self, packet: FramePacket, ctx: FrameContext, state: PipelineState, controls) -> FramePacket:
        if cv2 is None:
            return packet

        dt = clamp(ctx.dt, 0.0, 0.05)
        frame = packet.frame_bgr
        height, width = frame.shape[:2]
        min_dim = float(min(width, height))

        target_info = self._select_target_info(state, ctx, controls)
        target_norm, face_visible, hold_center = target_info

        if target_norm is None:
            if self._have_state:
                target_x = self._cx_px
                target_y = self._cy_px
            else:
                target_x = width * 0.5
                target_y = height * 0.5
        else:
            target_x = target_norm[0] * width
            target_y = target_norm[1] * height

        offset_x = float(getattr(controls, "autoframe_offset_x", 0.0))
        offset_y = float(getattr(controls, "autoframe_offset_y", 0.0))
        target_x += offset_x * width
        target_y += offset_y * height

        zoom = max(1.0, float(getattr(controls, "autoframe_zoom", 1.0)))
        if not face_visible and not hold_center:
            zoom = 1.0

        out_ar = float(width) / float(height)
        req_w = width / zoom
        req_h = height / zoom

        if req_w / max(1e-6, req_h) > out_ar:
            desired_cw = req_w
            desired_ch = req_w / out_ar
        else:
            desired_ch = req_h
            desired_cw = req_h * out_ar

        follow_speed_raw = float(getattr(controls, "autoframe_follow_speed", 0.25))
        zoom_speed_raw = float(getattr(controls, "autoframe_zoom_speed", 0.20))
        deadzone = clamp(float(getattr(controls, "autoframe_deadzone", 0.1)), 0.0, 0.5)

        if not self._have_state:
            self._cx_px = target_x
            self._cy_px = target_y
            self._cw_px = desired_cw
            self._ch_px = desired_ch
            self._have_state = True

        dz_w = self._cw_px * deadzone
        dz_h = self._ch_px * deadzone
        dz_x0 = self._cx_px - dz_w * 0.5
        dz_y0 = self._cy_px - dz_h * 0.5
        dz_x1 = dz_x0 + dz_w
        dz_y1 = dz_y0 + dz_h

        desired_cx = self._cx_px if hold_center else target_x
        desired_cy = self._cy_px if hold_center else target_y

        if not hold_center:
            if dz_x0 <= target_x <= dz_x1 and dz_y0 <= target_y <= dz_y1:
                desired_cx = self._cx_px
                desired_cy = self._cy_px

        k_center, max_center_px_s = speed_to_params(
            follow_speed_raw,
            min_tau=0.08,
            max_tau=4.0,
            min_speed=0.15 * min_dim,
            max_speed=6.0 * min_dim,
            gamma=1.8,
        )
        k_zoom, max_size_px_s = speed_to_params(
            zoom_speed_raw,
            min_tau=0.10,
            max_tau=6.0,
            min_speed=0.10 * min_dim,
            max_speed=4.0 * min_dim,
            gamma=1.8,
        )

        self._cx_px = smooth_with_speed_limit_scalar(self._cx_px, desired_cx, k_center, max_center_px_s, dt)
        self._cy_px = smooth_with_speed_limit_scalar(self._cy_px, desired_cy, k_center, max_center_px_s, dt)
        self._cw_px = smooth_with_speed_limit_scalar(self._cw_px, desired_cw, k_zoom, max_size_px_s, dt)
        self._ch_px = smooth_with_speed_limit_scalar(self._ch_px, desired_ch, k_zoom, max_size_px_s, dt)

        min_size = 64.0
        self._cw_px = clamp(self._cw_px, min_size, float(width))
        self._ch_px = clamp(self._ch_px, min_size, float(height))

        cur_ar = self._cw_px / max(1e-6, self._ch_px)
        if abs(cur_ar - out_ar) > 1e-3:
            self._ch_px = self._cw_px / out_ar

        cw = clamp(self._cw_px, 1.0, float(width))
        ch = clamp(self._ch_px, 1.0, float(height))

        cx = clamp(self._cx_px, cw * 0.5, width - cw * 0.5)
        cy = clamp(self._cy_px, ch * 0.5, height - ch * 0.5)

        # Final crop size (in source pixels)
        crop_w = int(round(cw))
        crop_h = int(round(ch))
        crop_w = int(clamp(crop_w, 2, width))
        crop_h = int(clamp(crop_h, 2, height))

        # Clamp center so crop stays fully inside the frame
        cx = clamp(self._cx_px, crop_w * 0.5, width - crop_w * 0.5)
        cy = clamp(self._cy_px, crop_h * 0.5, height - crop_h * 0.5)

        # Subpixel crop around (cx, cy) then resize back to output size
        crop = cv2.getRectSubPix(frame, (crop_w, crop_h), (float(cx), float(cy)))
        warped = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
        packet.frame_bgr = warped

        if packet.transform is not None:
            x0 = int(round(cx - crop_w * 0.5))
            y0 = int(round(cy - crop_h * 0.5))
            x0 = int(clamp(x0, 0, width - crop_w))
            y0 = int(clamp(y0, 0, height - crop_h))
            packet.transform.crop_rect_px = (x0, y0, crop_w, crop_h)

        state.notes["autoframe_target_norm"] = (target_x / width, target_y / height)
        state.notes["autoframe_deadzone_norm"] = (
            clamp01(dz_x0 / width),
            clamp01(dz_y0 / height),
            clamp01(dz_w / width),
            clamp01(dz_h / height),
        )
        if packet.transform and packet.transform.crop_rect_px:
            crop_x, crop_y, crop_w, crop_h = packet.transform.crop_rect_px
            state.notes["autoframe_crop_norm"] = (
                clamp01(crop_x / width),
                clamp01(crop_y / height),
                clamp01(crop_w / width),
                clamp01(crop_h / height),
            )
        state.notes["autoframe_ar_out"] = out_ar
        state.notes["autoframe_ar_crop"] = float(crop_w) / max(1.0, float(crop_h))
        state.notes["autoframe_zoom_setting"] = float(getattr(controls, "autoframe_zoom", 1.0))
        state.notes["autoframe_zoom_active"] = float(zoom)
        state.notes["autoframe_crop_px"] = (int(crop_w), int(crop_h))
        state.notes["autoframe_zoom_actual"] = float(width / max(1.0, crop_w))

        return packet

    def _select_target_info(
        self,
        state: PipelineState,
        ctx: FrameContext,
        controls,
    ) -> Tuple[Optional[Tuple[float, float]], bool, bool]:
        tracked: Optional[TrackedFaceState] = state.tracked
        now_ms = ctx.now_ms

        prefer_nose = getattr(controls, "autoframe_target", "center") == "nose"
        if prefer_nose:
            nose = nose_from_state(state)
            if nose is not None:
                self._last_face_ms = now_ms
                return nose, True, False

        if tracked and tracked.valid:
            self._last_face_ms = now_ms
            return tracked.center_norm, True, False

        detections = state.detections
        if detections and detections.faces:
            face = largest_face(detections.faces)
            if face:
                self._last_face_ms = now_ms
                return center_from_bbox(face.bbox_norm), True, False

        if self._last_face_ms is not None and ctx_recent(self._last_face_ms, now_ms, 400):
            return None, False, True

        return (0.5, 0.5), False, False


def largest_face(faces: list[FaceDetection]) -> Optional[FaceDetection]:
    if not faces:
        return None
    best = faces[0]
    best_area = -1.0
    for face in faces:
        _, _, w, h = face.bbox_norm
        area = w * h
        if area > best_area:
            best_area = area
            best = face
    return best


def center_from_bbox(bbox_norm: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x, y, w, h = bbox_norm
    return (x + w * 0.5, y + h * 0.5)


def nose_from_state(state: PipelineState) -> Optional[Tuple[float, float]]:
    detections = state.detections
    if not detections or not detections.faces:
        return None

    face_index = None
    if state.tracked and state.tracked.valid:
        if 0 <= state.tracked.face_index < len(detections.faces):
            face_index = state.tracked.face_index

    if face_index is None:
        face = largest_face(detections.faces)
    else:
        face = detections.faces[face_index]

    if not face.landmarks_2d:
        return None

    nose_idx = 1
    if nose_idx < len(face.landmarks_2d):
        return face.landmarks_2d[nose_idx]
    return None


def smooth_alpha(k: float, dt: float) -> float:
    if dt <= 0:
        return 0.0
    return 1.0 - math.exp(-k * dt)


def smooth_alpha_from_speed(speed: float, dt: float, fps_ref: float = 60.0) -> float:
    """
    Convert a normalized smoothing speed in [0..1] into a dt-based alpha.

    Interpretation: `speed` is the per-frame smoothing amount at fps_ref.
    """
    if dt <= 0.0:
        return 0.0
    s = clamp(speed, 0.0, 1.0)
    if s >= 1.0:
        return 1.0
    if s <= 0.0:
        return 0.0
    return 1.0 - (1.0 - s) ** (dt * fps_ref)


def coerce_speed_value(value: float, fps_ref: float = 60.0) -> float:
    """
    Backward-compat:
    - New format: value in [0..1] is a normalized speed.
    - Old format: value > 1 treated as exponential smoothing k.
    """
    v = float(value)
    if v <= 1.0:
        return clamp(v, 0.0, 1.0)
    k = v
    return clamp(1.0 - math.exp(-k * (1.0 / fps_ref)), 0.0, 1.0)


def speed_to_params(
    speed_01: float,
    min_tau: float,
    max_tau: float,
    min_speed: float,
    max_speed: float,
    gamma: float,
) -> tuple[float, float]:
    s = clamp(speed_01, 0.1, 1.0)
    u = (s - 0.1) / 0.9
    u = u**gamma
    tau = (max_tau * (1.0 - u)) + (min_tau * u)
    k = 1.0 / max(1e-3, tau)
    max_spd = (min_speed * (1.0 - u)) + (max_speed * u)
    return k, max_spd


def exp_smooth_scalar(cur: float, tgt: float, k: float, dt: float) -> float:
    if dt <= 0.0:
        return cur
    a = 1.0 - math.exp(-k * dt)
    return cur + (tgt - cur) * a


def clamp_step_scalar(cur: float, tgt: float, max_speed: float, dt: float) -> float:
    if dt <= 0.0:
        return cur
    max_step = max_speed * dt
    d = clamp(tgt - cur, -max_step, max_step)
    return cur + d


def smooth_with_speed_limit_scalar(cur: float, tgt: float, k: float, max_speed: float, dt: float) -> float:
    interim = clamp_step_scalar(cur, tgt, max_speed, dt)
    return exp_smooth_scalar(cur, interim, k, dt)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def clamp01(value: float) -> float:
    return clamp(value, 0.0, 1.0)


def ctx_recent(last_ms: int, now_ms: int, grace_ms: int) -> bool:
    return 0 <= (now_ms - last_ms) <= grace_ms
