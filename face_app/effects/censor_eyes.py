"""Eyes censor effect implementation."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .base import Effect
from .utils import (
    apply_masked_effect,
    bar_region,
    blur_region,
    clamp_rect,
    create_oval_mask,
    expand_rect_norm_by_padding_frac,
    gaussian_blur_fast,
    pixelate_region,
    rect_from_landmarks_norm,
    rect_norm_to_px,
    solid_region,
)
from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket
from ..detection.landmark_indices import LEFT_EYE_IDX, RIGHT_EYE_IDX
from ..detection.types import FaceDetection
from ..tracking.face_tracker import TrackedFaceState

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


class CensorEyesEffect(Effect):
    """Censor left/right eye regions."""

    name = "CensorEyes"

    def apply(self, packet: FramePacket, ctx: FrameContext, state: PipelineState, controls) -> FramePacket:
        if cv2 is None:
            return packet

        frame = packet.frame_bgr
        height, width = frame.shape[:2]

        left_norm, right_norm = self._select_rects_norm(state, controls)
        if left_norm is None and right_norm is None:
            return packet

        method = str(getattr(controls, "censor_method", "blur"))

        rects_px = []
        for rect_norm in (left_norm, right_norm):
            if rect_norm is None:
                continue
            rect_px = map_norm_rect_to_output_px(rect_norm, packet)
            if rect_px is None:
                continue
            rect_px = clamp_rect(rect_px[0], rect_px[1], rect_px[2], rect_px[3], width, height)
            if rect_px is None:
                continue
            rects_px.append(rect_px)

        if not rects_px:
            return packet

        if method == "bar":
            bar_rect = _merge_rects(rects_px)
            if bar_rect is None:
                return packet

            bar_rect = _expand_vertical(bar_rect, 0.25)
            bar_rect = clamp_rect(bar_rect[0], bar_rect[1], bar_rect[2], bar_rect[3], width, height)
            if bar_rect is None:
                return packet

            bar_region(frame, bar_rect, (0, 0, 0))
            state.notes["censor_eyes_rects_px"] = [bar_rect]
            state.notes["censor_eyes_bar_rect_px"] = bar_rect
            state.notes["censor_eyes_shape"] = "rect"
            return packet

        for rect_px in rects_px:
            self._apply_censor(frame, rect_px, controls)

        state.notes["censor_eyes_rects_px"] = rects_px
        state.notes["censor_eyes_shape"] = str(getattr(controls, "censor_shape", "oval"))

        return packet

    def _apply_censor(self, frame: np.ndarray, rect: Tuple[int, int, int, int], controls) -> None:
        method = str(getattr(controls, "censor_method", "blur"))
        shape = str(getattr(controls, "censor_shape", "oval"))
        strength = float(getattr(controls, "censor_strength", 12.0))

        if shape == "oval":
            self._apply_oval(frame, rect, method, strength)
        else:
            self._apply_rect(frame, rect, method, strength)

    def _apply_rect(self, frame: np.ndarray, rect: Tuple[int, int, int, int], method: str, strength: float) -> None:
        if method == "pixelate":
            block = int(max(4, min(80, strength)))
            pixelate_region(frame, rect, block)
        elif method == "solid":
            solid_region(frame, rect, (0, 0, 0))
        elif method == "bar":
            bar_region(frame, rect, (0, 0, 0))
        else:
            sigma = max(0.0, min(40.0, strength))
            blur_region(frame, rect, sigma)

    def _apply_oval(self, frame: np.ndarray, rect: Tuple[int, int, int, int], method: str, strength: float) -> None:
        x, y, w, h = rect
        roi = frame[y : y + h, x : x + w]
        if roi.size == 0:
            return

        mask = create_oval_mask(w, h)
        if method == "pixelate":
            block = int(max(4, min(80, strength)))
            effected = roi.copy()
            pixelate_region(effected, (0, 0, w, h), block)
        elif method == "solid":
            effected = np.zeros_like(roi)
        elif method == "bar":
            effected = np.zeros_like(roi)
        else:
            sigma = max(0.0, min(40.0, strength))
            effected = gaussian_blur_fast(roi, sigma)

        if mask.dtype == np.uint8:
            cv2.copyTo(effected, mask, roi)
        else:
            blended = apply_masked_effect(roi, effected, mask)
            roi[:] = blended

    def _select_rects_norm(
        self,
        state: PipelineState,
        controls,
    ) -> tuple[Optional[Tuple[float, float, float, float]], Optional[Tuple[float, float, float, float]]]:
        tracked: Optional[TrackedFaceState] = state.tracked
        pad = float(getattr(controls, "censor_padding", 0.12))
        if tracked and tracked.valid:
            # Apply padding post-selection so it affects tracking + detections uniformly.
            left = expand_rect_norm_by_padding_frac(tracked.left_eye_rect_norm, pad)
            right = expand_rect_norm_by_padding_frac(tracked.right_eye_rect_norm, pad)
            return left, right

        detections = state.detections
        if not detections or not detections.faces:
            return None, None

        face = largest_face(detections.faces)
        if face is None:
            return None, None

        base_left = rect_from_landmarks_norm(face.landmarks_2d, LEFT_EYE_IDX, 0.0)
        base_right = rect_from_landmarks_norm(face.landmarks_2d, RIGHT_EYE_IDX, 0.0)
        # Apply padding after selecting base rects to avoid double-padding.
        left = expand_rect_norm_by_padding_frac(base_left, pad) if base_left else None
        right = expand_rect_norm_by_padding_frac(base_right, pad) if base_right else None
        return left, right


def map_norm_rect_to_output_px(
    rect_norm: Tuple[float, float, float, float],
    packet: FramePacket,
) -> Optional[Tuple[int, int, int, int]]:
    x, y, w, h = rect_norm
    src_w, src_h = packet.transform.src_size
    dst_w, dst_h = packet.transform.dst_size

    if packet.transform.crop_rect_px is None:
        return rect_norm_to_px(rect_norm, dst_w, dst_h)

    crop_x, crop_y, crop_w, crop_h = packet.transform.crop_rect_px
    if crop_w <= 0 or crop_h <= 0:
        return None

    abs_x = x * src_w
    abs_y = y * src_h
    abs_w = w * src_w
    abs_h = h * src_h

    out_x = (abs_x - crop_x) / crop_w * dst_w
    out_y = (abs_y - crop_y) / crop_h * dst_h
    out_w = abs_w / crop_w * dst_w
    out_h = abs_h / crop_h * dst_h

    return (int(out_x), int(out_y), int(out_w), int(out_h))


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


def _merge_rects(rects: list[Tuple[int, int, int, int]]) -> Optional[Tuple[int, int, int, int]]:
    if not rects:
        return None
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects)
    y1 = max(r[1] + r[3] for r in rects)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def _expand_vertical(rect: Tuple[int, int, int, int], factor: float) -> Tuple[int, int, int, int]:
    x, y, w, h = rect
    extra = int(h * factor)
    return (x, y - extra, w, h + extra * 2)
