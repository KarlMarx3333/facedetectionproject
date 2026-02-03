"""Mouth censor effect implementation."""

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
from ..detection.landmark_indices import MOUTH_IDX
from ..detection.types import FaceDetection
from ..tracking.face_tracker import TrackedFaceState

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


class CensorMouthEffect(Effect):
    """Censor mouth region."""

    name = "CensorMouth"

    def apply(self, packet: FramePacket, ctx: FrameContext, state: PipelineState, controls) -> FramePacket:
        if cv2 is None:
            return packet

        frame = packet.frame_bgr
        height, width = frame.shape[:2]

        rect_norm = self._select_rect_norm(state, controls)
        if rect_norm is None:
            return packet

        rect_px = map_norm_rect_to_output_px(rect_norm, packet)
        if rect_px is None:
            return packet
        rect_px = clamp_rect(rect_px[0], rect_px[1], rect_px[2], rect_px[3], width, height)
        if rect_px is None:
            return packet

        method = str(getattr(controls, "censor_method", "blur"))
        shape = str(getattr(controls, "censor_shape", "oval"))
        strength = float(getattr(controls, "censor_strength", 12.0))

        if shape == "oval":
            self._apply_oval(frame, rect_px, method, strength)
        else:
            self._apply_rect(frame, rect_px, method, strength)

        state.notes["censor_mouth_rect_px"] = rect_px
        state.notes["censor_mouth_shape"] = shape

        return packet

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

    def _select_rect_norm(self, state: PipelineState, controls) -> Optional[Tuple[float, float, float, float]]:
        tracked: Optional[TrackedFaceState] = state.tracked
        pad = float(getattr(controls, "censor_padding", 0.12))
        if tracked and tracked.valid:
            # Apply padding post-selection so it affects tracking + detections uniformly.
            return expand_rect_norm_by_padding_frac(tracked.mouth_rect_norm, pad)

        detections = state.detections
        if not detections or not detections.faces:
            return None

        face = largest_face(detections.faces)
        if face is None:
            return None

        base = rect_from_landmarks_norm(face.landmarks_2d, MOUTH_IDX, 0.0)
        # Apply padding after selecting base rect to avoid double-padding.
        if base is None:
            return None
        return expand_rect_norm_by_padding_frac(base, pad)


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
