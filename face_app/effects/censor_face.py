"""Face censor effect implementation."""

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
    gaussian_blur_fast,
    pixelate_region,
    solid_region,
)
from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket
from ..detection.types import FaceDetection
from ..tracking.face_tracker import TrackedFaceState

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


class CensorFaceEffect(Effect):
    """Censor the primary face region."""

    name = "CensorFace"

    def apply(self, packet: FramePacket, ctx: FrameContext, state: PipelineState, controls) -> FramePacket:
        if cv2 is None:
            return packet

        frame = packet.frame_bgr
        height, width = frame.shape[:2]

        bbox_norm = self._select_bbox_norm(state)
        if bbox_norm is None:
            return packet

        rect_px = self._bbox_norm_to_output_px(bbox_norm, packet)
        if rect_px is None:
            return packet

        x, y, w, h = rect_px
        pad = float(getattr(controls, "censor_padding", 0.12))
        pad_x = int(w * pad)
        pad_y = int(h * pad)
        x -= pad_x
        y -= pad_y
        w += pad_x * 2
        h += pad_y * 2

        rect = clamp_rect(x, y, w, h, width, height)
        if rect is None:
            return packet

        method = str(getattr(controls, "censor_method", "blur"))
        shape = str(getattr(controls, "censor_shape", "oval"))
        strength = float(getattr(controls, "censor_strength", 12.0))

        if shape == "oval":
            self._apply_oval(frame, rect, method, strength)
        else:
            self._apply_rect(frame, rect, method, strength)

        state.notes["censor_face_rect_px"] = rect
        state.notes["censor_face_method"] = method
        state.notes["censor_face_shape"] = shape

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

    def _select_bbox_norm(self, state: PipelineState) -> Optional[Tuple[float, float, float, float]]:
        tracked: Optional[TrackedFaceState] = state.tracked
        if tracked and tracked.valid:
            return tracked.bbox_norm

        detections = state.detections
        if detections and detections.faces:
            face = largest_face(detections.faces)
            if face:
                return face.bbox_norm
        return None

    def _bbox_norm_to_output_px(
        self,
        bbox_norm: Tuple[float, float, float, float],
        packet: FramePacket,
    ) -> Optional[Tuple[int, int, int, int]]:
        x, y, w, h = bbox_norm
        src_w, src_h = packet.transform.src_size
        dst_w, dst_h = packet.transform.dst_size

        if packet.transform.crop_rect_px is None:
            x_px = int(x * dst_w)
            y_px = int(y * dst_h)
            w_px = int(w * dst_w)
            h_px = int(h * dst_h)
            return (x_px, y_px, w_px, h_px)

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
