"""Mouth censor effect implementation."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .base import Effect
from .utils import apply_effect_in_poly
from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket
from ..detection.landmark_indices import (
    MOUTH_BOTTOM_IDX,
    MOUTH_IDX,
    MOUTH_LEFT_IDX,
    MOUTH_RIGHT_IDX,
    MOUTH_TOP_IDX,
)
from ..detection.types import FaceDetection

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

        face = self._select_face(state)
        if face is None:
            return packet

        method = str(getattr(controls, "censor_method", "blur"))
        if method == "bar":
            method = "solid"
        strength = float(getattr(controls, "censor_strength", 12.0))
        pad = float(getattr(controls, "censor_padding", 0.12))

        poly, bbox = build_mouth_poly(face.landmarks_2d, packet, pad)
        if poly is None:
            return packet

        apply_effect_in_poly(frame, poly, method, strength, (0, 0, 0))

        if bbox is not None:
            state.notes["censor_mouth_rect_px"] = bbox
            state.notes["censor_mouth_shape"] = "rect"

        return packet

    def _select_face(self, state: PipelineState) -> Optional[FaceDetection]:
        detections = state.detections
        if not detections or not detections.faces:
            return None
        if state.tracked and state.tracked.valid:
            idx = state.tracked.face_index
            if 0 <= idx < len(detections.faces):
                return detections.faces[idx]
        return largest_face(detections.faces)


def map_norm_point_to_output_px(
    x_norm: float,
    y_norm: float,
    packet: FramePacket,
) -> Optional[Tuple[float, float]]:
    src_w, src_h = packet.transform.src_size
    dst_w, dst_h = packet.transform.dst_size

    if packet.transform.crop_rect_px is None:
        return (x_norm * dst_w, y_norm * dst_h)

    crop_x, crop_y, crop_w, crop_h = packet.transform.crop_rect_px
    if crop_w <= 0 or crop_h <= 0:
        return None

    abs_x = x_norm * src_w
    abs_y = y_norm * src_h

    out_x = (abs_x - crop_x) / crop_w * dst_w
    out_y = (abs_y - crop_y) / crop_h * dst_h

    return (out_x, out_y)


def build_mouth_poly(
    landmarks: list[Tuple[float, float]],
    packet: FramePacket,
    pad: float,
) -> tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    anchor_indices = (MOUTH_LEFT_IDX, MOUTH_RIGHT_IDX, MOUTH_TOP_IDX, MOUTH_BOTTOM_IDX)
    if not all(0 <= idx < len(landmarks) for idx in anchor_indices):
        return build_mouth_poly_from_many_points(landmarks, packet, pad)

    left = map_norm_point_to_output_px(
        landmarks[MOUTH_LEFT_IDX][0], landmarks[MOUTH_LEFT_IDX][1], packet
    )
    right = map_norm_point_to_output_px(
        landmarks[MOUTH_RIGHT_IDX][0], landmarks[MOUTH_RIGHT_IDX][1], packet
    )
    top = map_norm_point_to_output_px(
        landmarks[MOUTH_TOP_IDX][0], landmarks[MOUTH_TOP_IDX][1], packet
    )
    bottom = map_norm_point_to_output_px(
        landmarks[MOUTH_BOTTOM_IDX][0], landmarks[MOUTH_BOTTOM_IDX][1], packet
    )
    if left is None or right is None or top is None or bottom is None:
        return build_mouth_poly_from_many_points(landmarks, packet, pad)

    x0 = min(left[0], right[0])
    x1 = max(left[0], right[0])
    y0 = min(top[1], bottom[1])
    y1 = max(top[1], bottom[1])

    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    pad_px = pad * max(w, h)
    x0 -= pad_px
    x1 += pad_px
    y0 -= pad_px
    y1 += pad_px

    dst_w, dst_h = packet.transform.dst_size
    if dst_w <= 0 or dst_h <= 0:
        return build_mouth_poly_from_many_points(landmarks, packet, pad)

    x0 = max(0.0, min(float(dst_w - 1), x0))
    y0 = max(0.0, min(float(dst_h - 1), y0))
    x1 = max(x0 + 1.0, min(float(dst_w), x1))
    y1 = max(y0 + 1.0, min(float(dst_h), y1))

    rect_x = int(round(x0))
    rect_y = int(round(y0))
    rect_w = max(1, int(round(x1 - x0)))
    rect_h = max(1, int(round(y1 - y0)))
    rect = (rect_x, rect_y, rect_w, rect_h)
    poly = _rect_to_poly(rect)
    return poly, rect


def build_mouth_poly_from_many_points(
    landmarks: list[Tuple[float, float]],
    packet: FramePacket,
    pad: float,
) -> tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    points = _map_points(landmarks, MOUTH_IDX, packet)
    if not points:
        return None, None

    cx, cy = _mean_point(points)
    dx = [abs(p[0] - cx) for p in points]
    dy = [abs(p[1] - cy) for p in points]
    half_w = max(dx) if dx else 0.0
    half_h = max(dy) if dy else 0.0

    max_dim = max(half_w, half_h, 1.0)
    half_w += pad * max_dim
    half_h += pad * max_dim

    x0 = int(round(cx - half_w))
    y0 = int(round(cy - half_h))
    w = int(round(half_w * 2.0))
    h = int(round(half_h * 2.0))
    rect = (x0, y0, w, h)
    poly = _rect_to_poly(rect)
    return poly, rect


def _map_points(
    landmarks: list[Tuple[float, float]],
    indices: list[int],
    packet: FramePacket,
) -> list[Tuple[float, float]]:
    points: list[Tuple[float, float]] = []
    for idx in indices:
        if 0 <= idx < len(landmarks):
            pt = map_norm_point_to_output_px(landmarks[idx][0], landmarks[idx][1], packet)
            if pt is not None:
                points.append(pt)
    return points


def _mean_point(points: list[Tuple[float, float]]) -> Tuple[float, float]:
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    return (sx / len(points), sy / len(points))


def _rect_to_poly(rect: Tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = rect
    return np.array(
        [
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h],
        ],
        dtype=np.int32,
    )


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
