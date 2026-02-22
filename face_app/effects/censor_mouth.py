"""Mouth censor effect implementation."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .base import Effect
from .utils import apply_effect_in_poly
from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket
from ..detection.landmark_indices import (
    MOUTH_IDX,
    MOUTH_LEFT_IDX,
    MOUTH_RIGHT_IDX,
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
    if cv2 is None:
        return None, None

    points = _map_points(landmarks, MOUTH_IDX, packet)
    if not points:
        return None, None

    anchor_indices = (MOUTH_LEFT_IDX, MOUTH_RIGHT_IDX)
    if not all(0 <= idx < len(landmarks) for idx in anchor_indices):
        return build_mouth_poly_from_many_points(landmarks, packet, pad)

    left = map_norm_point_to_output_px(
        landmarks[MOUTH_LEFT_IDX][0], landmarks[MOUTH_LEFT_IDX][1], packet
    )
    right = map_norm_point_to_output_px(
        landmarks[MOUTH_RIGHT_IDX][0], landmarks[MOUTH_RIGHT_IDX][1], packet
    )
    if left is None or right is None:
        return build_mouth_poly_from_many_points(landmarks, packet, pad)

    dx = right[0] - left[0]
    dy = right[1] - left[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return build_mouth_poly_from_many_points(landmarks, packet, pad)

    ux = dx / dist
    uy = dy / dist
    mid = _mean_point(points)
    return _build_oriented_mouth_poly(points, mid, ux, uy, pad)


def build_mouth_poly_from_many_points(
    landmarks: list[Tuple[float, float]],
    packet: FramePacket,
    pad: float,
) -> tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    if cv2 is None:
        return None, None

    points = _map_points(landmarks, MOUTH_IDX, packet)
    if not points:
        return None, None

    mid = _mean_point(points)
    axis = _principal_axis(points)
    if axis is None:
        return _fallback_mouth_poly(points, pad)

    return _build_oriented_mouth_poly(points, mid, axis[0], axis[1], pad)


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


def _principal_axis(points: list[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    if len(points) < 2:
        return None

    pts = np.asarray(points, dtype=np.float32)
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    ux = float(axis[0])
    uy = float(axis[1])
    norm = math.hypot(ux, uy)
    if norm < 1e-6:
        return _axis_from_farthest_pair(points)
    return (ux / norm, uy / norm)


def _axis_from_farthest_pair(points: list[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    if len(points) < 2:
        return None

    best_dx = 0.0
    best_dy = 0.0
    best_d2 = 0.0
    for i in range(len(points) - 1):
        x0, y0 = points[i]
        for j in range(i + 1, len(points)):
            dx = points[j][0] - x0
            dy = points[j][1] - y0
            d2 = dx * dx + dy * dy
            if d2 > best_d2:
                best_d2 = d2
                best_dx = dx
                best_dy = dy

    if best_d2 < 1.0:
        return None

    norm = math.hypot(best_dx, best_dy)
    if norm < 1e-6:
        return None
    return (best_dx / norm, best_dy / norm)


def _build_oriented_mouth_poly(
    points: list[Tuple[float, float]],
    mid: Tuple[float, float],
    ux: float,
    uy: float,
    pad: float,
) -> tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    if cv2 is None:
        return None, None

    norm = math.hypot(ux, uy)
    if norm < 1e-6:
        return _fallback_mouth_poly(points, pad)

    ux /= norm
    uy /= norm
    vx, vy = -uy, ux

    half_w = max(abs((p[0] - mid[0]) * ux + (p[1] - mid[1]) * uy) for p in points)
    half_h = max(abs((p[0] - mid[0]) * vx + (p[1] - mid[1]) * vy) for p in points)

    width = 2.0 * half_w * 1.10
    height = 2.0 * half_h * 1.35

    width = max(width, 8.0)
    height = max(height, max(6.0, width * 0.18))

    pad_x = pad * width
    pad_y = pad * height * 1.2
    width = max(1.0, width + pad_x * 2.0)
    height = max(1.0, height + pad_y * 2.0)

    angle_deg = math.degrees(math.atan2(uy, ux))
    rect = ((float(mid[0]), float(mid[1])), (width, height), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    bbox = cv2.boundingRect(box)
    return box, bbox


def _fallback_mouth_poly(
    points: list[Tuple[float, float]],
    pad: float,
) -> tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    if cv2 is None:
        return None, None
    if not points:
        return None, None

    mid = _mean_point(points)
    pts = np.asarray(points, dtype=np.float32)
    _, _, w, h = cv2.boundingRect(pts)

    width = max(float(w), 8.0)
    height = max(float(h), max(6.0, width * 0.18))

    pad_x = pad * width
    pad_y = pad * height * 1.2
    width = max(1.0, width + pad_x * 2.0)
    height = max(1.0, height + pad_y * 2.0)

    rect_x = int(round(mid[0] - width * 0.5))
    rect_y = int(round(mid[1] - height * 0.5))
    rect_w = max(1, int(round(width)))
    rect_h = max(1, int(round(height)))
    rect = (rect_x, rect_y, rect_w, rect_h)
    poly = _rect_to_poly(rect)
    return poly, rect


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
