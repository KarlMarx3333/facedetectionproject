"""Eyes censor effect implementation."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .base import Effect
from .utils import apply_effect_in_poly
from ..core.pipeline_state import PipelineState
from ..core.pipeline_types import FrameContext, FramePacket
from ..detection.landmark_indices import LEFT_EYE_IDX, RIGHT_EYE_IDX
from ..detection.types import FaceDetection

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

        face = self._select_face(state)
        if face is None:
            return packet

        method = str(getattr(controls, "censor_method", "blur"))
        if method == "bar":
            method = "solid"

        pad = float(getattr(controls, "censor_padding", 0.12))
        strength = float(getattr(controls, "censor_strength", 12.0))

        poly, bbox = build_eyes_poly(face.landmarks_2d, packet, pad)
        if poly is None:
            return packet

        apply_effect_in_poly(frame, poly, method, strength, (0, 0, 0))

        if bbox is not None:
            state.notes["censor_eyes_rects_px"] = [bbox]
            state.notes["censor_eyes_shape"] = "rect"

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


def build_eyes_poly(
    landmarks: list[Tuple[float, float]],
    packet: FramePacket,
    pad: float,
) -> tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    left_pts = _map_points(landmarks, LEFT_EYE_IDX, packet)
    right_pts = _map_points(landmarks, RIGHT_EYE_IDX, packet)
    if not left_pts or not right_pts:
        return None, None

    left_center = _mean_point(left_pts)
    right_center = _mean_point(right_pts)
    mid = ((left_center[0] + right_center[0]) * 0.5, (left_center[1] + right_center[1]) * 0.5)

    dx = right_center[0] - left_center[0]
    dy = right_center[1] - left_center[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        all_pts = left_pts + right_pts
        rect = cv2.boundingRect(np.array(all_pts, dtype=np.int32))
        poly = _rect_to_poly(rect)
        return poly, rect

    ux = dx / dist
    uy = dy / dist
    vx, vy = -uy, ux

    def proj_height(points: list[Tuple[float, float]]) -> float:
        return max(abs((p[0] - mid[0]) * vx + (p[1] - mid[1]) * vy) for p in points)

    height = 2.0 * max(proj_height(left_pts), proj_height(right_pts))
    height *= 1.15  # start slightly taller for brows/upper lid
    interocular = dist
    width = interocular * 1.6  # widen to cover both eyes and brows

    pad_x = pad * width
    pad_y = pad * height * 1.6  # emphasize vertical padding
    width += pad_x * 2.0
    height += pad_y * 2.0

    rect = ((mid[0], mid[1]), (width, height), math.degrees(math.atan2(uy, ux)))
    box = cv2.boxPoints(rect).astype(np.int32)
    bbox = cv2.boundingRect(box)
    return box, bbox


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
