"""Primary face selection and smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from ..detection.landmark_indices import LEFT_EYE_IDX, MOUTH_IDX, RIGHT_EYE_IDX
from ..detection.types import DetectionFrame, FaceDetection
from .smoothing import (
    clamp,
    clamp01,
    smooth_with_speed_limit_scalar,
    smooth_with_speed_limit_vec2,
)


Vec2 = Tuple[float, float]
Rect = Tuple[float, float, float, float]


@dataclass
class TrackedFaceState:
    """Smoothed, stable face state for overlays and downstream effects."""

    valid: bool
    stale: bool
    timestamp_ms: int
    age_ms: int
    face_index: int
    center_norm: Vec2
    bbox_norm: Rect
    left_eye_rect_norm: Rect
    right_eye_rect_norm: Rect
    mouth_rect_norm: Rect


class FaceTracker:
    """Select and smooth a primary face across frames."""

    def __init__(
        self,
        grace_ms: int = 400,
        smooth_k_center: float = 12.0,
        smooth_k_size: float = 10.0,
        max_speed_center: float = 2.0,
        max_speed_size: float = 2.0,
        region_pad: float = 0.08,
        max_detection_age_ms: int = 500,
    ) -> None:
        self._grace_ms = grace_ms
        self._smooth_k_center = smooth_k_center
        self._smooth_k_size = smooth_k_size
        self._max_speed_center = max_speed_center
        self._max_speed_size = max_speed_size
        self._region_pad = region_pad
        self._max_detection_age_ms = max_detection_age_ms

        self._have_state = False
        self._last_seen_ms = 0
        self._last_detection_ts = 0
        self._last_face_index = -1
        self._center_norm: Vec2 = (0.5, 0.5)
        self._bbox_norm: Rect = (0.0, 0.0, 0.0, 0.0)
        self._left_eye_rect: Rect = (0.0, 0.0, 0.0, 0.0)
        self._right_eye_rect: Rect = (0.0, 0.0, 0.0, 0.0)
        self._mouth_rect: Rect = (0.0, 0.0, 0.0, 0.0)

    def reset(self) -> None:
        self._have_state = False
        self._last_seen_ms = 0
        self._last_detection_ts = 0
        self._last_face_index = -1
        self._center_norm = (0.5, 0.5)
        self._bbox_norm = (0.0, 0.0, 0.0, 0.0)
        self._left_eye_rect = (0.0, 0.0, 0.0, 0.0)
        self._right_eye_rect = (0.0, 0.0, 0.0, 0.0)
        self._mouth_rect = (0.0, 0.0, 0.0, 0.0)

    def update(
        self,
        detection_frame: Optional[DetectionFrame],
        now_ms: int,
        dt: float,
        controls,
    ) -> TrackedFaceState:
        grace_ms = int(getattr(controls, "tracking_grace_ms", self._grace_ms))
        smooth_k_center = float(getattr(controls, "tracking_smooth_k", self._smooth_k_center))
        smooth_k_size = float(getattr(controls, "tracking_smooth_k", self._smooth_k_size))
        max_speed_center = float(getattr(controls, "tracking_max_speed", self._max_speed_center))
        max_speed_size = float(getattr(controls, "tracking_max_speed", self._max_speed_size))
        region_pad = float(getattr(controls, "tracking_region_pad", self._region_pad))

        if detection_frame is None or not detection_frame.faces:
            return self._handle_missing(now_ms, grace_ms)

        age_ms = now_ms - detection_frame.timestamp_ms
        if age_ms > self._max_detection_age_ms:
            return self._handle_missing(now_ms, grace_ms)

        face_index, face = self._select_face(detection_frame.faces)
        target_bbox = clamp_rect01(face.bbox_norm)
        if target_bbox[2] <= 0 or target_bbox[3] <= 0:
            target_bbox = rect_from_landmarks(face.landmarks_2d, range(len(face.landmarks_2d)), 0.0)

        target_center = center_from_rect(target_bbox)
        left_eye = rect_from_landmarks(face.landmarks_2d, LEFT_EYE_IDX, region_pad)
        right_eye = rect_from_landmarks(face.landmarks_2d, RIGHT_EYE_IDX, region_pad)
        mouth = rect_from_landmarks(face.landmarks_2d, MOUTH_IDX, region_pad)

        if not self._have_state:
            self._center_norm = target_center
            self._bbox_norm = target_bbox
            self._left_eye_rect = left_eye
            self._right_eye_rect = right_eye
            self._mouth_rect = mouth
        else:
            self._center_norm = smooth_with_speed_limit_vec2(
                self._center_norm,
                target_center,
                smooth_k_center,
                max_speed_center,
                dt,
            )
            self._bbox_norm = smooth_rect(
                self._bbox_norm,
                target_bbox,
                smooth_k_size,
                max_speed_size,
                dt,
            )
            self._left_eye_rect = smooth_rect(
                self._left_eye_rect,
                left_eye,
                smooth_k_size,
                max_speed_size,
                dt,
            )
            self._right_eye_rect = smooth_rect(
                self._right_eye_rect,
                right_eye,
                smooth_k_size,
                max_speed_size,
                dt,
            )
            self._mouth_rect = smooth_rect(
                self._mouth_rect,
                mouth,
                smooth_k_size,
                max_speed_size,
                dt,
            )

        self._have_state = True
        self._last_seen_ms = now_ms
        self._last_detection_ts = detection_frame.timestamp_ms
        self._last_face_index = face_index

        return TrackedFaceState(
            valid=True,
            stale=False,
            timestamp_ms=detection_frame.timestamp_ms,
            age_ms=age_ms,
            face_index=face_index,
            center_norm=self._center_norm,
            bbox_norm=self._bbox_norm,
            left_eye_rect_norm=self._left_eye_rect,
            right_eye_rect_norm=self._right_eye_rect,
            mouth_rect_norm=self._mouth_rect,
        )

    def _handle_missing(self, now_ms: int, grace_ms: int) -> TrackedFaceState:
        if self._have_state and (now_ms - self._last_seen_ms) <= grace_ms:
            age_ms = now_ms - self._last_detection_ts
            return TrackedFaceState(
                valid=True,
                stale=True,
                timestamp_ms=self._last_detection_ts,
                age_ms=age_ms,
                face_index=self._last_face_index,
                center_norm=self._center_norm,
                bbox_norm=self._bbox_norm,
                left_eye_rect_norm=self._left_eye_rect,
                right_eye_rect_norm=self._right_eye_rect,
                mouth_rect_norm=self._mouth_rect,
            )

        self.reset()
        return TrackedFaceState(
            valid=False,
            stale=False,
            timestamp_ms=0,
            age_ms=0,
            face_index=-1,
            center_norm=(0.5, 0.5),
            bbox_norm=(0.0, 0.0, 0.0, 0.0),
            left_eye_rect_norm=(0.0, 0.0, 0.0, 0.0),
            right_eye_rect_norm=(0.0, 0.0, 0.0, 0.0),
            mouth_rect_norm=(0.0, 0.0, 0.0, 0.0),
        )

    def _select_face(self, faces: Iterable[FaceDetection]) -> tuple[int, FaceDetection]:
        faces_list = list(faces)
        if not faces_list:
            raise ValueError("No faces to select.")

        if not self._have_state:
            best_index = 0
            best_area = -1.0
            for idx, face in enumerate(faces_list):
                _, _, w, h = face.bbox_norm
                area = w * h
                if area > best_area:
                    best_area = area
                    best_index = idx
            return best_index, faces_list[best_index]

        best_index = 0
        best_dist = float("inf")
        for idx, face in enumerate(faces_list):
            center = center_from_rect(face.bbox_norm)
            dist = (center[0] - self._center_norm[0]) ** 2 + (center[1] - self._center_norm[1]) ** 2
            if dist < best_dist:
                best_dist = dist
                best_index = idx
        return best_index, faces_list[best_index]


def center_from_rect(rect: Rect) -> Vec2:
    x, y, w, h = rect
    return (x + w * 0.5, y + h * 0.5)


def clamp_rect01(rect: Rect) -> Rect:
    x, y, w, h = rect
    x = clamp01(x)
    y = clamp01(y)
    w = clamp(w, 0.0, 1.0)
    h = clamp(h, 0.0, 1.0)
    if x + w > 1.0:
        w = max(0.0, 1.0 - x)
    if y + h > 1.0:
        h = max(0.0, 1.0 - y)
    return (x, y, w, h)


def rect_from_landmarks(
    landmarks: Iterable[Tuple[float, float]],
    indices: Iterable[int],
    pad: float,
) -> Rect:
    points = []
    lm_list = list(landmarks)
    for idx in indices:
        if 0 <= idx < len(lm_list):
            points.append(lm_list[idx])

    if not points:
        return (0.0, 0.0, 0.0, 0.0)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)

    width = max(0.0, max_x - min_x)
    height = max(0.0, max_y - min_y)
    pad_amount = pad * max(width, height)

    x = min_x - pad_amount
    y = min_y - pad_amount
    w = width + pad_amount * 2.0
    h = height + pad_amount * 2.0

    return clamp_rect01((x, y, w, h))


def smooth_rect(current: Rect, target: Rect, k: float, max_speed: float, dt: float) -> Rect:
    return (
        smooth_with_speed_limit_scalar(current[0], target[0], k, max_speed, dt),
        smooth_with_speed_limit_scalar(current[1], target[1], k, max_speed, dt),
        smooth_with_speed_limit_scalar(current[2], target[2], k, max_speed, dt),
        smooth_with_speed_limit_scalar(current[3], target[3], k, max_speed, dt),
    )
