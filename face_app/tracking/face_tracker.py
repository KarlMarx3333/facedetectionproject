"""Primary face selection and smoothing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from ..detection.landmark_indices import LEFT_EYE_IDX, MOUTH_IDX, RIGHT_EYE_IDX
from ..detection.types import DetectionFrame, FaceDetection
from .smoothing import (
    clamp,
    clamp01,
    exp_smooth_vec2,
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
        max_detection_age_ms: int = 1500,
    ) -> None:
        self._grace_ms = grace_ms
        self._smooth_k_center = smooth_k_center
        self._smooth_k_size = smooth_k_size
        self._max_speed_center = max_speed_center
        self._max_speed_size = max_speed_size
        self._region_pad = region_pad
        self._max_detection_age_ms = max_detection_age_ms
        self._tracking_reacquire_anchor_ms = 2500
        self._tracking_deadzone = 0.015
        self._tracking_match_radius = 0.12
        self._tracking_switch_frames = 4
        self._tracking_switch_margin = 0.04
        self._tracking_outlier_center_jump = 0.25
        self._tracking_outlier_area_ratio = 2.5

        self._have_state = False
        self._last_seen_ms = 0
        self._last_detection_ts = 0
        self._last_face_index = -1
        self._center_norm: Vec2 = (0.5, 0.5)
        self._bbox_norm: Rect = (0.0, 0.0, 0.0, 0.0)
        self._left_eye_rect: Rect = (0.0, 0.0, 0.0, 0.0)
        self._right_eye_rect: Rect = (0.0, 0.0, 0.0, 0.0)
        self._mouth_rect: Rect = (0.0, 0.0, 0.0, 0.0)
        self._selection_anchor: Vec2 = (0.5, 0.5)
        self._pending_anchor: Optional[Vec2] = None
        self._pending_count = 0
        self._anchor_valid_until_ms = 0
        self._last_anchor: Vec2 = (0.5, 0.5)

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
        self._selection_anchor = (0.5, 0.5)
        self._pending_anchor = None
        self._pending_count = 0
        self._anchor_valid_until_ms = 0
        self._last_anchor = (0.5, 0.5)

    def update(
        self,
        detection_frame: Optional[DetectionFrame],
        now_ms: int,
        dt: float,
        controls,
    ) -> TrackedFaceState:
        grace_ms = int(getattr(controls, "tracking_grace_ms", self._grace_ms))
        max_age_ms = int(getattr(controls, "tracking_max_detection_age_ms", self._max_detection_age_ms))
        reacquire_ms = int(
            getattr(controls, "tracking_reacquire_anchor_ms", self._tracking_reacquire_anchor_ms)
        )
        smooth_k_center = float(getattr(controls, "tracking_smooth_k", self._smooth_k_center))
        smooth_k_size = float(getattr(controls, "tracking_smooth_k", self._smooth_k_size))
        max_speed_center = float(getattr(controls, "tracking_max_speed", self._max_speed_center))
        max_speed_size = float(getattr(controls, "tracking_max_speed", self._max_speed_size))
        region_pad = float(getattr(controls, "tracking_region_pad", self._region_pad))
        deadzone = float(getattr(controls, "tracking_deadzone", self._tracking_deadzone))
        match_radius = float(getattr(controls, "tracking_match_radius", self._tracking_match_radius))
        switch_frames = int(getattr(controls, "tracking_switch_frames", self._tracking_switch_frames))
        switch_margin = float(getattr(controls, "tracking_switch_margin", self._tracking_switch_margin))
        outlier_jump = float(
            getattr(controls, "tracking_outlier_center_jump", self._tracking_outlier_center_jump)
        )
        outlier_area_ratio = float(
            getattr(controls, "tracking_outlier_area_ratio", self._tracking_outlier_area_ratio)
        )

        if detection_frame is None or not detection_frame.faces:
            return self._handle_missing(now_ms, grace_ms, reacquire_ms)

        age_ms = now_ms - detection_frame.timestamp_ms
        if age_ms > max_age_ms:
            return self._handle_missing(now_ms, grace_ms, reacquire_ms)

        face_index, face, switched = self._select_face(
            detection_frame.faces,
            match_radius,
            switch_frames,
            switch_margin,
            now_ms,
        )
        target_bbox = clamp_rect01(face.bbox_norm)
        if target_bbox[2] <= 0 or target_bbox[3] <= 0:
            target_bbox = rect_from_landmarks(face.landmarks_2d, range(len(face.landmarks_2d)), 0.0)

        target_center = center_from_rect(target_bbox)
        left_eye = rect_from_landmarks(face.landmarks_2d, LEFT_EYE_IDX, region_pad)
        right_eye = rect_from_landmarks(face.landmarks_2d, RIGHT_EYE_IDX, region_pad)
        mouth = rect_from_landmarks(face.landmarks_2d, MOUTH_IDX, region_pad)

        confidence = float(getattr(face, "confidence", 1.0))

        if self._have_state:
            center_jump = distance(self._center_norm, target_center)
            current_area = max(1e-6, self._bbox_norm[2] * self._bbox_norm[3])
            target_area = max(1e-6, target_bbox[2] * target_bbox[3])
            area_ratio = target_area / current_area

            # Outlier rejection: ignore single-frame spikes unless confidence is very high.
            if confidence < 0.95 and (
                center_jump > outlier_jump
                or area_ratio > outlier_area_ratio
                or area_ratio < 1.0 / outlier_area_ratio
            ):
                return self._handle_missing(now_ms, grace_ms, reacquire_ms)

            # Tracking deadzone for center only to reduce micro-jitter.
            if deadzone > 0.0 and center_jump < deadzone:
                target_center = self._center_norm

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

        if not self._have_state or switched:
            # Snap anchor on acquisition or switch to prevent rapid flip-flop.
            self._selection_anchor = target_center
        else:
            self._selection_anchor = exp_smooth_vec2(self._selection_anchor, target_center, 8.0, dt)
        self._last_anchor = self._selection_anchor
        self._anchor_valid_until_ms = 0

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

    def _handle_missing(self, now_ms: int, grace_ms: int, reacquire_ms: int) -> TrackedFaceState:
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

        # Lost beyond grace: preserve last anchor briefly for reacquire.
        if self._have_state:
            self._last_anchor = self._selection_anchor
        self._anchor_valid_until_ms = now_ms + max(0, reacquire_ms)
        self._have_state = False
        self._last_seen_ms = 0
        self._last_detection_ts = 0
        self._last_face_index = -1
        self._pending_anchor = None
        self._pending_count = 0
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

    def _select_face(
        self,
        faces: Iterable[FaceDetection],
        match_radius: float,
        switch_frames: int,
        switch_margin: float,
        now_ms: int,
    ) -> tuple[int, FaceDetection, bool]:
        faces_list = list(faces)
        if not faces_list:
            raise ValueError("No faces to select.")

        if self._have_state:
            anchor = self._selection_anchor
        elif now_ms <= self._anchor_valid_until_ms:
            anchor = self._last_anchor
        else:
            anchor = (0.5, 0.5)
        screen_center = (0.5, 0.5)

        centers: list[Vec2] = []
        for face in faces_list:
            rect = clamp_rect01(face.bbox_norm)
            centers.append(center_from_rect(rect))

        def key_for(idx: int) -> tuple[float, float, float]:
            dist_anchor = distance(centers[idx], anchor)
            confidence = float(getattr(faces_list[idx], "confidence", 1.0))
            dist_center = distance(centers[idx], screen_center)
            return (dist_anchor, -confidence, dist_center)

        best_index = min(range(len(faces_list)), key=key_for)

        if not self._have_state:
            self._pending_anchor = None
            self._pending_count = 0
            return best_index, faces_list[best_index], True

        current_index = None
        current_dist = None
        for idx, center in enumerate(centers):
            dist = distance(center, anchor)
            if dist <= match_radius and (current_dist is None or dist < current_dist):
                current_index = idx
                current_dist = dist

        if current_index is None:
            self._pending_anchor = None
            self._pending_count = 0
            return best_index, faces_list[best_index], True

        current_center = centers[current_index]
        best_center = centers[best_index]
        if distance(best_center, current_center) <= match_radius:
            self._pending_anchor = None
            self._pending_count = 0
            return current_index, faces_list[current_index], False

        current_conf = float(getattr(faces_list[current_index], "confidence", 1.0))
        best_conf = float(getattr(faces_list[best_index], "confidence", 1.0))
        current_dist = current_dist if current_dist is not None else distance(current_center, anchor)
        best_dist = distance(best_center, anchor)
        improvement = current_dist - best_dist
        confidence_gain = best_conf - current_conf

        # Face-switch hysteresis: require sustained improvement before switching.
        should_switch = improvement >= switch_margin or confidence_gain >= 0.15
        if should_switch:
            if self._pending_anchor is not None and distance(self._pending_anchor, best_center) <= match_radius:
                self._pending_count += 1
            else:
                self._pending_anchor = best_center
                self._pending_count = 1

            if self._pending_count >= max(1, switch_frames):
                self._pending_anchor = None
                self._pending_count = 0
                return best_index, faces_list[best_index], True
        else:
            self._pending_anchor = None
            self._pending_count = 0

        return current_index, faces_list[current_index], False


def distance(a: Vec2, b: Vec2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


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
