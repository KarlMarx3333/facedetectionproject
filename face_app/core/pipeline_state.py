"""Shared pipeline state for effects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..detection.types import DetectionFrame
from ..tracking.face_tracker import TrackedFaceState


@dataclass
class PipelineState:
    detections: Optional[DetectionFrame]
    tracked: Optional[TrackedFaceState]
    capture_timestamp_ms: Optional[int]
    detection_timestamp_ms: Optional[int]
    tracking_timestamp_ms: Optional[int]
    notes: dict[str, object] = field(default_factory=dict)
