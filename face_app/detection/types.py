"""Detection type definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class FaceDetection:
    """Normalized landmark and bbox data for a face."""

    landmarks_2d: List[Tuple[float, float]]
    bbox_norm: Tuple[float, float, float, float]
    confidence: float = 1.0


@dataclass(frozen=True)
class DetectionFrame:
    """Detection results for a single frame."""

    timestamp_ms: int
    faces: List[FaceDetection]
