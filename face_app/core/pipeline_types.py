"""Core pipeline data structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class FrameContext:
    dt: float
    now_ms: int
    frame_index: int
    render_fps: float
    detect_fps: Optional[float]
    detect_age_ms: Optional[int]
    tracking_age_ms: Optional[int]


@dataclass
class FrameTransform:
    """Represents a crop/scale mapping from source to output."""

    src_size: Tuple[int, int]
    dst_size: Tuple[int, int]
    crop_rect_px: Optional[Tuple[int, int, int, int]] = None


@dataclass
class FramePacket:
    """Frame plus transform metadata."""

    frame_bgr: np.ndarray
    transform: FrameTransform


@dataclass
class RenderResult:
    """Output + preview frames. output_bgr is always clean."""

    output_bgr: np.ndarray
    preview_bgr: np.ndarray


def make_identity_transform(width: int, height: int) -> FrameTransform:
    return FrameTransform(src_size=(width, height), dst_size=(width, height), crop_rect_px=None)


def clamp_rect_to_bounds(
    rect: Tuple[int, int, int, int],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    x, y, w, h = rect
    x = max(0, min(width, x))
    y = max(0, min(height, y))
    w = max(0, min(width - x, w))
    h = max(0, min(height - y, h))
    return (x, y, w, h)
