"""Timing and resource helpers for the UI tick loop."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MAX_DT = 0.05


def monotonic_time() -> float:
    """Return a monotonic timestamp in seconds."""
    return time.monotonic()


def now_ms() -> int:
    """Return a monotonic timestamp in milliseconds."""
    return int(time.perf_counter() * 1000.0)


def clamp_dt(dt: float, max_dt: float = DEFAULT_MAX_DT) -> float:
    """Clamp dt to avoid spikes when the window is dragged or paused."""
    if dt < 0:
        return 0.0
    if dt > max_dt:
        return max_dt
    return dt


def resource_path(relative_path: str) -> str:
    """Resolve a resource path for dev or PyInstaller builds."""
    if hasattr(sys, "_MEIPASS"):
        base_path = Path(sys._MEIPASS)  # type: ignore[attr-defined]
    else:
        base_path = Path(__file__).resolve().parent.parent
    return str(base_path / relative_path)


@dataclass
class RollingFPS:
    """Simple rolling FPS estimator using exponential smoothing."""

    smoothing: float = 0.9
    _fps: float = 0.0

    def update(self, dt: float) -> float:
        if dt <= 0:
            return self._fps
        instant = 1.0 / dt
        if self._fps == 0.0:
            self._fps = instant
        else:
            self._fps = (self._fps * self.smoothing) + (instant * (1.0 - self.smoothing))
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps
