"""Threading and worker implementations."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from .capture import CaptureService
from .frame_pipeline import ControlsState
from .timing import RollingFPS, now_ms
from ..detection.mp_face_landmarker import MPFaceLandmarker
from ..detection.types import DetectionFrame

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


class DetectorWorker:
    """Background worker that feeds frames to MediaPipe Face Landmarker."""

    def __init__(
        self,
        capture: CaptureService,
        landmarker: MPFaceLandmarker,
        get_controls_snapshot: Callable[[], ControlsState],
    ) -> None:
        self._capture = capture
        self._landmarker = landmarker
        self._get_controls_snapshot = get_controls_snapshot

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._running = False
        self._last_error = ""
        self._fps = RollingFPS()
        self._last_submit_wall: Optional[float] = None

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="DetectorWorker", daemon=False)
        self._set_running(True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                self._set_error("Detector thread did not stop cleanly.")
        self._thread = None
        self._set_running(False)

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def get_latest(self) -> Optional[DetectionFrame]:
        return self._landmarker.get_latest()

    def get_status(self) -> dict:
        latest = self._landmarker.get_latest()
        last_ts = latest.timestamp_ms if latest else None
        with self._lock:
            error = self._last_error
        return {
            "detect_fps": self._fps.fps,
            "last_timestamp_ms": last_ts,
            "last_error": error,
        }

    def _run(self) -> None:
        if cv2 is None:
            self._set_error("OpenCV is not available for detection.")
            self._set_running(False)
            return

        while not self._stop_event.is_set():
            controls = self._get_controls_snapshot()
            desired_fps = max(5, int(controls.detection_fps))
            interval = 1.0 / desired_fps
            loop_start = time.perf_counter()

            if not controls.detection_enable or controls.debug_freeze_detection:
                time.sleep(0.05)
                continue

            frame_bgr, _ = self._capture.read_latest()
            if frame_bgr is None:
                time.sleep(0.02)
                continue

            work = frame_bgr
            if controls.flip_horizontal:
                work = cv2.flip(work, 1)

            scale = float(getattr(controls, "detection_downscale", 1.0))
            if scale < 1.0:
                work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            frame_rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
            timestamp = now_ms()

            try:
                self._landmarker.submit(frame_rgb, timestamp)
            except Exception as exc:  # pragma: no cover - runtime guard
                self._set_error(f"Detector submit failed: {exc}")
                time.sleep(0.1)
                continue

            now = time.perf_counter()
            if self._last_submit_wall is not None:
                self._fps.update(now - self._last_submit_wall)
            self._last_submit_wall = now

            elapsed = now - loop_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        self._set_running(False)

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def _set_running(self, value: bool) -> None:
        with self._lock:
            self._running = value
