"""Threaded webcam capture service."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import numpy as np

from .timing import now_ms

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


class CaptureService:
    """Capture frames in a background thread and store only the latest frame."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts_ms: Optional[int] = None
        self._last_error: str = ""
        self._thread: Optional[threading.Thread] = None
        self._cap = None
        self._stop_event = threading.Event()
        self._running = False

    def start(self, device_index: int, width: int, height: int, fps: int) -> bool:
        """Start capture. Returns True if the camera was opened successfully."""
        if cv2 is None:
            self._set_error("OpenCV is not available.")
            return False

        self.stop()
        self._release_cap()

        self._clear_state()

        cap = self._open_capture(device_index, width, height, fps)
        if cap is None:
            return False

        self._cap = cap
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run_capture,
            name="CaptureService",
            daemon=False,
        )
        self._set_running(True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop capture and release the camera."""
        self._stop_event.set()
        self._release_cap()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                self._set_error("Capture thread did not stop cleanly.")
        self._thread = None
        self._set_running(False)
        self._clear_frames()

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def read_latest(self) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Return the latest frame and timestamp in ms (monotonic)."""
        with self._lock:
            return self._latest_frame, self._latest_ts_ms

    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def _open_capture(self, device_index: int, width: int, height: int, fps: int):
        cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(device_index)

        if not cap.isOpened():
            cap.release()
            self._set_error(f"Unable to open camera index {device_index}.")
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, int(fps))

        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        return cap

    def _run_capture(self) -> None:
        cap = self._cap
        if cap is None:
            self._set_running(False)
            return
        failures = 0
        max_failures = 30

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if ok and frame is not None:
                timestamp = now_ms()
                with self._lock:
                    self._latest_frame = frame
                    self._latest_ts_ms = timestamp
                failures = 0
            else:
                failures += 1
                if failures >= max_failures:
                    self._set_error("Camera read failed. Stopping capture.")
                    break
                time.sleep(0.01)

            time.sleep(0.002)

        self._set_running(False)

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def _clear_state(self) -> None:
        with self._lock:
            self._latest_frame = None
            self._latest_ts_ms = None
            self._last_error = ""

    def _clear_frames(self) -> None:
        with self._lock:
            self._latest_frame = None
            self._latest_ts_ms = None

    def _set_running(self, value: bool) -> None:
        with self._lock:
            self._running = value

    def _release_cap(self) -> None:
        cap = self._cap
        if cap is None:
            return
        try:
            cap.release()
        finally:
            self._cap = None
