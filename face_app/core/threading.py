"""Threading and worker implementations."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from .capture import CaptureService
from .frame_pipeline import ControlsState
from .timing import RollingFPS, now_ms
from ..detection.mp_face_landmarker import MPFaceLandmarker
from ..detection.types import DetectionFrame, FaceDetection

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
        self._latest_lock = threading.Lock()
        self._running = False
        self._last_error = ""
        self._submit_fps = RollingFPS()
        self._result_fps = RollingFPS()
        self._last_submit_wall: Optional[float] = None
        self._last_result_wall: Optional[float] = None
        self._last_result_ts_ms = 0
        self._last_face_ts_ms = 0
        self._latest_detection: Optional[DetectionFrame] = None
        self._search_mode_active = False
        self._effective_downscale = 1.0

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        with self._latest_lock:
            self._latest_detection = None
        with self._lock:
            self._last_result_ts_ms = 0
            self._last_face_ts_ms = 0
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
        with self._latest_lock:
            return self._latest_detection

    def get_status(self) -> dict:
        with self._lock:
            error = self._last_error
            last_ts = self._last_result_ts_ms
            search_mode = self._search_mode_active
            effective_downscale = self._effective_downscale
        age_ms = None
        if last_ts:
            age_ms = max(0, now_ms() - last_ts)
        return {
            "submit_fps": self._submit_fps.fps,
            "result_fps": self._result_fps.fps,
            "last_result_timestamp_ms": last_ts,
            "last_result_age_ms": age_ms,
            "search_mode_active": search_mode,
            "effective_downscale": effective_downscale,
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

            base_scale = float(getattr(controls, "detection_downscale", 1.0))
            effective_scale = base_scale
            search_mode_active = False
            if getattr(controls, "detection_search_enable", False):
                with self._lock:
                    last_face_ts = self._last_face_ts_ms
                if last_face_ts <= 0 or (now_ms() - last_face_ts) >= int(
                    getattr(controls, "detection_search_after_ms", 700)
                ):
                    effective_scale = float(getattr(controls, "detection_search_downscale", 1.0))
                    search_mode_active = True

            with self._lock:
                self._search_mode_active = search_mode_active
                self._effective_downscale = effective_scale

            scale = float(max(0.1, min(1.0, effective_scale)))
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
                self._submit_fps.update(now - self._last_submit_wall)
            self._last_submit_wall = now

            # Drain any pending raw results and parse on the worker thread.
            while True:
                pending = self._landmarker.drain_pending_raw()
                if pending is None:
                    break
                result_ts, raw_landmarks = pending
                faces = []
                for face_landmarks in raw_landmarks or []:
                    if not face_landmarks:
                        continue
                    xs = [lm.x for lm in face_landmarks]
                    ys = [lm.y for lm in face_landmarks]
                    min_x = max(0.0, min(xs))
                    min_y = max(0.0, min(ys))
                    max_x = min(1.0, max(xs))
                    max_y = min(1.0, max(ys))
                    bbox = (
                        min_x,
                        min_y,
                        max(0.0, max_x - min_x),
                        max(0.0, max_y - min_y),
                    )
                    landmarks = [(lm.x, lm.y) for lm in face_landmarks]
                    faces.append(FaceDetection(landmarks_2d=landmarks, bbox_norm=bbox))

                detection = DetectionFrame(timestamp_ms=result_ts, faces=faces)
                with self._latest_lock:
                    self._latest_detection = detection

                with self._lock:
                    self._last_result_ts_ms = result_ts
                    if faces:
                        self._last_face_ts_ms = result_ts

                now = time.perf_counter()
                if self._last_result_wall is not None:
                    self._result_fps.update(now - self._last_result_wall)
                self._last_result_wall = now

            if getattr(controls, "detection_watchdog_enable", True):
                restart_ms = int(getattr(controls, "detection_watchdog_restart_ms", 5000))
                with self._lock:
                    last_ts = self._last_result_ts_ms
                stats = self._landmarker.get_stats()
                last_submit_ts = stats.get("last_submit_ts_ms", 0) or 0
                should_restart = False
                now_stamp = now_ms()
                if last_ts > 0 and (now_stamp - last_ts) >= restart_ms:
                    should_restart = True
                elif last_ts <= 0 and last_submit_ts > 0 and (now_stamp - last_submit_ts) >= restart_ms:
                    should_restart = True

                if should_restart:
                    try:
                        self._landmarker.restart()
                        self._set_error("Landmarker watchdog restart.")
                        with self._lock:
                            self._last_result_ts_ms = 0
                            self._last_face_ts_ms = 0
                    except Exception as exc:  # pragma: no cover - runtime guard
                        self._set_error(f"Watchdog restart failed: {exc}")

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
