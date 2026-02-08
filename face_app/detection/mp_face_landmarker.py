"""MediaPipe Tasks Face Landmarker wrapper."""

from __future__ import annotations

import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np


@lru_cache(maxsize=8)
def _load_model_asset_bytes(model_path: str) -> bytes:
    """Load and cache model bytes so Tasks can use model_asset_buffer."""
    return Path(model_path).read_bytes()



class MPFaceLandmarker:
    """Thin wrapper around MediaPipe Tasks Face Landmarker (LIVE_STREAM)."""

    def __init__(
        self,
        model_path: str,
        max_num_faces: int = 4,
        min_face_detection_confidence: float = 0.6,
        min_face_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        self._lock = threading.Lock()
        self._pending_raw: Optional[Tuple[int, Any]] = None
        self._latest_raw: Optional[Tuple[int, Any]] = None
        self._last_submit_ts_ms = 0
        self._last_result_ts_ms = 0
        self._last_result_wall: Optional[float] = None
        self._result_fps = 0.0
        self._closed = False

        model_file = Path(model_path)
        self._model_path = str(model_file)
        self._max_num_faces = max_num_faces
        self._min_face_detection_confidence = float(min(1.0, max(0.0, min_face_detection_confidence)))
        self._min_face_presence_confidence = float(min(1.0, max(0.0, min_face_presence_confidence)))
        self._min_tracking_confidence = float(min(1.0, max(0.0, min_tracking_confidence)))

        if not model_file.is_file():
            raise RuntimeError(f"Model not found at {self._model_path}")
        self._model_bytes = _load_model_asset_bytes(str(model_file.resolve()))

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("mediapipe is not installed") from exc

        self._mp = mp
        self._mp_tasks = mp_tasks
        self._vision = vision

        self._landmarker = self._create_landmarker()

    def submit(self, frame_rgb: np.ndarray, timestamp_ms: int) -> None:
        if self._closed:
            return

        with self._lock:
            if timestamp_ms <= self._last_submit_ts_ms:
                timestamp_ms = self._last_submit_ts_ms + 1
            self._last_submit_ts_ms = timestamp_ms
            landmarker = self._landmarker

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=frame_rgb,
        )
        landmarker.detect_async(mp_image, timestamp_ms)

    @property
    def model_path(self) -> str:
        return self._model_path

    def get_latest(self) -> Optional[Tuple[int, Any]]:
        """Return the most recent callback payload without draining the queue."""
        with self._lock:
            return self._latest_raw

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._landmarker.close()

    def restart(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._landmarker.close()
            self._landmarker = self._create_landmarker()
            self._pending_raw = None
            self._latest_raw = None
            self._last_submit_ts_ms = 0
            self._last_result_ts_ms = 0
            self._last_result_wall = None
            self._result_fps = 0.0

    def drain_pending_raw(self) -> Optional[Tuple[int, Any]]:
        with self._lock:
            pending = self._pending_raw
            self._pending_raw = None
            return pending

    def get_stats(self) -> dict:
        with self._lock:
            pending_raw = 1 if self._pending_raw is not None else 0
            return {
                "last_submit_ts_ms": self._last_submit_ts_ms,
                "last_result_ts_ms": self._last_result_ts_ms,
                "result_fps": self._result_fps,
                "pending_raw": pending_raw,
            }

    def _on_result(self, result, output_image, timestamp_ms: int) -> None:  # noqa: ANN001
        with self._lock:
            if self._closed:
                return
            payload = (timestamp_ms, result.face_landmarks)
            self._pending_raw = payload
            self._latest_raw = payload
            self._last_result_ts_ms = timestamp_ms
            now = time.perf_counter()
            if self._last_result_wall is not None:
                dt = now - self._last_result_wall
                if dt > 0:
                    self._result_fps = 1.0 / dt
            self._last_result_wall = now

    def _create_landmarker(self):
        base_options = self._mp_tasks.BaseOptions(model_asset_buffer=self._model_bytes)
        options_kwargs = {
            "base_options": base_options,
            "running_mode": self._vision.RunningMode.LIVE_STREAM,
            "num_faces": self._max_num_faces,
            "result_callback": self._on_result,
        }
        try:
            options = self._vision.FaceLandmarkerOptions(
                **options_kwargs,
                min_face_detection_confidence=self._min_face_detection_confidence,
                min_face_presence_confidence=self._min_face_presence_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )
        except TypeError:
            try:
                options = self._vision.FaceLandmarkerOptions(
                    **options_kwargs,
                    min_face_detection_confidence=self._min_face_detection_confidence,
                    min_tracking_confidence=self._min_tracking_confidence,
                )
            except TypeError:
                options = self._vision.FaceLandmarkerOptions(**options_kwargs)
        return self._vision.FaceLandmarker.create_from_options(options)


class MPFaceLandmarkerImage:
    """MediaPipe Tasks Face Landmarker in IMAGE mode (synchronous)."""

    def __init__(
        self,
        model_path: str,
        max_num_faces: int = 4,
        min_face_detection_confidence: float = 0.6,
        min_face_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        model_file = Path(model_path)
        if not model_file.is_file():
            raise RuntimeError(f"Model not found at {model_path}")

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("mediapipe is not installed") from exc

        self._mp = mp
        self._mp_tasks = mp_tasks
        self._vision = vision

        self._debug = False
        self._dbg_last_ms = 0
        self._dbg_every_ms = 250
        self._dbg_counter = 0

        self._model_path = str(model_file)
        self._model_bytes = _load_model_asset_bytes(str(model_file.resolve()))
        self._max_num_faces = max_num_faces
        self._min_face_detection_confidence = float(min(1.0, max(0.0, min_face_detection_confidence)))
        self._min_face_presence_confidence = float(min(1.0, max(0.0, min_face_presence_confidence)))
        self._min_tracking_confidence = float(min(1.0, max(0.0, min_tracking_confidence)))

        base_options = self._mp_tasks.BaseOptions(model_asset_buffer=self._model_bytes)
        options_kwargs = {
            "base_options": base_options,
            "running_mode": self._vision.RunningMode.IMAGE,
            "num_faces": self._max_num_faces,
        }
        try:
            options = self._vision.FaceLandmarkerOptions(
                **options_kwargs,
                min_face_detection_confidence=self._min_face_detection_confidence,
                min_face_presence_confidence=self._min_face_presence_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )
        except TypeError:
            try:
                options = self._vision.FaceLandmarkerOptions(
                    **options_kwargs,
                    min_face_detection_confidence=self._min_face_detection_confidence,
                    min_tracking_confidence=self._min_tracking_confidence,
                )
            except TypeError:
                options = self._vision.FaceLandmarkerOptions(**options_kwargs)

        self._landmarker = self._vision.FaceLandmarker.create_from_options(options)

    def set_debug(self, enabled: bool) -> None:
        self._debug = bool(enabled)

    def _dbg(self, msg: str) -> None:
        if not self._debug:
            return
        now_ms = int(time.time() * 1000)
        if (now_ms - self._dbg_last_ms) < self._dbg_every_ms:
            return
        self._dbg_last_ms = now_ms
        self._dbg_counter += 1
        print(f"[DETECT][IMG][{self._dbg_counter:06d}][{now_ms}] {msg}", flush=True)

    def detect(self, frame_rgb: np.ndarray):
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=frame_rgb,
        )
        result = self._landmarker.detect(mp_image)
        faces = 0
        if result and getattr(result, "face_landmarks", None):
            faces = len(result.face_landmarks)
        self._dbg(f"IMG detect: faces={faces}")
        return result.face_landmarks

    def close(self) -> None:
        self._landmarker.close()
