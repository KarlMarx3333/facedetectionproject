"""MediaPipe Tasks Face Landmarker wrapper."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np

from .types import DetectionFrame, FaceDetection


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
        self._latest: Optional[DetectionFrame] = None
        self._last_submit_ts = 0
        self._closed = False

        if not Path(model_path).is_file():
            raise RuntimeError(f"Model not found at {model_path}")

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("mediapipe is not installed") from exc

        self._mp = mp
        self._vision = vision

        min_face_detection_confidence = float(min(1.0, max(0.0, min_face_detection_confidence)))
        min_face_presence_confidence = float(min(1.0, max(0.0, min_face_presence_confidence)))
        min_tracking_confidence = float(min(1.0, max(0.0, min_tracking_confidence)))

        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options_kwargs = {
            "base_options": base_options,
            "running_mode": vision.RunningMode.LIVE_STREAM,
            "num_faces": max_num_faces,
            "result_callback": self._on_result,
        }
        # Some MediaPipe versions may not expose all confidence knobs.
        try:
            options = vision.FaceLandmarkerOptions(
                **options_kwargs,
                min_face_detection_confidence=min_face_detection_confidence,
                min_face_presence_confidence=min_face_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        except TypeError:
            try:
                options = vision.FaceLandmarkerOptions(
                    **options_kwargs,
                    min_face_detection_confidence=min_face_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
            except TypeError:
                options = vision.FaceLandmarkerOptions(**options_kwargs)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def submit(self, frame_rgb: np.ndarray, timestamp_ms: int) -> None:
        if self._closed:
            return

        if timestamp_ms <= self._last_submit_ts:
            timestamp_ms = self._last_submit_ts + 1
        self._last_submit_ts = timestamp_ms

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=frame_rgb,
        )
        self._landmarker.detect_async(mp_image, timestamp_ms)

    def get_latest(self) -> Optional[DetectionFrame]:
        with self._lock:
            return self._latest

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._landmarker.close()

    def _on_result(self, result, output_image, timestamp_ms: int) -> None:  # noqa: ANN001
        faces = []
        for face_landmarks in result.face_landmarks:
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

        frame = DetectionFrame(timestamp_ms=timestamp_ms, faces=faces)
        with self._lock:
            self._latest = frame
