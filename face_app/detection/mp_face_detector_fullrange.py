"""MediaPipe Solutions full-range face detector wrapper."""

from __future__ import annotations

from typing import List, Tuple


class MPFaceDetectorFullRange:
    """Full-range face detector (MediaPipe Solutions FaceDetection)."""

    def __init__(self, min_detection_confidence: float = 0.35) -> None:
        try:
            import mediapipe as mp
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("mediapipe is not installed") from exc

        self._min_detection_confidence = float(min(1.0, max(0.0, min_detection_confidence)))
        self._mp = mp
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=self._min_detection_confidence,
        )

    def detect(self, frame_rgb) -> List[Tuple[float, float, float, float, float]]:
        results = self._detector.process(frame_rgb)
        detections = []
        if not results or not results.detections:
            return detections

        for det in results.detections:
            score = 0.0
            if det.score:
                score = float(det.score[0])
            if score < self._min_detection_confidence:
                continue
            bbox = det.location_data.relative_bounding_box
            x = max(0.0, min(1.0, float(bbox.xmin)))
            y = max(0.0, min(1.0, float(bbox.ymin)))
            w = max(0.0, min(1.0 - x, float(bbox.width)))
            h = max(0.0, min(1.0 - y, float(bbox.height)))
            detections.append((x, y, w, h, score))

        return detections

    def close(self) -> None:
        self._detector.close()
