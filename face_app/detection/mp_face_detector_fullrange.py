"""MediaPipe Solutions full-range face detector wrapper."""

from __future__ import annotations

from typing import List, Tuple
import time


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
        self._debug = False
        self._dbg_last_ms = 0
        self._dbg_every_ms = 250
        self._dbg_counter = 0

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
        print(f"[DETECT][FD][{self._dbg_counter:06d}][{now_ms}] {msg}", flush=True)

    def detect(self, frame_rgb) -> List[Tuple[float, float, float, float, float]]:
        results = self._detector.process(frame_rgb)
        detections = []
        if not results or not results.detections:
            self._dbg("FD detect: n=0")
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

        if detections:
            best = max(detections, key=lambda b: b[4])
            area = best[2] * best[3]
            self._dbg(
                (
                    f"FD detect: n={len(detections)} best_conf={best[4]:0.2f} "
                    f"bbox_norm=({best[0]:0.3f},{best[1]:0.3f},{best[2]:0.3f},{best[3]:0.3f}) "
                    f"area={area:0.4f}"
                )
            )
        else:
            self._dbg("FD detect: n=0")
        return detections

    def close(self) -> None:
        self._detector.close()
