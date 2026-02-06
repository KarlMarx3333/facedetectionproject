"""Threading and worker implementations."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from .capture import CaptureService
from .frame_pipeline import ControlsState
from .timing import RollingFPS, now_ms
from ..detection.mp_face_detector_fullrange import MPFaceDetectorFullRange
from ..detection.mp_face_landmarker import MPFaceLandmarker, MPFaceLandmarkerImage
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
        self._assist_active = False
        self._assist_last_info = ""
        self._assist_roi_px: Optional[tuple[int, int, int, int]] = None
        self._assist_fail_count = 0
        self._assist_last_face_area = 0.0
        self._assist_disabled = False
        self._assist_last_run_wall: Optional[float] = None
        self._assist_face_detector: Optional[MPFaceDetectorFullRange] = None
        self._assist_landmarker_img: Optional[MPFaceLandmarkerImage] = None
        self._assist_config: Optional[tuple] = None
        self._assist_detector_conf: Optional[float] = None

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        with self._latest_lock:
            self._latest_detection = None
        with self._lock:
            self._last_result_ts_ms = 0
            self._last_face_ts_ms = 0
            self._assist_last_face_area = 0.0
            self._assist_roi_px = None
            self._assist_fail_count = 0
            self._assist_active = False
            self._assist_last_info = ""
            self._assist_disabled = False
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
        if self._assist_face_detector is not None:
            try:
                self._assist_face_detector.close()
            except Exception:
                pass
            self._assist_face_detector = None
        if self._assist_landmarker_img is not None:
            try:
                self._assist_landmarker_img.close()
            except Exception:
                pass
            self._assist_landmarker_img = None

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
            assist_active = self._assist_active
            assist_info = self._assist_last_info
            assist_roi = self._assist_roi_px
        age_ms = None
        if last_ts:
            age_ms = max(0, now_ms() - last_ts)
        assist_roi_size = None
        if assist_roi is not None:
            x0, y0, x1, y1 = assist_roi
            assist_roi_size = (max(0, x1 - x0), max(0, y1 - y0))
        return {
            "submit_fps": self._submit_fps.fps,
            "result_fps": self._result_fps.fps,
            "last_result_timestamp_ms": last_ts,
            "last_result_age_ms": age_ms,
            "search_mode_active": search_mode,
            "effective_downscale": effective_downscale,
            "assist_active": assist_active,
            "assist_roi_px": assist_roi_size,
            "assist_info": assist_info,
            "last_error": error,
        }

    def _ensure_assist_tools(self, controls: ControlsState) -> bool:
        if self._assist_disabled:
            return False
        model_path = getattr(self._landmarker, "model_path", None)
        if not model_path:
            self._set_assist_info("unavailable (no model path)")
            self._assist_disabled = True
            return False

        config = (
            model_path,
            int(getattr(controls, "detection_max_faces", 1)),
            float(getattr(controls, "detection_min_face_detection_confidence", 0.6)),
            float(getattr(controls, "detection_min_face_presence_confidence", 0.6)),
            float(getattr(controls, "detection_min_tracking_confidence", 0.6)),
        )
        detector_conf = float(getattr(controls, "detection_assist_face_detector_min_conf", 0.35))

        try:
            if self._assist_landmarker_img is None or config != self._assist_config:
                if self._assist_landmarker_img is not None:
                    self._assist_landmarker_img.close()
                self._assist_landmarker_img = MPFaceLandmarkerImage(
                    model_path=model_path,
                    max_num_faces=config[1],
                    min_face_detection_confidence=config[2],
                    min_face_presence_confidence=config[3],
                    min_tracking_confidence=config[4],
                )
                self._assist_config = config

            if self._assist_face_detector is None or detector_conf != self._assist_detector_conf:
                if self._assist_face_detector is not None:
                    self._assist_face_detector.close()
                self._assist_face_detector = MPFaceDetectorFullRange(
                    min_detection_confidence=detector_conf
                )
                self._assist_detector_conf = detector_conf
        except Exception as exc:  # pragma: no cover - runtime guard
            self._set_assist_info(f"unavailable ({exc})")
            self._assist_disabled = True
            return False

        return True

    def _set_assist_info(self, text: str) -> None:
        with self._lock:
            self._assist_last_info = text

    def _update_result_fps(self) -> None:
        now = time.perf_counter()
        if self._last_result_wall is not None:
            self._result_fps.update(now - self._last_result_wall)
        self._last_result_wall = now

    def _update_detection_from_landmarks(
        self,
        timestamp_ms: int,
        landmarks_norm: list[tuple[float, float]],
    ) -> None:
        if not landmarks_norm:
            return
        xs = [pt[0] for pt in landmarks_norm]
        ys = [pt[1] for pt in landmarks_norm]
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
        faces = [FaceDetection(landmarks_2d=landmarks_norm, bbox_norm=bbox)]
        detection = DetectionFrame(timestamp_ms=timestamp_ms, faces=faces)

        with self._latest_lock:
            self._latest_detection = detection

        area = bbox[2] * bbox[3]
        with self._lock:
            self._last_result_ts_ms = timestamp_ms
            self._last_face_ts_ms = timestamp_ms
            self._assist_last_face_area = area

        self._update_result_fps()

    def _bbox_to_roi_px(
        self,
        bbox_norm: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        pad: float,
        min_size: int = 64,
    ) -> Optional[tuple[int, int, int, int]]:
        x, y, w, h = bbox_norm
        if w <= 0 or h <= 0:
            return None
        bx = int(round(x * frame_w))
        by = int(round(y * frame_h))
        bw = max(1, int(round(w * frame_w)))
        bh = max(1, int(round(h * frame_h)))
        pad_x = int(round(bw * pad))
        pad_y = int(round(bh * pad))
        x0 = max(0, bx - pad_x)
        y0 = max(0, by - pad_y)
        x1 = min(frame_w, bx + bw + pad_x)
        y1 = min(frame_h, by + bh + pad_y)

        if (x1 - x0) < min_size:
            extra = int(round((min_size - (x1 - x0)) * 0.5))
            x0 = max(0, x0 - extra)
            x1 = min(frame_w, x1 + extra)
        if (y1 - y0) < min_size:
            extra = int(round((min_size - (y1 - y0)) * 0.5))
            y0 = max(0, y0 - extra)
            y1 = min(frame_h, y1 + extra)

        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    def _run_assist(self, frame_bgr, controls: ControlsState, timestamp_ms: int) -> None:
        if cv2 is None or self._assist_face_detector is None or self._assist_landmarker_img is None:
            self._set_assist_info("unavailable")
            return

        height, width = frame_bgr.shape[:2]
        pad = float(getattr(controls, "detection_assist_roi_pad", 0.35))

        def remap_landmarks(face_landmarks, x0: int, y0: int, rw: int, rh: int):
            out = []
            if rw <= 0 or rh <= 0:
                return out
            for lm in face_landmarks:
                fx = (x0 + (lm.x * rw)) / float(width)
                fy = (y0 + (lm.y * rh)) / float(height)
                fx = max(0.0, min(1.0, fx))
                fy = max(0.0, min(1.0, fy))
                out.append((fx, fy))
            return out

        def try_roi_landmarker(roi_px: tuple[int, int, int, int]) -> bool:
            x0, y0, x1, y1 = roi_px
            if x1 <= x0 or y1 <= y0:
                return False
            roi = frame_bgr[y0:y1, x0:x1]
            if roi.size == 0:
                return False
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            try:
                raw_landmarks = self._assist_landmarker_img.detect(roi_rgb)
            except Exception as exc:  # pragma: no cover - runtime guard
                self._set_assist_info(f"ROI error ({exc})")
                return False
            if not raw_landmarks or not raw_landmarks[0]:
                return False

            face_landmarks = raw_landmarks[0]
            rw = x1 - x0
            rh = y1 - y0
            landmarks_norm = remap_landmarks(face_landmarks, x0, y0, rw, rh)
            if not landmarks_norm:
                return False

            xs = [pt[0] for pt in landmarks_norm]
            ys = [pt[1] for pt in landmarks_norm]
            min_x = max(0.0, min(xs))
            min_y = max(0.0, min(ys))
            max_x = min(1.0, max(xs))
            max_y = min(1.0, max(ys))
            bbox_norm = (
                min_x,
                min_y,
                max(0.0, max_x - min_x),
                max(0.0, max_y - min_y),
            )
            with self._lock:
                self._assist_roi_px = self._bbox_to_roi_px(bbox_norm, width, height, pad) or roi_px
                self._assist_fail_count = 0
            self._set_assist_info("ROI OK")
            self._update_detection_from_landmarks(timestamp_ms, landmarks_norm)
            return True

        if self._assist_roi_px is not None:
            if try_roi_landmarker(self._assist_roi_px):
                return
            with self._lock:
                self._assist_fail_count += 1
                fail_count = self._assist_fail_count
            self._set_assist_info(f"ROI miss {self._assist_fail_count}")
            if fail_count < 3:
                return
            with self._lock:
                self._assist_roi_px = None

        detector_scale = float(getattr(controls, "detection_search_downscale", 1.0))
        det_frame = frame_bgr
        if abs(detector_scale - 1.0) > 1e-3:
            interp = cv2.INTER_AREA if detector_scale < 1.0 else cv2.INTER_LINEAR
            det_frame = cv2.resize(
                frame_bgr,
                None,
                fx=detector_scale,
                fy=detector_scale,
                interpolation=interp,
            )

        det_rgb = cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB)
        boxes = self._assist_face_detector.detect(det_rgb)
        if not boxes:
            self._set_assist_info("Detector no face")
            return

        best = max(boxes, key=lambda b: b[4])
        bbox_norm = (best[0], best[1], best[2], best[3])
        roi_px = self._bbox_to_roi_px(bbox_norm, width, height, pad)
        if roi_px is None:
            self._set_assist_info("Detector bad bbox")
            return

        with self._lock:
            self._assist_roi_px = roi_px
            self._assist_fail_count = 0
        self._set_assist_info("Detector -> ROI")
        try_roi_landmarker(roi_px)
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

            work_full = frame_bgr
            if controls.flip_horizontal:
                work_full = cv2.flip(work_full, 1)

            now_stamp = now_ms()
            base_scale = float(getattr(controls, "detection_downscale", 1.0))
            effective_scale = base_scale
            search_mode_active = False
            if getattr(controls, "detection_search_enable", False):
                with self._lock:
                    last_face_ts = self._last_face_ts_ms
                if last_face_ts <= 0 or (now_stamp - last_face_ts) >= int(
                    getattr(controls, "detection_search_after_ms", 700)
                ):
                    effective_scale = float(getattr(controls, "detection_search_downscale", 1.0))
                    search_mode_active = True

            small_face_active = False
            small_face_thresh = float(getattr(controls, "detection_assist_small_face_area", 0.0))
            if small_face_thresh > 0:
                with self._lock:
                    last_area = self._assist_last_face_area
                if last_area > 0.0 and last_area < small_face_thresh:
                    small_face_active = True

            assist_requested = bool(getattr(controls, "detection_assist_enable", True)) and (
                search_mode_active or small_face_active
            )
            assist_active = False
            if assist_requested and self._ensure_assist_tools(controls):
                assist_active = True

            with self._lock:
                self._search_mode_active = search_mode_active
                self._effective_downscale = effective_scale
                self._assist_active = assist_active

            used_live_stream_this_loop = True
            if assist_active:
                used_live_stream_this_loop = False
                assist_fps = max(1, int(getattr(controls, "detection_assist_fps", 8)))
                assist_interval = 1.0 / assist_fps
                now_wall = time.perf_counter()
                if self._assist_last_run_wall is not None:
                    if (now_wall - self._assist_last_run_wall) < assist_interval:
                        elapsed = now_wall - loop_start
                        sleep_time = interval - elapsed
                        if sleep_time > 0:
                            time.sleep(sleep_time)
                        continue
                self._assist_last_run_wall = now_wall

                self._run_assist(work_full, controls, now_stamp)
            else:
                work = work_full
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
            if used_live_stream_this_loop:
                while True:
                    pending = self._landmarker.drain_pending_raw()
                    if pending is None:
                        break
                    result_ts, raw_landmarks = pending
                    faces = []
                    max_area = 0.0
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
                        max_area = max(max_area, bbox[2] * bbox[3])

                    detection = DetectionFrame(timestamp_ms=result_ts, faces=faces)
                    with self._latest_lock:
                        self._latest_detection = detection

                    with self._lock:
                        self._last_result_ts_ms = result_ts
                        if faces:
                            self._last_face_ts_ms = result_ts
                            self._assist_last_face_area = max_area

                    now = time.perf_counter()
                    if self._last_result_wall is not None:
                        self._result_fps.update(now - self._last_result_wall)
                    self._last_result_wall = now

            if used_live_stream_this_loop and getattr(controls, "detection_watchdog_enable", True):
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
