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
        self._last_live_face_ts_ms = 0
        self._latest_detection: Optional[DetectionFrame] = None
        self._search_mode_active = False
        self._effective_downscale = 1.0
        self._assist_active = False
        self._assist_last_info = ""
        self._assist_roi_px: Optional[tuple[int, int, int, int]] = None
        self._assist_fail_count = 0
        self._assist_last_success_ms = 0
        self._assist_last_trigger_ms = 0
        self._assist_active_search = False
        self._assist_last_bbox_norm: Optional[tuple[float, float, float, float]] = None
        self._assist_roi_pad_dynamic = 0.0
        self._assist_last_detector_run_ms = 0
        self._assist_last_face_area = 0.0
        self._assist_disabled = False
        self._assist_last_run_wall: Optional[float] = None
        self._assist_face_detector: Optional[MPFaceDetectorFullRange] = None
        self._assist_landmarker_img: Optional[MPFaceLandmarkerImage] = None
        self._assist_config: Optional[tuple] = None
        self._assist_detector_conf: Optional[float] = None
        self._dbg_last_print_ms = 0
        self._dbg_every_ms = 250
        self._dbg_event_counter = 0
        self._dbg_prev_branch: Optional[str] = None
        self._dbg_last_sched_ms = 0
        self._dbg_console_enabled = False
        self._dbg_file_enabled = False
        self._dbg_init_logged = False

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        with self._latest_lock:
            self._latest_detection = None
        with self._lock:
            self._last_result_ts_ms = 0
            self._last_face_ts_ms = 0
            self._last_live_face_ts_ms = 0
            self._last_error = ""
            self._assist_last_face_area = 0.0
            self._assist_roi_px = None
            self._assist_fail_count = 0
            self._assist_last_success_ms = 0
            self._assist_last_trigger_ms = 0
            self._assist_active_search = False
            self._assist_last_bbox_norm = None
            self._assist_roi_pad_dynamic = 0.0
            self._assist_last_detector_run_ms = 0
            self._assist_active = False
            self._assist_last_info = ""
            self._assist_disabled = False
            self._dbg_last_print_ms = 0
            self._dbg_event_counter = 0
            self._dbg_prev_branch = None
            self._dbg_last_sched_ms = 0
            self._dbg_console_enabled = False
            self._dbg_file_enabled = False
            self._dbg_init_logged = False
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
        with self._lock:
            self._assist_active = False
            self._assist_active_search = False
            self._last_live_face_ts_ms = 0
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
            assist_active_search = self._assist_active_search
            assist_info = self._assist_last_info
            assist_roi = self._assist_roi_px
            assist_fail_count = self._assist_fail_count
            assist_last_success_ms = self._assist_last_success_ms
        age_ms = None
        if last_ts:
            age_ms = max(0, now_ms() - last_ts)
        assist_roi_size = None
        if assist_roi is not None:
            x0, y0, x1, y1 = assist_roi
            assist_roi_size = (max(0, x1 - x0), max(0, y1 - y0))
        assist_roi_text = None
        if assist_roi_size is not None:
            assist_roi_text = f"{assist_roi_size[0]}x{assist_roi_size[1]}"
        assist_last_success_age_ms = None
        if assist_last_success_ms:
            assist_last_success_age_ms = max(0, now_ms() - assist_last_success_ms)
        return {
            "submit_fps": self._submit_fps.fps,
            "result_fps": self._result_fps.fps,
            "last_result_timestamp_ms": last_ts,
            "last_result_age_ms": age_ms,
            "search_mode_active": search_mode,
            "effective_downscale": effective_downscale,
            "assist_active": assist_active,
            "assist_active_search": assist_active_search,
            "assist_roi_px": assist_roi_size,
            "assist_roi": assist_roi_text,
            "assist_fails": assist_fail_count,
            "assist_last_success_age_ms": assist_last_success_age_ms,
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

        # Assist IMAGE landmarker uses forgiving thresholds; LIVE_STREAM stays unchanged.
        assist_max_faces = 1
        assist_min_det = float(
            getattr(controls, "detection_assist_landmarker_min_face_detection_confidence", 0.25)
        )
        assist_min_presence = float(
            getattr(controls, "detection_assist_landmarker_min_face_presence_confidence", 0.25)
        )
        assist_min_tracking = float(
            getattr(controls, "detection_assist_landmarker_min_tracking_confidence", 0.10)
        )
        config = (
            model_path,
            assist_max_faces,
            assist_min_det,
            assist_min_presence,
            assist_min_tracking,
        )
        detector_conf = float(getattr(controls, "detection_assist_face_detector_min_conf", 0.35))
        debug_console = bool(getattr(controls, "detection_debug_console", False))

        created_landmarker = False
        created_detector = False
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
                created_landmarker = True

            if self._assist_face_detector is None or detector_conf != self._assist_detector_conf:
                if self._assist_face_detector is not None:
                    self._assist_face_detector.close()
                self._assist_face_detector = MPFaceDetectorFullRange(
                    min_detection_confidence=detector_conf
                )
                self._assist_detector_conf = detector_conf
                created_detector = True

            if self._assist_landmarker_img is not None:
                self._assist_landmarker_img.set_debug(debug_console)
            if self._assist_face_detector is not None:
                self._assist_face_detector.set_debug(debug_console)
        except Exception as exc:  # pragma: no cover - runtime guard
            self._set_assist_info(f"unavailable ({exc})")
            self._assist_disabled = True
            self._dbg(now_ms(), f"assist tools init failed: {exc}", force=True)
            return False

        if created_landmarker or created_detector:
            self._dbg(
                now_ms(),
                (
                    f"assist tools: landmarker=OK(new={created_landmarker}) "
                    f"detector=OK(new={created_detector}) img_conf="
                    f"{config[2]:0.2f}/{config[3]:0.2f}/{config[4]:0.2f} "
                    f"det_conf={detector_conf:0.2f}"
                ),
                force=True,
            )

        return True

    def _set_assist_info(self, text: str) -> None:
        with self._lock:
            self._assist_last_info = text

    def _dbg(self, now_ms: int, msg: str, force: bool = False) -> None:
        if not force:
            if not (self._dbg_console_enabled or self._dbg_file_enabled):
                return
            if (now_ms - self._dbg_last_print_ms) < self._dbg_every_ms:
                return
            self._dbg_last_print_ms = now_ms
        self._dbg_event_counter += 1
        line = f"[DETECT][{self._dbg_event_counter:06d}][{now_ms}] {msg}"
        if self._dbg_console_enabled or force:
            print(line, flush=True)
        if self._dbg_file_enabled:
            try:
                with open("debug_detect.log", "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except Exception:
                pass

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

        self._clear_error()
        self._update_result_fps()

    def _bbox_to_roi_px(
        self,
        bbox_norm: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        pad: float,
        min_size: int = 160,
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
            self._dbg(timestamp_ms, "assist run: unavailable (tools)", force=True)
            return

        height, width = frame_bgr.shape[:2]
        base_pad = float(getattr(controls, "detection_assist_roi_pad", 0.35))
        base_pad = max(0.25, base_pad)
        min_roi_size = 160
        min_bbox_px = 40
        fail_before_detector = 4

        with self._lock:
            if self._assist_roi_pad_dynamic <= 0.0:
                self._assist_roi_pad_dynamic = base_pad
            elif self._assist_roi_pad_dynamic < base_pad:
                self._assist_roi_pad_dynamic = base_pad
            current_roi = self._assist_roi_px
            fail_count = self._assist_fail_count
            last_ok_ms = self._assist_last_success_ms
            dyn_pad = self._assist_roi_pad_dynamic

        last_ok_age = (timestamp_ms - last_ok_ms) if last_ok_ms else None
        last_ok_text = f"{last_ok_age}ms" if last_ok_age is not None else "NA"
        roi_text = "set" if current_roi is not None else "none"
        self._dbg(
            timestamp_ms,
            (
                f"assist run: start roi={roi_text} fail={fail_count} "
                f"last_ok_age={last_ok_text} pad={base_pad:0.2f} dyn_pad={dyn_pad:0.2f}"
            ),
        )

        def clamp_roi(x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:
            x0_i = int(round(x0))
            y0_i = int(round(y0))
            x1_i = int(round(x1))
            y1_i = int(round(y1))
            x0_i = max(0, min(width - 1, x0_i))
            y0_i = max(0, min(height - 1, y0_i))
            x1_i = max(x0_i + 1, min(width, x1_i))
            y1_i = max(y0_i + 1, min(height, y1_i))
            return (x0_i, y0_i, x1_i, y1_i)

        def ensure_min_size(roi_px: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
            x0, y0, x1, y1 = roi_px
            cw = x1 - x0
            ch = y1 - y0
            if cw < min_roi_size or ch < min_roi_size:
                cx = (x0 + x1) * 0.5
                cy = (y0 + y1) * 0.5
                w = max(cw, min_roi_size)
                h = max(ch, min_roi_size)
                x0 = cx - w * 0.5
                x1 = cx + w * 0.5
                y0 = cy - h * 0.5
                y1 = cy + h * 0.5
            return clamp_roi(x0, y0, x1, y1)

        def expand_roi(roi_px: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
            x0, y0, x1, y1 = roi_px
            cx = (x0 + x1) * 0.5
            cy = (y0 + y1) * 0.5
            w = (x1 - x0) * scale
            h = (y1 - y0) * scale
            return ensure_min_size((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5))

        def smooth_roi(
            current: Optional[tuple[int, int, int, int]],
            proposed: tuple[int, int, int, int],
        ) -> tuple[int, int, int, int]:
            if current is None:
                return ensure_min_size(proposed)
            x0, y0, x1, y1 = current
            cw = x1 - x0
            ch = y1 - y0
            px0, py0, px1, py1 = proposed
            pw = px1 - px0
            ph = py1 - py0
            # Hysteresis: shrink at most 10% per successful frame.
            pw = max(pw, int(round(cw * 0.90)))
            ph = max(ph, int(round(ch * 0.90)))
            ccx = (x0 + x1) * 0.5
            ccy = (y0 + y1) * 0.5
            pcx = (px0 + px1) * 0.5
            pcy = (py0 + py1) * 0.5
            ncx = (0.7 * ccx) + (0.3 * pcx)
            ncy = (0.7 * ccy) + (0.3 * pcy)
            return ensure_min_size((ncx - pw * 0.5, ncy - ph * 0.5, ncx + pw * 0.5, ncy + ph * 0.5))

        def remap_landmarks(face_landmarks, x0: int, y0: int, rw: int, rh: int):
            out = []
            if rw <= 0 or rh <= 0:
                return out
            for lm in face_landmarks:
                # Map ROI-normalized landmark to full-frame normalized coordinates.
                fx = (x0 + (lm.x * rw)) / float(width)
                fy = (y0 + (lm.y * rh)) / float(height)
                fx = max(0.0, min(1.0, fx))
                fy = max(0.0, min(1.0, fy))
                out.append((fx, fy))
            return out

        def bbox_from_landmarks(landmarks_norm: list[tuple[float, float]]):
            if not landmarks_norm:
                return None
            xs = [pt[0] for pt in landmarks_norm]
            ys = [pt[1] for pt in landmarks_norm]
            min_x = max(0.0, min(xs))
            min_y = max(0.0, min(ys))
            max_x = min(1.0, max(xs))
            max_y = min(1.0, max(ys))
            w = max(0.0, max_x - min_x)
            h = max(0.0, max_y - min_y)
            if w <= 0.0 or h <= 0.0:
                return None
            return (min_x, min_y, w, h)

        def bbox_valid(
            bbox_norm: tuple[float, float, float, float],
            roi_px: Optional[tuple[int, int, int, int]],
        ) -> bool:
            x, y, w, h = bbox_norm
            if w <= 0.0 or h <= 0.0:
                return False
            bw_px = w * width
            bh_px = h * height
            if bw_px < min_bbox_px or bh_px < min_bbox_px:
                return False
            if (bw_px * bh_px) < (min_bbox_px * min_bbox_px * 0.5):
                return False
            cx_px = (x + w * 0.5) * width
            cy_px = (y + h * 0.5) * height
            if roi_px is not None:
                rx0, ry0, rx1, ry1 = roi_px
                if cx_px < rx0 or cx_px > rx1 or cy_px < ry0 or cy_px > ry1:
                    return False
            return True

        last_reason = ""

        def try_roi_landmarker(roi_px: tuple[int, int, int, int]) -> bool:
            nonlocal last_reason
            last_reason = ""
            roi_in = roi_px
            roi_px = ensure_min_size(roi_px)
            tags = []
            in_w = roi_in[2] - roi_in[0]
            in_h = roi_in[3] - roi_in[1]
            if in_w < min_roi_size or in_h < min_roi_size:
                tags.append("minsize")
            if roi_in[0] < 0 or roi_in[1] < 0 or roi_in[2] > width or roi_in[3] > height:
                tags.append("clamped")
            with self._lock:
                fail_count = self._assist_fail_count
                last_ok_ms = self._assist_last_success_ms
            last_ok_age = (timestamp_ms - last_ok_ms) if last_ok_ms else None
            rw = roi_px[2] - roi_px[0]
            rh = roi_px[3] - roi_px[1]
            tag_text = f" tags={'+'.join(tags)}" if tags else ""
            last_ok_text = f"{last_ok_age}ms" if last_ok_age is not None else "NA"
            self._dbg(
                timestamp_ms,
                f"LM_ROI try: roi={rw}x{rh} fails={fail_count} last_ok_age={last_ok_text}{tag_text}",
            )
            x0, y0, x1, y1 = roi_px
            if x1 <= x0 or y1 <= y0:
                last_reason = "bad roi"
                return False
            roi_bgr = frame_bgr[y0:y1, x0:x1].copy()
            if roi_bgr.size == 0:
                last_reason = "empty roi"
                return False
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            try:
                raw_landmarks = self._assist_landmarker_img.detect(roi_rgb)
            except Exception as exc:  # pragma: no cover - runtime guard
                last_reason = f"error {exc}"
                self._set_assist_info(f"ROI error ({exc})")
                return False
            if not raw_landmarks or not raw_landmarks[0]:
                last_reason = "no face"
                return False

            face_landmarks = raw_landmarks[0]
            rw = x1 - x0
            rh = y1 - y0
            landmarks_norm = remap_landmarks(face_landmarks, x0, y0, rw, rh)
            if not landmarks_norm:
                last_reason = "no landmarks"
                return False

            bbox_norm = bbox_from_landmarks(landmarks_norm)
            if bbox_norm is None:
                last_reason = "bad bbox"
                return False
            if not bbox_valid(bbox_norm, roi_px):
                last_reason = "bbox invalid"
                return False

            faces_count = len(raw_landmarks or [])
            lm_pts = len(face_landmarks)
            area = bbox_norm[2] * bbox_norm[3]
            self._dbg(
                timestamp_ms,
                (
                    f"LM_ROI OK: faces={faces_count} lm_pts={lm_pts} "
                    f"bbox_norm=({bbox_norm[0]:0.3f},{bbox_norm[1]:0.3f},"
                    f"{bbox_norm[2]:0.3f},{bbox_norm[3]:0.3f}) area={area:0.4f}"
                ),
            )

            with self._lock:
                pad_dynamic = max(base_pad, self._assist_roi_pad_dynamic)
            proposed_roi = self._bbox_to_roi_px(
                bbox_norm,
                width,
                height,
                pad_dynamic,
                min_size=min_roi_size,
            )
            if proposed_roi is None:
                last_reason = "roi invalid"
                return False

            new_roi = smooth_roi(roi_px, proposed_roi)
            cw = max(1, rw)
            ch = max(1, rh)
            pw = proposed_roi[2] - proposed_roi[0]
            ph = proposed_roi[3] - proposed_roi[1]
            ratio_w = pw / float(cw)
            ratio_h = ph / float(ch)
            ccx = (roi_px[0] + roi_px[2]) * 0.5
            ccy = (roi_px[1] + roi_px[3]) * 0.5
            ncx = (new_roi[0] + new_roi[2]) * 0.5
            ncy = (new_roi[1] + new_roi[3]) * 0.5
            dx = ncx - ccx
            dy = ncy - ccy
            new_w = new_roi[2] - new_roi[0]
            new_h = new_roi[3] - new_roi[1]
            update_tags = []
            if new_w <= min_roi_size or new_h <= min_roi_size:
                update_tags.append("minsize")
            if new_roi[0] <= 0 or new_roi[1] <= 0 or new_roi[2] >= width or new_roi[3] >= height:
                update_tags.append("clamped")
            update_tag_text = f" tags={'+'.join(update_tags)}" if update_tags else ""
            self._dbg(
                timestamp_ms,
                (
                    f"ROI update from LM: px=({new_roi[0]},{new_roi[1]})-"
                    f"({new_roi[2]},{new_roi[3]}) size={new_w}x{new_h} "
                    f"shrink={ratio_w:0.2f}/{ratio_h:0.2f} center_shift={dx:0.1f}px,{dy:0.1f}px"
                    f"{update_tag_text}"
                ),
            )
            with self._lock:
                self._assist_roi_px = new_roi
                self._assist_fail_count = 0
                self._assist_last_success_ms = timestamp_ms
                self._assist_last_bbox_norm = bbox_norm
                self._assist_roi_pad_dynamic = max(base_pad, self._assist_roi_pad_dynamic * 0.9)
            self._set_assist_info("ROI OK")
            self._update_detection_from_landmarks(timestamp_ms, landmarks_norm)
            return True

        def handle_roi_failure(roi_px: tuple[int, int, int, int]) -> bool:
            nonlocal last_reason
            with self._lock:
                self._assist_fail_count += 1
                fail_count = self._assist_fail_count
                old_pad = max(base_pad, self._assist_roi_pad_dynamic)
                new_pad = min(old_pad * 1.35, 1.25)
                self._assist_roi_pad_dynamic = new_pad
            growth = new_pad / max(0.01, old_pad)
            expanded_roi = expand_roi(roi_px, growth)
            with self._lock:
                self._assist_roi_px = expanded_roi
            if last_reason:
                info = f"ROI FAIL {fail_count} ({last_reason}, pad {new_pad:0.2f})"
            else:
                info = f"ROI FAIL {fail_count} (pad {new_pad:0.2f})"
            self._set_assist_info(info)
            will_clear = fail_count >= fail_before_detector
            next_step = "FD" if will_clear else "ROI"
            reason_text = last_reason or "unknown"
            self._dbg(
                timestamp_ms,
                (
                    f"LM_ROI FAIL: faces=0 fail_count={fail_count} reason={reason_text} "
                    f"(will_expand_roi=True will_clear_roi={will_clear} next={next_step})"
                ),
            )
            return will_clear

        if current_roi is not None:
            if try_roi_landmarker(current_roi):
                return
            if not handle_roi_failure(current_roi):
                return
            with self._lock:
                self._assist_roi_px = None

        detector_min_interval = max(
            100,
            int(round(1000.0 / max(1, int(getattr(controls, "detection_fps", 20))))),
        )
        detector_now_ms = timestamp_ms
        with self._lock:
            last_detector_ms = self._assist_last_detector_run_ms
        if last_detector_ms and (detector_now_ms - last_detector_ms) < detector_min_interval:
            self._set_assist_info("Detector wait")
            self._dbg(
                timestamp_ms,
                (
                    f"FD wait: last={last_detector_ms} now={detector_now_ms} "
                    f"min_interval={detector_min_interval}ms"
                ),
            )
            return
        with self._lock:
            self._assist_last_detector_run_ms = detector_now_ms
        self._set_assist_info("Detector search")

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
            self._dbg(timestamp_ms, f"FD run: n=0 scale={detector_scale:0.2f}")
            self._set_assist_info("Detector no face")
            return

        best = max(boxes, key=lambda b: b[4])
        bbox_norm = (best[0], best[1], best[2], best[3])
        area = bbox_norm[2] * bbox_norm[3]
        self._dbg(
            timestamp_ms,
            (
                f"FD run: n={len(boxes)} best_conf={best[4]:0.2f} "
                f"bbox_norm=({bbox_norm[0]:0.3f},{bbox_norm[1]:0.3f},"
                f"{bbox_norm[2]:0.3f},{bbox_norm[3]:0.3f}) area={area:0.4f} "
                f"scale={detector_scale:0.2f}"
            ),
        )
        roi_px = self._bbox_to_roi_px(bbox_norm, width, height, base_pad, min_size=min_roi_size)
        if roi_px is None:
            self._set_assist_info("Detector bad bbox")
            self._dbg(
                timestamp_ms,
                (
                    f"FD bbox invalid: bbox_norm=("
                    f"{bbox_norm[0]:0.3f},{bbox_norm[1]:0.3f},{bbox_norm[2]:0.3f},{bbox_norm[3]:0.3f})"
                ),
            )
            return

        roi_w = roi_px[2] - roi_px[0]
        roi_h = roi_px[3] - roi_px[1]
        roi_tags = []
        if roi_w <= min_roi_size or roi_h <= min_roi_size:
            roi_tags.append("minsize")
        if roi_px[0] <= 0 or roi_px[1] <= 0 or roi_px[2] >= width or roi_px[3] >= height:
            roi_tags.append("clamped")
        roi_tag_text = f" tags={'+'.join(roi_tags)}" if roi_tags else ""
        self._dbg(
            timestamp_ms,
            (
                f"ROI set from FD: px=({roi_px[0]},{roi_px[1]})-"
                f"({roi_px[2]},{roi_px[3]}) size={roi_w}x{roi_h} "
                f"pad={base_pad:0.2f}{roi_tag_text}"
            ),
        )

        with self._lock:
            self._assist_roi_px = roi_px
            self._assist_fail_count = 0
            self._assist_roi_pad_dynamic = base_pad
            self._assist_last_bbox_norm = bbox_norm
        self._set_assist_info("Detector found bbox")

        if try_roi_landmarker(roi_px):
            return
        handle_roi_failure(roi_px)

    def _run(self) -> None:
        if cv2 is None:
            self._set_error("OpenCV is not available for detection.")
            self._set_running(False)
            return

        while not self._stop_event.is_set():
            controls = self._get_controls_snapshot()
            debug_console = bool(getattr(controls, "detection_debug_console", False))
            debug_to_file = bool(getattr(controls, "detection_debug_to_file", False))
            self._dbg_console_enabled = debug_console
            self._dbg_file_enabled = debug_to_file
            if not self._dbg_init_logged:
                init_w = int(getattr(controls, "input_width", 0))
                init_h = int(getattr(controls, "input_height", 0))
                search_on = "ON" if bool(getattr(controls, "detection_search_enable", False)) else "OFF"
                assist_on = "ON" if bool(getattr(controls, "detection_assist_enable", True)) else "OFF"
                self._dbg(
                    now_ms(),
                    (
                        f"init W={init_w} H={init_h} fps_cap={int(getattr(controls, 'detection_fps', 0))} "
                        f"downscale={float(getattr(controls, 'detection_downscale', 1.0)):0.2f} "
                        f"search={search_on} after={int(getattr(controls, 'detection_search_after_ms', 0))}ms "
                        f"assist={assist_on} "
                        f"pad={float(getattr(controls, 'detection_assist_roi_pad', 0.0)):0.2f} "
                        f"minconf={float(getattr(controls, 'detection_assist_face_detector_min_conf', 0.0)):0.2f} "
                        f"small_area={float(getattr(controls, 'detection_assist_small_face_area', 0.0)):0.3f}"
                    ),
                    force=True,
                )
                self._dbg_init_logged = True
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
                    last_live_face_ts = self._last_live_face_ts_ms
                if last_live_face_ts <= 0 or (now_stamp - last_live_face_ts) >= int(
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

            search_after_ms = int(getattr(controls, "detection_search_after_ms", 700))
            assist_hold_ms = max(0, search_after_ms)
            landmarks_recent_ms = max(250, search_after_ms)
            landmarks_ok_window_ms = max(120, int(round(interval * 1000.0 * 2.0)))
            assist_fps = desired_fps
            assist_enable = bool(getattr(controls, "detection_assist_enable", True))
            explicit_assist_trigger = bool(getattr(controls, "detection_assist_force_search", False))

            with self._lock:
                last_live_face_ts = self._last_live_face_ts_ms
                last_result_ts = self._last_result_ts_ms
                last_trigger_ms = self._assist_last_trigger_ms

            face_age_ms = (now_stamp - last_live_face_ts) if last_live_face_ts > 0 else None
            result_age_ms = (now_stamp - last_result_ts) if last_result_ts > 0 else None
            landmarks_ok_now = (
                face_age_ms is not None
                and face_age_ms <= landmarks_ok_window_ms
            )
            landmarks_recent = (
                face_age_ms is not None
                and face_age_ms <= landmarks_recent_ms
            )

            assist_trigger = assist_enable and (
                search_mode_active or small_face_active or explicit_assist_trigger
            ) and (not landmarks_recent)
            if assist_trigger:
                with self._lock:
                    self._assist_last_trigger_ms = now_stamp
                last_trigger_ms = now_stamp

            assist_recent = last_trigger_ms > 0 and (now_stamp - last_trigger_ms) <= assist_hold_ms
            assist_search_requested = assist_enable and (
                assist_trigger or assist_recent
            ) and (not landmarks_recent)

            assist_search_active = False
            assist_reason = "disabled"
            if not assist_enable:
                assist_reason = "disabled"
            elif not assist_search_requested:
                assist_reason = "landmarks_ok" if landmarks_recent else "idle"
            elif not self._ensure_assist_tools(controls):
                assist_reason = "no_tools"
            else:
                assist_search_active = True
                if search_mode_active:
                    assist_reason = "search"
                elif small_face_active:
                    assist_reason = "small_face"
                elif explicit_assist_trigger:
                    assist_reason = "manual"
                else:
                    assist_reason = "hold"

            branch = "ASSIST_SEARCH" if assist_search_active else "NORMAL"
            if self._dbg_prev_branch != branch or (now_stamp - self._dbg_last_sched_ms) >= 1000:
                self._dbg(
                    now_stamp,
                    (
                        f"sched branch={branch} det_fps={desired_fps} assist_fps={assist_fps} "
                        f"landmarks_ok_now={1 if landmarks_ok_now else 0} "
                        f"landmarks_recent={1 if landmarks_recent else 0} "
                        f"assist_trigger={1 if assist_trigger else 0} "
                        f"assist_recent={1 if assist_recent else 0} hold_ms={assist_hold_ms} "
                        f"search={1 if search_mode_active else 0} small_face={1 if small_face_active else 0} "
                        f"reason={assist_reason} face_age_ms="
                        f"{face_age_ms if face_age_ms is not None else 'NA'} result_age_ms="
                        f"{result_age_ms if result_age_ms is not None else 'NA'}"
                    ),
                )
                self._dbg_prev_branch = branch
                self._dbg_last_sched_ms = now_stamp

            with self._lock:
                self._search_mode_active = search_mode_active
                self._effective_downscale = effective_scale
                self._assist_active = assist_search_active
                self._assist_active_search = assist_search_active

            used_live_stream_this_loop = True
            if assist_search_active:
                used_live_stream_this_loop = False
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
                self._assist_last_run_wall = None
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

                stats = self._landmarker.get_stats()
                pending_raw = int(stats.get("pending_raw", 0) or 0)
                self._dbg(timestamp, f"LS submit: ts={timestamp} pending={pending_raw}")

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
                            self._last_live_face_ts_ms = result_ts
                            self._assist_last_face_area = max_area

                    self._clear_error()
                    result_now_ms = now_ms()
                    age_ms = max(0, result_now_ms - result_ts)
                    self._dbg(result_now_ms, f"LS result: faces={len(faces)} age={age_ms}ms")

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
                    self._dbg(now_stamp, "WATCHDOG RESTART live_stream (unexpected in assist?)", force=True)
                    try:
                        self._landmarker.restart()
                        self._set_error("Landmarker watchdog restart.")
                        with self._lock:
                            self._last_result_ts_ms = 0
                            self._last_face_ts_ms = 0
                            self._last_live_face_ts_ms = 0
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

    def _clear_error(self) -> None:
        with self._lock:
            self._last_error = ""

    def _set_running(self, value: bool) -> None:
        with self._lock:
            self._running = value
