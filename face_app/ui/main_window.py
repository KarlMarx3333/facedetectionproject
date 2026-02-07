"""Main window for Face App."""

from __future__ import annotations

import threading
import time

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QWidget

from ..core.capture import CaptureService
from ..core.frame_pipeline import ControlsState, FramePipeline
from ..core.threading import DetectorWorker
from ..core.timing import RollingFPS, monotonic_time, resource_path
from ..detection.mp_face_landmarker import MPFaceLandmarker
from .output_window import OutputWindow
from .widgets import ControlsWidget, PreviewWidget


class MainWindow(QMainWindow):
    """Primary application window."""
    _frame_ready = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Face App")

        self._capture = CaptureService()
        self._landmarker: MPFaceLandmarker | None = None
        self._detector: DetectorWorker | None = None
        self._detection_error = ""
        self._last_detection_config: tuple[int, float, float, float] | None = None
        self._output_window: OutputWindow | None = None

        self._preview = PreviewWidget(self)
        self._controls = ControlsWidget(
            self,
            on_start_camera=self.start_camera_from_controls,
            on_stop_camera=self.stop_camera,
            on_restart_camera=self.restart_camera_from_controls,
            on_toggle_detection=self.toggle_detection_from_controls,
            on_restart_detection=self.restart_detection_from_controls,
            on_toggle_output_window=self.toggle_output_window,
        )

        central = QWidget(self)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._preview, stretch=3)
        layout.addWidget(self._controls, stretch=1)
        self.setCentralWidget(central)

        self._pipeline = FramePipeline(self._controls.get_controls_snapshot, self._capture, None)
        self._ui_fps = RollingFPS()
        self._last_present_time = monotonic_time()
        self._last_capture_running = False
        self._tick_hz = 60.0
        self._tick_dt = 1.0 / self._tick_hz
        self._max_steps_per_event = 3
        self._render_stop = threading.Event()
        self._render_thread: threading.Thread | None = None
        self._render_lock = threading.Lock()
        self._latest_result = None
        self._latest_result_seq = 0
        self._presented_result_seq = 0
        self._present_pending = False
        self._preview_enabled = True

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()
        self._frame_ready.connect(self._present_latest_result, Qt.QueuedConnection)
        self._start_render_loop()

        self.start_camera_from_controls(self._controls.get_controls_snapshot())

    def start_camera_from_controls(self, controls: ControlsState) -> None:
        ok = self._capture.start(
            controls.input_device_index,
            controls.input_width,
            controls.input_height,
            controls.input_fps,
        )
        if ok:
            self._controls.set_camera_status(
                f"Camera running (device {controls.input_device_index})"
            )
            self._last_capture_running = True
            if controls.detection_enable:
                self._start_detector_from_controls(controls)
            else:
                self._controls.set_detection_status("Detection disabled (toggle to enable).")
        else:
            error = self._capture.last_error() or "Unable to start camera."
            self._controls.set_camera_status(f"Error: {error}")
            self._last_capture_running = False
            self.stop_detector()

    def stop_camera(self) -> None:
        self.stop_detector()
        self._capture.stop()
        self._controls.set_camera_status("Camera stopped.")
        self._last_capture_running = False

    def restart_camera_from_controls(self, controls: ControlsState) -> None:
        self.stop_camera()
        self.start_camera_from_controls(controls)

    def toggle_detection_from_controls(self, controls: ControlsState) -> None:
        if not controls.detection_enable:
            self.stop_detector()
            self._controls.set_detection_status("Detection disabled (toggle to enable).")
            return
        if self._capture.is_running():
            self._start_detector_from_controls(controls)
        else:
            self._controls.set_detection_status("Detection disabled (camera not running).")

    def restart_detection_from_controls(self, controls: ControlsState) -> None:
        self.stop_detector()
        if controls.detection_enable and self._capture.is_running():
            self._start_detector_from_controls(controls)
        elif not controls.detection_enable:
            self._controls.set_detection_status("Detection disabled (toggle to enable).")
        else:
            self._controls.set_detection_status("Detection disabled (camera not running).")

    def _start_detector_from_controls(self, controls: ControlsState) -> None:
        if not controls.detection_enable:
            self._controls.set_detection_status("Detection disabled (toggle to enable).")
            self._pipeline.set_detector(None)
            return

        detection_config = self._get_detection_config(controls)
        if self._landmarker is None or detection_config != self._last_detection_config:
            if self._detector is not None:
                self._detector.stop()
                self._detector = None
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None
            try:
                model_path = resource_path("assets/models/face_landmarker.task")
                self._landmarker = MPFaceLandmarker(
                    model_path=model_path,
                    max_num_faces=int(detection_config[0]),
                    min_face_detection_confidence=detection_config[1],
                    min_face_presence_confidence=detection_config[2],
                    min_tracking_confidence=detection_config[3],
                )
                self._detection_error = ""
                self._last_detection_config = detection_config
            except RuntimeError as exc:
                self._detection_error = str(exc)
                self._controls.set_detection_status(f"Detection disabled: {self._detection_error}")
                self._pipeline.set_detector(None)
                self._landmarker = None
                return

        if self._detector is None:
            self._detector = DetectorWorker(
                self._capture,
                self._landmarker,
                self._controls.get_controls_snapshot,
            )

        self._detector.start()
        self._pipeline.set_detector(self._detector)
        self._controls.set_detection_status("Detection running.")

    def stop_detector(self) -> None:
        if self._detector is not None:
            self._detector.stop()
        self._pipeline.set_detector(None)

    def _on_tick(self) -> None:
        preview_enabled = self.isVisible() and self.isActiveWindow()
        with self._render_lock:
            self._preview_enabled = preview_enabled
        self._sync_capture_status()
        self._sync_detection_status()

    def _present_latest_result(self) -> None:
        with self._render_lock:
            result = self._latest_result
            result_seq = self._latest_result_seq
            self._present_pending = False

        if result is None or result_seq == self._presented_result_seq:
            return

        self._presented_result_seq = result_seq

        if self.isVisible() and self.isActiveWindow():
            self._preview.set_frame(result.preview_bgr)
        now = monotonic_time()
        ui_dt = now - self._last_present_time
        self._last_present_time = now
        if ui_dt <= 0.0:
            ui_dt = self._tick_dt
        fps = self._ui_fps.update(ui_dt)
        self._controls.set_ui_fps(fps)
        if self._output_window is not None and self._output_window.isVisible():
            self._output_window.set_frame(result.output_bgr)

    def _sync_capture_status(self) -> None:
        running = self._capture.is_running()
        if running == self._last_capture_running:
            return

        if running:
            self._controls.set_camera_status("Camera running.")
        else:
            error = self._capture.last_error()
            if error:
                self._controls.set_camera_status(f"Error: {error}")
            else:
                self._controls.set_camera_status("Camera stopped.")

        self._last_capture_running = running

    def _sync_detection_status(self) -> None:
        snapshot = self._controls.get_controls_snapshot()
        if self._detection_error:
            self._controls.set_detection_status(f"Detection disabled: {self._detection_error}")
            return
        if not snapshot.detection_enable:
            self._controls.set_detection_status("Detection disabled (toggle to enable).")
            return
        if self._detector is None:
            self._controls.set_detection_status("Detection unavailable.")
            return

        status = self._detector.get_status()
        error = status.get("last_error")
        submit_fps = status.get("submit_fps", 0.0)
        result_fps = status.get("result_fps", 0.0)
        age_ms = status.get("last_result_age_ms")
        search_mode = status.get("search_mode_active", False)
        effective_downscale = status.get("effective_downscale")
        assist_active = status.get("assist_active", False)
        assist_roi = status.get("assist_roi_px")
        assist_roi_text = status.get("assist_roi")
        assist_fails = status.get("assist_fails")
        assist_last_success_age_ms = status.get("assist_last_success_age_ms")
        assist_info = status.get("assist_info")
        detector_running = self._detector.is_running()
        watchdog_ms = int(getattr(snapshot, "detection_watchdog_restart_ms", 5000))
        has_recent_result = isinstance(age_ms, (int, float)) and age_ms <= watchdog_ms
        error_active = bool(error) and (not detector_running or not has_recent_result)

        if not snapshot.detection_enable:
            self._controls.set_detection_status("Detection disabled (toggle to enable).")
        elif not detector_running:
            if error:
                self._controls.set_detection_status(f"Detection stopped: {error}")
            else:
                self._controls.set_detection_status("Detection stopped.")
        elif error_active:
            self._controls.set_detection_status(f"Detection error: {error}")
        else:
            age_text = f", age {age_ms} ms" if isinstance(age_ms, (int, float)) else ""
            search_text = "search ON" if search_mode else "search OFF"
            ds_text = (
                f", scale {effective_downscale:0.2f}x"
                if isinstance(effective_downscale, (int, float))
                else ""
            )
            assist_text = ""
            assist_parts = []
            roi_text = None
            if isinstance(assist_roi_text, str) and assist_roi_text:
                roi_text = assist_roi_text
            elif isinstance(assist_roi, (tuple, list)) and len(assist_roi) == 2:
                roi_text = f"{assist_roi[0]}x{assist_roi[1]}"
            if roi_text:
                assist_parts.append(f"ROI {roi_text}")
            if isinstance(assist_fails, int):
                assist_parts.append(f"fail {assist_fails}")
            if isinstance(assist_last_success_age_ms, int):
                assist_parts.append(f"last {assist_last_success_age_ms} ms")
            if assist_info:
                assist_parts.append(assist_info)
            if assist_active or assist_parts:
                state_text = "ON" if assist_active else "OFF"
                if assist_parts:
                    assist_text = f", assist {state_text} ({', '.join(assist_parts)})"
                else:
                    assist_text = f", assist {state_text}"
            last_issue_text = f", last issue: {error}" if error else ""
            self._controls.set_detection_status(
                f"Detection running (submit {submit_fps:0.1f} / results {result_fps:0.1f} FPS"
                f"{age_text}, {search_text}{ds_text}{assist_text}{last_issue_text})"
            )

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self._stop_render_loop()
        if self._output_window is not None:
            self._output_window.close()
        self.stop_detector()
        if self._landmarker is not None:
            self._landmarker.close()
        self._capture.stop()
        super().closeEvent(event)

    def _get_detection_config(self, controls: ControlsState) -> tuple[int, float, float, float]:
        return (
            int(getattr(controls, "detection_max_faces", 1)),
            float(getattr(controls, "detection_min_face_detection_confidence", 0.6)),
            float(getattr(controls, "detection_min_face_presence_confidence", 0.6)),
            float(getattr(controls, "detection_min_tracking_confidence", 0.6)),
        )

    def toggle_output_window(self) -> None:
        if self._output_window is None:
            self._output_window = OutputWindow(self)
            self._output_window.show()
            return
        if self._output_window.isVisible():
            self._output_window.close()
            self._output_window = None
        else:
            self._output_window.show()

    def _start_render_loop(self) -> None:
        if self._render_thread is not None and self._render_thread.is_alive():
            return
        self._render_stop.clear()
        self._render_thread = threading.Thread(
            target=self._run_render_loop,
            name="FramePipelineLoop",
            daemon=True,
        )
        self._render_thread.start()

    def _stop_render_loop(self) -> None:
        self._render_stop.set()
        if self._render_thread is not None:
            self._render_thread.join(timeout=1.0)
        self._render_thread = None

    def _run_render_loop(self) -> None:
        last_time = monotonic_time()
        accum = 0.0
        while not self._render_stop.is_set():
            now = monotonic_time()
            dt = now - last_time
            last_time = now
            if dt < 0.0:
                dt = 0.0
            accum += dt

            steps = 0
            while (
                accum >= self._tick_dt
                and steps < self._max_steps_per_event
                and not self._render_stop.is_set()
            ):
                with self._render_lock:
                    preview_enabled = self._preview_enabled
                result = self._pipeline.tick(self._tick_dt, preview_enabled=preview_enabled)
                should_emit = False
                with self._render_lock:
                    self._latest_result = result
                    self._latest_result_seq += 1
                    if not self._present_pending:
                        self._present_pending = True
                        should_emit = True
                if should_emit:
                    self._frame_ready.emit()
                accum -= self._tick_dt
                steps += 1

            if accum > 0.25:
                accum = 0.0

            if steps == 0:
                sleep_for = self._tick_dt - accum
                if sleep_for > 0.0:
                    time.sleep(min(sleep_for, 0.005))
                else:
                    time.sleep(0.001)
