"""UI widgets for Face App."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.frame_pipeline import ControlsState, clone_controls
from .video_frame_widget import VideoFrameWidget


class PreviewWidget(QWidget):
    """Preview widget that renders numpy frames."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._viewer = VideoFrameWidget(keep_aspect=True, parent=self)
        self._viewer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._viewer)

    def set_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        self._viewer.set_frame(frame_bgr)

class ControlsWidget(QWidget):
    """Control panel with camera inputs and detection settings."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        on_start_camera: Optional[Callable[[ControlsState], None]] = None,
        on_stop_camera: Optional[Callable[[], None]] = None,
        on_restart_camera: Optional[Callable[[ControlsState], None]] = None,
        on_toggle_detection: Optional[Callable[[ControlsState], None]] = None,
        on_restart_detection: Optional[Callable[[ControlsState], None]] = None,
        on_toggle_output_window: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._state = ControlsState()
        self._on_start_camera = on_start_camera
        self._on_stop_camera = on_stop_camera
        self._on_restart_camera = on_restart_camera
        self._on_toggle_detection = on_toggle_detection
        self._on_restart_detection = on_restart_detection
        self._on_toggle_output_window = on_toggle_output_window

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        root_layout.addWidget(scroll)

        content = QWidget(scroll)
        scroll.setWidget(content)

        self._ui_fps_label = QLabel("UI FPS: --")
        self._camera_status_label = QLabel("Camera: idle")
        self._camera_status_label.setWordWrap(True)
        self._detection_status_label = QLabel("Detection: idle")
        self._detection_status_label.setWordWrap(True)

        self._resolution_presets = {
            "640x480": (640, 480),
            "1280x720": (1280, 720),
        }
        self._downscale_presets = {
            "1.0x": 1.0,
            "0.75x": 0.75,
            "0.5x": 0.5,
        }
        self._search_downscale_presets = {
            "1.0x": 1.0,
            "0.75x": 0.75,
            "0.5x": 0.5,
        }

        layout = QVBoxLayout(content)
        layout.addWidget(self._build_input_group())
        layout.addWidget(self._build_detection_group())
        layout.addWidget(self._build_tracking_group())
        layout.addWidget(self._build_autoframe_group())
        layout.addWidget(self._build_censor_group())
        layout.addWidget(self._build_debug_group())
        layout.addStretch(1)

        self.setMinimumWidth(320)

    def get_controls_snapshot(self) -> ControlsState:
        return clone_controls(self._state)

    def set_ui_fps(self, fps: float) -> None:
        self._ui_fps_label.setText(f"UI FPS: {fps:0.1f}")

    def set_camera_status(self, text: str) -> None:
        self._camera_status_label.setText(text)

    def set_detection_status(self, text: str) -> None:
        self._detection_status_label.setText(text)

    def _set_attr(self, name: str, value) -> None:
        setattr(self._state, name, value)

    def _build_input_group(self) -> QGroupBox:
        group = QGroupBox("Input")
        layout = QFormLayout(group)

        device_combo = QComboBox()
        device_combo.addItems([str(i) for i in range(6)])
        device_combo.setCurrentText(str(self._state.input_device_index))
        device_combo.currentTextChanged.connect(
            lambda value: self._set_attr("input_device_index", int(value))
        )

        resolution_combo = QComboBox()
        for label in self._resolution_presets.keys():
            resolution_combo.addItem(label)
        current_label = f"{self._state.input_width}x{self._state.input_height}"
        if current_label in self._resolution_presets:
            resolution_combo.setCurrentText(current_label)
        else:
            resolution_combo.setCurrentIndex(0)
            self._apply_resolution(resolution_combo.currentText())
        resolution_combo.currentTextChanged.connect(self._apply_resolution)

        fps_combo = QComboBox()
        fps_combo.addItems(["30", "60"])
        fps_combo.setCurrentText(str(self._state.input_fps))
        fps_combo.currentTextChanged.connect(lambda value: self._set_attr("input_fps", int(value)))

        flip = QCheckBox("Flip Horizontal")
        flip.setChecked(self._state.flip_horizontal)
        flip.toggled.connect(lambda value: self._set_attr("flip_horizontal", bool(value)))

        button_row = QWidget()
        button_layout = QHBoxLayout(button_row)
        button_layout.setContentsMargins(0, 0, 0, 0)

        start_button = QPushButton("Start")
        start_button.clicked.connect(self._handle_start)
        stop_button = QPushButton("Stop")
        stop_button.clicked.connect(self._handle_stop)
        restart_button = QPushButton("Restart")
        restart_button.clicked.connect(self._handle_restart)

        button_layout.addWidget(start_button)
        button_layout.addWidget(stop_button)
        button_layout.addWidget(restart_button)

        layout.addRow("Device", device_combo)
        layout.addRow("Resolution", resolution_combo)
        layout.addRow("FPS", fps_combo)
        layout.addRow("", flip)
        layout.addRow("", button_row)
        layout.addRow("Status", self._camera_status_label)

        return group

    def _build_detection_group(self) -> QGroupBox:
        group = QGroupBox("Detection")
        layout = QFormLayout(group)

        enable = QCheckBox("Enable")
        enable.setChecked(self._state.detection_enable)
        enable.toggled.connect(self._handle_detection_toggle)

        fps = QSpinBox()
        fps.setRange(5, 60)
        fps.setValue(self._state.detection_fps)
        fps.valueChanged.connect(lambda value: self._set_attr("detection_fps", int(value)))

        downscale = QComboBox()
        for label in self._downscale_presets.keys():
            downscale.addItem(label)
        chosen_label = None
        for label, value in self._downscale_presets.items():
            if float(value) == float(self._state.detection_downscale):
                chosen_label = label
                break
        if chosen_label is None:
            chosen_label = "1.0x"
            downscale.setCurrentText(chosen_label)
            self._apply_downscale(chosen_label)
        else:
            downscale.setCurrentText(chosen_label)
        downscale.currentTextChanged.connect(self._apply_downscale)

        max_faces = QSpinBox()
        max_faces.setRange(1, 4)
        max_faces.setValue(self._state.detection_max_faces)
        max_faces.valueChanged.connect(lambda value: self._set_attr("detection_max_faces", int(value)))

        search_enable = QCheckBox("Search Mode")
        search_enable.setChecked(self._state.detection_search_enable)
        search_enable.toggled.connect(lambda value: self._set_attr("detection_search_enable", bool(value)))

        search_after = QSpinBox()
        search_after.setRange(100, 5000)
        search_after.setSingleStep(100)
        search_after.setValue(self._state.detection_search_after_ms)
        search_after.valueChanged.connect(
            lambda value: self._set_attr("detection_search_after_ms", int(value))
        )

        search_downscale = QComboBox()
        for label in self._search_downscale_presets.keys():
            search_downscale.addItem(label)
        search_label = None
        for label, value in self._search_downscale_presets.items():
            if float(value) == float(self._state.detection_search_downscale):
                search_label = label
                break
        if search_label is None:
            search_label = "1.0x"
            search_downscale.setCurrentText(search_label)
            self._apply_search_downscale(search_label)
        else:
            search_downscale.setCurrentText(search_label)
        search_downscale.currentTextChanged.connect(self._apply_search_downscale)

        assist_enable = QCheckBox("Reacquire Assist")
        assist_enable.setChecked(self._state.detection_assist_enable)
        assist_enable.toggled.connect(
            lambda value: self._set_attr("detection_assist_enable", bool(value))
        )

        assist_pad = QDoubleSpinBox()
        assist_pad.setRange(0.0, 1.0)
        assist_pad.setSingleStep(0.05)
        assist_pad.setDecimals(2)
        assist_pad.setValue(self._state.detection_assist_roi_pad)
        assist_pad.valueChanged.connect(
            lambda value: self._set_attr("detection_assist_roi_pad", float(value))
        )

        assist_min_conf = QDoubleSpinBox()
        assist_min_conf.setRange(0.0, 1.0)
        assist_min_conf.setSingleStep(0.05)
        assist_min_conf.setDecimals(2)
        assist_min_conf.setValue(self._state.detection_assist_face_detector_min_conf)
        assist_min_conf.valueChanged.connect(
            lambda value: self._set_attr("detection_assist_face_detector_min_conf", float(value))
        )

        assist_small_area = QDoubleSpinBox()
        assist_small_area.setRange(0.0, 0.2)
        assist_small_area.setSingleStep(0.005)
        assist_small_area.setDecimals(3)
        assist_small_area.setValue(self._state.detection_assist_small_face_area)
        assist_small_area.setToolTip(
            "If face bbox area is below this, keep assist active even when tracking."
        )
        assist_small_area.valueChanged.connect(
            lambda value: self._set_attr("detection_assist_small_face_area", float(value))
        )

        watchdog_enable = QCheckBox("Watchdog Restart")
        watchdog_enable.setChecked(self._state.detection_watchdog_enable)
        watchdog_enable.toggled.connect(lambda value: self._set_attr("detection_watchdog_enable", bool(value)))

        watchdog_ms = QSpinBox()
        watchdog_ms.setRange(1000, 20000)
        watchdog_ms.setSingleStep(500)
        watchdog_ms.setValue(self._state.detection_watchdog_restart_ms)
        watchdog_ms.valueChanged.connect(
            lambda value: self._set_attr("detection_watchdog_restart_ms", int(value))
        )

        min_detect = QDoubleSpinBox()
        min_detect.setRange(0.0, 1.0)
        min_detect.setSingleStep(0.05)
        min_detect.setDecimals(2)
        min_detect.setValue(self._state.detection_min_face_detection_confidence)
        min_detect.valueChanged.connect(
            lambda value: self._set_attr("detection_min_face_detection_confidence", float(value))
        )

        min_presence = QDoubleSpinBox()
        min_presence.setRange(0.0, 1.0)
        min_presence.setSingleStep(0.05)
        min_presence.setDecimals(2)
        min_presence.setValue(self._state.detection_min_face_presence_confidence)
        min_presence.valueChanged.connect(
            lambda value: self._set_attr("detection_min_face_presence_confidence", float(value))
        )

        min_tracking = QDoubleSpinBox()
        min_tracking.setRange(0.0, 1.0)
        min_tracking.setSingleStep(0.05)
        min_tracking.setDecimals(2)
        min_tracking.setValue(self._state.detection_min_tracking_confidence)
        min_tracking.valueChanged.connect(
            lambda value: self._set_attr("detection_min_tracking_confidence", float(value))
        )

        debug_console = QCheckBox("Console Debug")
        debug_console.setChecked(self._state.detection_debug_console)
        debug_console.toggled.connect(
            lambda value: self._set_attr("detection_debug_console", bool(value))
        )

        debug_to_file = QCheckBox("Debug to File")
        debug_to_file.setChecked(self._state.detection_debug_to_file)
        debug_to_file.toggled.connect(
            lambda value: self._set_attr("detection_debug_to_file", bool(value))
        )

        freeze = QCheckBox("Freeze Detection")
        freeze.setChecked(self._state.debug_freeze_detection)
        freeze.toggled.connect(lambda value: self._set_attr("debug_freeze_detection", bool(value)))

        restart_button = QPushButton("Restart Detection")
        restart_button.clicked.connect(self._handle_restart_detection)

        layout.addRow("", enable)
        layout.addRow("FPS", fps)
        layout.addRow("Downscale", downscale)
        layout.addRow("Max Faces", max_faces)
        layout.addRow("", search_enable)
        layout.addRow("Search After (ms)", search_after)
        layout.addRow("Search Downscale", search_downscale)
        layout.addRow("", assist_enable)
        layout.addRow("Assist ROI Pad", assist_pad)
        layout.addRow("Assist Min Conf", assist_min_conf)
        layout.addRow("Assist Small Face Area", assist_small_area)
        layout.addRow("", watchdog_enable)
        layout.addRow("Watchdog (ms)", watchdog_ms)
        layout.addRow("Min Detect", min_detect)
        layout.addRow("Min Presence", min_presence)
        layout.addRow("Min Track", min_tracking)
        layout.addRow("", debug_console)
        layout.addRow("", debug_to_file)
        layout.addRow("", freeze)
        layout.addRow("", restart_button)
        layout.addRow("Status", self._detection_status_label)

        return group

    def _build_tracking_group(self) -> QGroupBox:
        group = QGroupBox("Tracking")
        layout = QFormLayout(group)

        enable = QCheckBox("Enable")
        enable.setChecked(self._state.tracking_enable)
        enable.toggled.connect(lambda value: self._set_attr("tracking_enable", bool(value)))

        grace = QSpinBox()
        grace.setRange(0, 2000)
        grace.setValue(self._state.tracking_grace_ms)
        grace.valueChanged.connect(lambda value: self._set_attr("tracking_grace_ms", int(value)))

        max_age = QSpinBox()
        max_age.setRange(200, 5000)
        max_age.setSingleStep(100)
        max_age.setValue(self._state.tracking_max_detection_age_ms)
        max_age.valueChanged.connect(
            lambda value: self._set_attr("tracking_max_detection_age_ms", int(value))
        )

        reacquire = QSpinBox()
        reacquire.setRange(0, 10000)
        reacquire.setSingleStep(250)
        reacquire.setValue(self._state.tracking_reacquire_anchor_ms)
        reacquire.valueChanged.connect(
            lambda value: self._set_attr("tracking_reacquire_anchor_ms", int(value))
        )

        smooth_k = QDoubleSpinBox()
        smooth_k.setRange(1.0, 30.0)
        smooth_k.setSingleStep(0.5)
        smooth_k.setDecimals(1)
        smooth_k.setValue(self._state.tracking_smooth_k)
        smooth_k.valueChanged.connect(lambda value: self._set_attr("tracking_smooth_k", float(value)))

        max_speed = QDoubleSpinBox()
        max_speed.setRange(0.1, 5.0)
        max_speed.setSingleStep(0.1)
        max_speed.setDecimals(2)
        max_speed.setValue(self._state.tracking_max_speed)
        max_speed.valueChanged.connect(lambda value: self._set_attr("tracking_max_speed", float(value)))

        region_pad = QDoubleSpinBox()
        region_pad.setRange(0.0, 0.25)
        region_pad.setSingleStep(0.01)
        region_pad.setDecimals(2)
        region_pad.setValue(self._state.tracking_region_pad)
        region_pad.valueChanged.connect(lambda value: self._set_attr("tracking_region_pad", float(value)))

        deadzone = QDoubleSpinBox()
        deadzone.setRange(0.0, 0.25)
        deadzone.setSingleStep(0.005)
        deadzone.setDecimals(3)
        deadzone.setValue(self._state.tracking_deadzone)
        deadzone.valueChanged.connect(lambda value: self._set_attr("tracking_deadzone", float(value)))

        match_radius = QDoubleSpinBox()
        match_radius.setRange(0.05, 0.5)
        match_radius.setSingleStep(0.01)
        match_radius.setDecimals(2)
        match_radius.setValue(self._state.tracking_match_radius)
        match_radius.valueChanged.connect(
            lambda value: self._set_attr("tracking_match_radius", float(value))
        )

        switch_frames = QSpinBox()
        switch_frames.setRange(1, 12)
        switch_frames.setValue(self._state.tracking_switch_frames)
        switch_frames.valueChanged.connect(lambda value: self._set_attr("tracking_switch_frames", int(value)))

        switch_margin = QDoubleSpinBox()
        switch_margin.setRange(0.0, 0.5)
        switch_margin.setSingleStep(0.01)
        switch_margin.setDecimals(2)
        switch_margin.setValue(self._state.tracking_switch_margin)
        switch_margin.valueChanged.connect(
            lambda value: self._set_attr("tracking_switch_margin", float(value))
        )

        outlier_jump = QDoubleSpinBox()
        outlier_jump.setRange(0.0, 0.75)
        outlier_jump.setSingleStep(0.01)
        outlier_jump.setDecimals(2)
        outlier_jump.setValue(self._state.tracking_outlier_center_jump)
        outlier_jump.valueChanged.connect(
            lambda value: self._set_attr("tracking_outlier_center_jump", float(value))
        )

        outlier_area = QDoubleSpinBox()
        outlier_area.setRange(1.1, 10.0)
        outlier_area.setSingleStep(0.1)
        outlier_area.setDecimals(1)
        outlier_area.setValue(self._state.tracking_outlier_area_ratio)
        outlier_area.valueChanged.connect(
            lambda value: self._set_attr("tracking_outlier_area_ratio", float(value))
        )

        layout.addRow("", enable)
        layout.addRow("Grace (ms)", grace)
        layout.addRow("Max Detect Age", max_age)
        layout.addRow("Reacquire (ms)", reacquire)
        layout.addRow("Smooth k", smooth_k)
        layout.addRow("Max speed", max_speed)
        layout.addRow("Region pad", region_pad)
        layout.addRow("Deadzone", deadzone)
        layout.addRow("Match radius", match_radius)
        layout.addRow("Switch frames", switch_frames)
        layout.addRow("Switch margin", switch_margin)
        layout.addRow("Outlier jump", outlier_jump)
        layout.addRow("Outlier area", outlier_area)

        return group

    def _apply_resolution(self, label: str) -> None:
        if label not in self._resolution_presets:
            return
        width, height = self._resolution_presets[label]
        self._set_attr("input_width", width)
        self._set_attr("input_height", height)

    def _apply_downscale(self, label: str) -> None:
        if label not in self._downscale_presets:
            return
        self._set_attr("detection_downscale", float(self._downscale_presets[label]))

    def _apply_search_downscale(self, label: str) -> None:
        if label not in self._search_downscale_presets:
            return
        self._set_attr("detection_search_downscale", float(self._search_downscale_presets[label]))

    def _handle_start(self) -> None:
        if self._on_start_camera:
            self._on_start_camera(self.get_controls_snapshot())

    def _handle_stop(self) -> None:
        if self._on_stop_camera:
            self._on_stop_camera()

    def _handle_restart(self) -> None:
        if self._on_restart_camera:
            self._on_restart_camera(self.get_controls_snapshot())

    def _handle_detection_toggle(self, value: bool) -> None:
        self._set_attr("detection_enable", bool(value))
        if self._on_toggle_detection:
            self._on_toggle_detection(self.get_controls_snapshot())

    def _handle_restart_detection(self) -> None:
        if self._on_restart_detection:
            self._on_restart_detection(self.get_controls_snapshot())

    def _handle_toggle_output_window(self) -> None:
        if self._on_toggle_output_window:
            self._on_toggle_output_window()

    def _build_autoframe_group(self) -> QGroupBox:
        group = QGroupBox("Auto-frame")
        layout = QFormLayout(group)

        enable = QCheckBox("Enable")
        enable.setChecked(self._state.autoframe_enable)
        enable.toggled.connect(lambda value: self._set_attr("autoframe_enable", bool(value)))

        zoom = QDoubleSpinBox()
        zoom.setRange(1.0, 3.0)
        zoom.setSingleStep(0.05)
        zoom.setDecimals(2)
        zoom.setValue(self._state.autoframe_zoom)
        zoom.valueChanged.connect(lambda value: self._set_attr("autoframe_zoom", float(value)))

        smart_zoom = QCheckBox("Smart Zoom")
        smart_zoom.setChecked(self._state.autoframe_smart_zoom_enable)
        smart_zoom.setToolTip(
            "When enabled, Zoom sets desired face size; the crop zoom auto-adjusts with distance."
        )
        smart_zoom.toggled.connect(
            lambda value: self._set_attr("autoframe_smart_zoom_enable", bool(value))
        )

        follow_speed = QDoubleSpinBox()
        follow_speed.setRange(0.1, 1.0)
        follow_speed.setSingleStep(0.05)
        follow_speed.setDecimals(2)
        follow_speed.setValue(self._state.autoframe_follow_speed)
        follow_speed.setToolTip("0.1 = very slow drift, 1.0 = fast follow (minimal lag)")
        follow_speed.valueChanged.connect(lambda value: self._set_attr("autoframe_follow_speed", float(value)))

        zoom_speed = QDoubleSpinBox()
        zoom_speed.setRange(0.1, 1.0)
        zoom_speed.setSingleStep(0.05)
        zoom_speed.setDecimals(2)
        zoom_speed.setValue(self._state.autoframe_zoom_speed)
        zoom_speed.setToolTip("0.1 = very slow drift, 1.0 = fast follow (minimal lag)")
        zoom_speed.valueChanged.connect(lambda value: self._set_attr("autoframe_zoom_speed", float(value)))

        deadzone = QDoubleSpinBox()
        deadzone.setRange(0.0, 0.5)
        deadzone.setSingleStep(0.01)
        deadzone.setDecimals(2)
        deadzone.setValue(self._state.autoframe_deadzone)
        deadzone.valueChanged.connect(lambda value: self._set_attr("autoframe_deadzone", float(value)))

        offset_x = QDoubleSpinBox()
        offset_x.setRange(-0.5, 0.5)
        offset_x.setSingleStep(0.01)
        offset_x.setDecimals(2)
        offset_x.setValue(self._state.autoframe_offset_x)
        offset_x.valueChanged.connect(lambda value: self._set_attr("autoframe_offset_x", float(value)))

        offset_y = QDoubleSpinBox()
        offset_y.setRange(-0.5, 0.5)
        offset_y.setSingleStep(0.01)
        offset_y.setDecimals(2)
        offset_y.setValue(self._state.autoframe_offset_y)
        offset_y.valueChanged.connect(lambda value: self._set_attr("autoframe_offset_y", float(value)))

        target = QComboBox()
        target.addItems(["center", "nose"])
        target.setCurrentText(self._state.autoframe_target)
        target.currentTextChanged.connect(lambda value: self._set_attr("autoframe_target", str(value)))

        layout.addRow("", enable)
        layout.addRow("Zoom", zoom)
        layout.addRow("", smart_zoom)
        layout.addRow("Follow Speed", follow_speed)
        layout.addRow("Zoom Speed", zoom_speed)
        layout.addRow("Deadzone", deadzone)
        layout.addRow("Offset X", offset_x)
        layout.addRow("Offset Y", offset_y)
        layout.addRow("Target", target)

        return group

    def _build_censor_group(self) -> QGroupBox:
        group = QGroupBox("Censor")
        layout = QFormLayout(group)

        enable = QCheckBox("Enable")
        enable.setChecked(self._state.censor_enable)
        enable.toggled.connect(lambda value: self._set_attr("censor_enable", bool(value)))

        mode = QComboBox()
        mode.addItems(["face", "eyes", "mouth", "eyes_mouth"])
        mode.setCurrentText(self._state.censor_mode)
        mode.currentTextChanged.connect(lambda value: self._set_attr("censor_mode", str(value)))

        method = QComboBox()
        method.addItems(["blur", "pixelate", "solid"])
        if self._state.censor_method == "bar":
            self._set_attr("censor_method", "solid")
        method.setCurrentText(self._state.censor_method)
        method.currentTextChanged.connect(lambda value: self._set_attr("censor_method", str(value)))

        shape = QComboBox()
        shape.addItems(["rect", "oval"])
        shape.setCurrentText(self._state.censor_shape)
        shape.currentTextChanged.connect(lambda value: self._set_attr("censor_shape", str(value)))

        strength = QDoubleSpinBox()
        strength.setRange(1.0, 50.0)
        strength.setSingleStep(1.0)
        strength.setDecimals(1)
        strength.setValue(self._state.censor_strength)
        strength.valueChanged.connect(lambda value: self._set_attr("censor_strength", float(value)))

        padding = QDoubleSpinBox()
        padding.setRange(0.0, 0.5)
        padding.setSingleStep(0.01)
        padding.setDecimals(2)
        padding.setValue(self._state.censor_padding)
        padding.valueChanged.connect(lambda value: self._set_attr("censor_padding", float(value)))

        layout.addRow("", enable)
        layout.addRow("Mode", mode)
        layout.addRow("Method", method)
        layout.addRow("Shape", shape)
        layout.addRow("Strength", strength)
        layout.addRow("Padding", padding)

        return group

    def _build_debug_group(self) -> QGroupBox:
        group = QGroupBox("Debug")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        grid_container = QWidget(group)
        grid = QGridLayout(grid_container)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)

        columns = [
            ("Overlay", "Master overlay enable"),
            ("Text", "On-screen log text"),
            ("LM", "Landmarks"),
            ("BBox", "Face bounding boxes"),
            ("Trk", "Tracked face state"),
            ("Reg", "Eye/Mouth regions"),
            ("Crop", "Autoframe crop"),
            ("DZ", "Autoframe deadzone"),
            ("Tgt", "Autoframe target"),
            ("Censor", "Censor rectangles"),
        ]

        row_label_header = QLabel("")
        grid.addWidget(row_label_header, 0, 0)
        for col, (title, tip) in enumerate(columns, start=1):
            header = QLabel(title)
            header.setAlignment(Qt.AlignCenter)
            header.setToolTip(tip)
            grid.addWidget(header, 0, col)

        def make_toggle(attr: str, tip: str) -> QCheckBox:
            box = QCheckBox("")
            box.setChecked(bool(getattr(self._state, attr)))
            box.setToolTip(tip)
            box.toggled.connect(lambda value, name=attr: self._set_attr(name, bool(value)))
            return box

        preview_row = QLabel("Preview")
        grid.addWidget(preview_row, 1, 0)
        preview_attrs = [
            "debug_show_overlay",
            "debug_show_text",
            "debug_show_landmarks",
            "debug_show_bbox",
            "debug_show_tracked",
            "debug_show_regions",
            "debug_show_crop",
            "debug_show_deadzone",
            "debug_show_target",
            "debug_show_censor_rect",
        ]
        for col, attr in enumerate(preview_attrs, start=1):
            grid.addWidget(make_toggle(attr, f"Preview: {columns[col - 1][1]}"), 1, col)

        output_row = QLabel("Output")
        grid.addWidget(output_row, 2, 0)
        output_attrs = [
            "debug_output_show_overlay",
            "debug_output_show_text",
            "debug_output_show_landmarks",
            "debug_output_show_bbox",
            "debug_output_show_tracked",
            "debug_output_show_regions",
            "debug_output_show_crop",
            "debug_output_show_deadzone",
            "debug_output_show_target",
            "debug_output_show_censor_rect",
        ]
        for col, attr in enumerate(output_attrs, start=1):
            grid.addWidget(make_toggle(attr, f"Output: {columns[col - 1][1]}"), 2, col)

        output_button = QPushButton("Output Window")
        output_button.setToolTip("Show/Hide clean program output window for OBS capture")
        output_button.clicked.connect(self._handle_toggle_output_window)

        output_resizable = QCheckBox("Output Resizable")
        output_resizable.setChecked(self._state.output_window_resizable)
        output_resizable.setToolTip(
            "Allow the output window to be resized and scale content while keeping aspect ratio."
        )
        output_resizable.toggled.connect(
            lambda value: self._set_attr("output_window_resizable", bool(value))
        )

        output_scale_label = QLabel(f"Output Scale: {int(self._state.output_window_scale_percent)}%")
        output_scale = QSlider(Qt.Horizontal)
        output_scale.setRange(25, 200)
        output_scale.setSingleStep(5)
        output_scale.setPageStep(10)
        output_scale.setValue(int(self._state.output_window_scale_percent))
        output_scale.setToolTip("Scale the output window size relative to source frame dimensions.")

        def on_output_scale_changed(value: int) -> None:
            value_i = int(value)
            self._set_attr("output_window_scale_percent", value_i)
            output_scale_label.setText(f"Output Scale: {value_i}%")

        output_scale.valueChanged.connect(on_output_scale_changed)

        output_on_top = QCheckBox("Output Always On Top")
        output_on_top.setChecked(self._state.output_window_always_on_top)
        output_on_top.setToolTip("Keep the output window above other windows.")
        output_on_top.toggled.connect(
            lambda value: self._set_attr("output_window_always_on_top", bool(value))
        )

        output_click_through = QCheckBox("Output Click-Through")
        output_click_through.setChecked(self._state.output_window_click_through)
        output_click_through.setToolTip("Make the output window ignore mouse input.")
        output_click_through.toggled.connect(
            lambda value: self._set_attr("output_window_click_through", bool(value))
        )

        layout.addWidget(grid_container)
        layout.addWidget(output_resizable)
        layout.addWidget(output_scale_label)
        layout.addWidget(output_scale)
        layout.addWidget(output_on_top)
        layout.addWidget(output_click_through)
        layout.addWidget(output_button)
        layout.addWidget(self._ui_fps_label)

        return group
