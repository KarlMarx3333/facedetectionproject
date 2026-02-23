"""UI widgets for Face App."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.frame_pipeline import ControlsState, clone_controls
from .presets import (
    DEFAULT_PRESET_NAME,
    build_effects_subset,
    load_presets,
    ordered_preset_names,
    save_presets,
)
from .video_frame_widget import VideoFrameWidget

DEFAULT_CONTROLS = ControlsState()

ALL_CONTROL_ATTRS = list(DEFAULT_CONTROLS.__dict__.keys())
AUTOFRAME_ATTRS = [name for name in ALL_CONTROL_ATTRS if name.startswith("autoframe_")]
CENSOR_ATTRS = [name for name in ALL_CONTROL_ATTRS if name.startswith("censor_")]
TRACKING_ATTRS = [name for name in ALL_CONTROL_ATTRS if name.startswith("tracking_")]

INPUT_ATTRS = [
    "input_device_index",
    "input_width",
    "input_height",
    "input_fps",
    "flip_horizontal",
]

DETECTION_ATTRS = [
    "detection_enable",
    "detection_fps",
    "detection_downscale",
    "detection_max_faces",
    "detection_search_enable",
    "detection_search_after_ms",
    "detection_search_downscale",
    "detection_watchdog_enable",
    "detection_watchdog_restart_ms",
    "detection_min_face_detection_confidence",
    "detection_min_face_presence_confidence",
    "detection_min_tracking_confidence",
    "detection_assist_enable",
    "detection_assist_face_detector_min_conf",
    "detection_assist_roi_pad",
    "detection_assist_small_face_area",
    "detection_debug_console",
    "detection_debug_to_file",
    "debug_freeze_detection",
]

DEBUG_ATTRS = [
    name
    for name in ALL_CONTROL_ATTRS
    if name.startswith("debug_show_") or name.startswith("debug_output_")
] + [
    "output_window_resizable",
    "output_window_scale_percent",
    "output_window_always_on_top",
    "output_window_click_through",
]

CATEGORY_ATTRS = {
    "input": INPUT_ATTRS,
    "detection": DETECTION_ATTRS,
    "tracking": TRACKING_ATTRS,
    "autoframe": AUTOFRAME_ATTRS,
    "censor": CENSOR_ATTRS,
    "debug": DEBUG_ATTRS,
}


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


class AdvancedSection(QWidget):
    """Collapsible Advanced section used inside each category group."""

    def __init__(self, title: str = "Advanced", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._toggle = QToolButton(self)
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(False)
        self._toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(Qt.RightArrow)
        self._toggle.toggled.connect(self._on_toggled)

        self._content = QWidget(self)
        self._content.setVisible(False)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(12, 0, 0, 0)
        self._content_layout.setSpacing(6)

        layout.addWidget(self._toggle)
        layout.addWidget(self._content)

    @property
    def body_layout(self) -> QVBoxLayout:
        return self._content_layout

    def _on_toggled(self, checked: bool) -> None:
        self._toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self._content.setVisible(checked)


class ControlsWidget(QWidget):
    """Control panel with camera inputs, effects, and debug settings."""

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
        if self._state.censor_method == "bar":
            self._state.censor_method = "solid"

        self._on_start_camera = on_start_camera
        self._on_stop_camera = on_stop_camera
        self._on_restart_camera = on_restart_camera
        self._on_toggle_detection = on_toggle_detection
        self._on_restart_detection = on_restart_detection
        self._on_toggle_output_window = on_toggle_output_window

        self._ui_widgets: dict[str, QWidget] = {}
        self._ui_setters: dict[str, Callable[[object], None]] = {}

        self._camera_running = False

        self._ui_fps_label = QLabel("UI FPS: --")
        self._camera_status_label = QLabel("Camera: idle")
        self._camera_status_label.setWordWrap(True)
        self._detection_status_label = QLabel("Detection: idle")
        self._detection_status_label.setWordWrap(True)

        self._resolution_presets: dict[str, tuple[int, int]] = {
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

        self._presets, preset_error = load_presets(DEFAULT_CONTROLS)
        self._preset_error = preset_error
        self._preset_combo: Optional[QComboBox] = None
        self._preset_status_label: Optional[QLabel] = None
        self._preset_apply_button: Optional[QPushButton] = None
        self._preset_save_button: Optional[QPushButton] = None
        self._preset_save_as_button: Optional[QPushButton] = None
        self._preset_delete_button: Optional[QPushButton] = None

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        root_layout.addWidget(scroll)

        content = QWidget(scroll)
        scroll.setWidget(content)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(self._build_global_actions_row())
        layout.addWidget(self._build_presets_group())
        layout.addWidget(self._build_input_group())
        layout.addWidget(self._build_detection_group())
        layout.addWidget(self._build_tracking_group())
        layout.addWidget(self._build_autoframe_group())
        layout.addWidget(self._build_censor_group())
        layout.addWidget(self._build_debug_group())
        layout.addStretch(1)

        self.setMinimumWidth(340)

    def get_controls_snapshot(self) -> ControlsState:
        return clone_controls(self._state)

    def set_ui_fps(self, fps: float) -> None:
        self._ui_fps_label.setText(f"UI FPS: {fps:0.1f}")

    def set_camera_status(self, text: str) -> None:
        self._camera_status_label.setText(text)
        self._camera_running = text.strip().lower().startswith("camera running")

    def set_detection_status(self, text: str) -> None:
        self._detection_status_label.setText(text)

    def _set_attr(self, name: str, value: object) -> None:
        setattr(self._state, name, value)

    def _register_binding(
        self,
        attr: str,
        widget: QWidget,
        setter: Callable[[object], None],
    ) -> None:
        self._ui_widgets[attr] = widget
        self._ui_setters[attr] = setter

    def _bind_checkbox(
        self,
        attr: str,
        checkbox: QCheckBox,
        on_change: Optional[Callable[[bool], None]] = None,
    ) -> None:
        checkbox.setChecked(bool(getattr(self._state, attr)))

        def handle(value: bool, name: str = attr) -> None:
            self._set_attr(name, bool(value))
            if on_change is not None:
                on_change(bool(value))

        checkbox.toggled.connect(handle)
        self._register_binding(attr, checkbox, lambda value, box=checkbox: box.setChecked(bool(value)))

    def _bind_spin_int(
        self,
        attr: str,
        spinbox: QSpinBox,
        on_change: Optional[Callable[[int], None]] = None,
    ) -> None:
        spinbox.setValue(int(getattr(self._state, attr)))

        def handle(value: int, name: str = attr) -> None:
            value_i = int(value)
            self._set_attr(name, value_i)
            if on_change is not None:
                on_change(value_i)

        spinbox.valueChanged.connect(handle)
        self._register_binding(attr, spinbox, lambda value, box=spinbox: box.setValue(int(value)))

    def _bind_spin_float(
        self,
        attr: str,
        spinbox: QDoubleSpinBox,
        on_change: Optional[Callable[[float], None]] = None,
    ) -> None:
        spinbox.setValue(float(getattr(self._state, attr)))

        def handle(value: float, name: str = attr) -> None:
            value_f = float(value)
            self._set_attr(name, value_f)
            if on_change is not None:
                on_change(value_f)

        spinbox.valueChanged.connect(handle)
        self._register_binding(attr, spinbox, lambda value, box=spinbox: box.setValue(float(value)))

    def _bind_combo_text(
        self,
        attr: str,
        combo: QComboBox,
        on_change: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._set_combo_text(combo, str(getattr(self._state, attr)))

        def handle(value: str, name: str = attr) -> None:
            value_s = str(value)
            self._set_attr(name, value_s)
            if on_change is not None:
                on_change(value_s)

        combo.currentTextChanged.connect(handle)
        self._register_binding(attr, combo, lambda value, box=combo: self._set_combo_text(box, str(value)))

    def _bind_combo_map(self, attr: str, combo: QComboBox, mapping: dict[str, object]) -> None:
        combo.clear()
        for label in mapping.keys():
            combo.addItem(label)

        def handle(label: str, name: str = attr) -> None:
            if label not in mapping:
                return
            self._set_attr(name, mapping[label])

        combo.currentTextChanged.connect(handle)

        def setter(value: object, box: QComboBox = combo) -> None:
            label = self._label_for_mapped_value(value, mapping)
            if label is None and mapping:
                label = next(iter(mapping.keys()))
            if label is not None:
                self._set_combo_text(box, label)

        self._register_binding(attr, combo, setter)
        setter(getattr(self._state, attr))

    def _bind_resolution_combo(self, combo: QComboBox) -> None:
        combo.clear()
        for label in self._resolution_presets.keys():
            combo.addItem(label)

        def on_resolution_changed(label: str) -> None:
            size = self._resolution_presets.get(label)
            if size is None:
                return
            self._set_attr("input_width", int(size[0]))
            self._set_attr("input_height", int(size[1]))

        combo.currentTextChanged.connect(on_resolution_changed)

        def sync_from_state(_: object) -> None:
            width = int(getattr(self._state, "input_width"))
            height = int(getattr(self._state, "input_height"))
            label = f"{width}x{height}"
            if label not in self._resolution_presets:
                self._resolution_presets[label] = (width, height)
                combo.addItem(label)
            self._set_combo_text(combo, label)

        self._register_binding("input_width", combo, sync_from_state)
        self._register_binding("input_height", combo, sync_from_state)
        sync_from_state(None)

    def _bind_output_scale(self, slider: QSlider, label: QLabel) -> None:
        attr = "output_window_scale_percent"

        def handle(value: int) -> None:
            value_i = int(value)
            self._set_attr(attr, value_i)
            label.setText(f"Output Scale: {value_i}%")

        slider.valueChanged.connect(handle)

        def setter(value: object) -> None:
            value_i = int(value)
            slider.setValue(value_i)
            label.setText(f"Output Scale: {value_i}%")

        self._register_binding(attr, slider, setter)
        setter(getattr(self._state, attr))

    def _apply_state_to_ui(self, state: ControlsState, attrs: Optional[list[str]] = None) -> None:
        if attrs is None:
            attrs_to_apply = list(self._ui_setters.keys())
        else:
            attrs_to_apply = [attr for attr in attrs if attr in self._ui_setters]

        if not attrs_to_apply:
            return

        blockers: list[QSignalBlocker] = []
        seen_widgets: set[int] = set()
        for attr in attrs_to_apply:
            widget = self._ui_widgets.get(attr)
            if widget is None:
                continue
            wid = id(widget)
            if wid in seen_widgets:
                continue
            seen_widgets.add(wid)
            blockers.append(QSignalBlocker(widget))

        for attr in attrs_to_apply:
            setter = self._ui_setters.get(attr)
            if setter is None:
                continue
            setter(getattr(state, attr))

    def _set_state_and_refresh(self, new_state: ControlsState) -> None:
        self._state = clone_controls(new_state)
        self._apply_state_to_ui(self._state)

    def _set_state_attrs(self, updates: dict[str, object]) -> list[str]:
        if not updates:
            return []

        new_state = clone_controls(self._state)
        changed: list[str] = []
        for attr, value in updates.items():
            if not hasattr(new_state, attr):
                continue
            if getattr(new_state, attr) != value:
                changed.append(attr)
            setattr(new_state, attr, value)

        self._state = new_state
        if changed:
            self._apply_state_to_ui(self._state, changed)
        return changed

    def _build_global_actions_row(self) -> QWidget:
        row_widget = QWidget(self)
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(2, 0, 2, 0)
        row.setSpacing(8)

        hint = QLabel("Quick Actions")
        hint.setStyleSheet("font-weight: 600;")

        restore_button = QPushButton("Restore Defaults")
        restore_button.setToolTip("Reset all controls to their default values.")
        restore_button.clicked.connect(self._handle_restore_all)

        row.addWidget(hint)
        row.addStretch(1)
        row.addWidget(restore_button)
        return row_widget

    def _handle_restore_all(self) -> None:
        reply = QMessageBox.question(
            self,
            "Restore Defaults",
            "Reset all controls to their default values?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self._set_state_and_refresh(clone_controls(DEFAULT_CONTROLS))
        snapshot = self.get_controls_snapshot()

        if self._camera_running and self._on_restart_camera:
            self._on_restart_camera(snapshot)
        elif snapshot.detection_enable and self._on_restart_detection:
            self._on_restart_detection(snapshot)

    def _handle_restore_category(self, category: str) -> None:
        attrs = CATEGORY_ATTRS.get(category, [])
        if not attrs:
            return

        defaults = {attr: getattr(DEFAULT_CONTROLS, attr) for attr in attrs}
        self._set_state_attrs(defaults)
        snapshot = self.get_controls_snapshot()

        if category == "input" and self._camera_running and self._on_restart_camera:
            self._on_restart_camera(snapshot)
        elif category == "detection" and snapshot.detection_enable and self._on_restart_detection:
            self._on_restart_detection(snapshot)

    def _build_presets_group(self) -> QGroupBox:
        group = QGroupBox("Presets")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        row = QWidget(group)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        self._preset_combo = QComboBox(row)

        self._preset_apply_button = QPushButton("Apply", row)
        self._preset_apply_button.clicked.connect(self._handle_apply_preset)

        self._preset_save_button = QPushButton("Save", row)
        self._preset_save_button.clicked.connect(self._handle_save_preset)

        self._preset_save_as_button = QPushButton("Save As...", row)
        self._preset_save_as_button.clicked.connect(self._handle_save_as_preset)

        self._preset_delete_button = QPushButton("Delete", row)
        self._preset_delete_button.clicked.connect(self._handle_delete_preset)

        row_layout.addWidget(self._preset_combo, 2)
        row_layout.addWidget(self._preset_apply_button)
        row_layout.addWidget(self._preset_save_button)
        row_layout.addWidget(self._preset_save_as_button)
        row_layout.addWidget(self._preset_delete_button)

        help_label = QLabel("Presets affect Auto-frame + Censor only.")
        help_label.setWordWrap(True)

        self._preset_status_label = QLabel("")
        self._preset_status_label.setWordWrap(True)

        layout.addWidget(row)
        layout.addWidget(help_label)
        layout.addWidget(self._preset_status_label)

        self._refresh_preset_combo(DEFAULT_PRESET_NAME)
        if self._preset_combo is not None:
            self._preset_combo.currentTextChanged.connect(self._on_preset_changed)

        if self._preset_error:
            self._set_preset_status(self._preset_error, error=True)

        return group

    def _on_preset_changed(self, _: str) -> None:
        self._update_preset_buttons()

    def _refresh_preset_combo(self, selected_name: Optional[str] = None) -> None:
        if self._preset_combo is None:
            return

        names = ordered_preset_names(self._presets)
        target = selected_name or self._preset_combo.currentText()
        with QSignalBlocker(self._preset_combo):
            self._preset_combo.clear()
            self._preset_combo.addItems(names)
            if target in names:
                self._preset_combo.setCurrentText(target)
            elif DEFAULT_PRESET_NAME in names:
                self._preset_combo.setCurrentText(DEFAULT_PRESET_NAME)
            elif names:
                self._preset_combo.setCurrentIndex(0)

        self._update_preset_buttons()

    def _selected_preset_name(self) -> Optional[str]:
        if self._preset_combo is None:
            return None
        name = self._preset_combo.currentText().strip()
        if not name:
            return None
        return name

    def _update_preset_buttons(self) -> None:
        name = self._selected_preset_name()
        exists = bool(name and name in self._presets)
        protected = name == DEFAULT_PRESET_NAME

        if self._preset_apply_button is not None:
            self._preset_apply_button.setEnabled(exists)
        if self._preset_save_button is not None:
            self._preset_save_button.setEnabled(exists and not protected)
            self._preset_save_button.setToolTip(
                "Overwrite the selected preset." if not protected else "Default preset is protected."
            )
        if self._preset_save_as_button is not None:
            self._preset_save_as_button.setEnabled(True)
        if self._preset_delete_button is not None:
            self._preset_delete_button.setEnabled(exists and not protected)
            self._preset_delete_button.setToolTip(
                "Delete selected preset." if not protected else "Default preset cannot be deleted."
            )

    def _set_preset_status(self, text: str, error: bool = False) -> None:
        if self._preset_status_label is None:
            return
        if error:
            self._preset_status_label.setStyleSheet("color: #b00020;")
        else:
            self._preset_status_label.setStyleSheet("")
        self._preset_status_label.setText(text)

    def _handle_apply_preset(self) -> None:
        name = self._selected_preset_name()
        if name is None:
            self._set_preset_status("Select a preset first.", error=True)
            return

        preset = self._presets.get(name)
        if preset is None:
            self._set_preset_status(f"Preset '{name}' was not found.", error=True)
            return

        changed = self._set_state_attrs(dict(preset))
        if changed:
            self._set_preset_status(f"Applied preset '{name}'.")
        else:
            self._set_preset_status(f"Preset '{name}' is already active.")

    def _handle_save_preset(self) -> None:
        name = self._selected_preset_name()
        if name is None:
            self._set_preset_status("Select a preset first.", error=True)
            return
        if name == DEFAULT_PRESET_NAME:
            self._set_preset_status("Default preset is protected. Use Save As...", error=True)
            return

        self._presets[name] = build_effects_subset(self._state)
        error = save_presets(self._presets, default_state=DEFAULT_CONTROLS)
        if error:
            self._set_preset_status(f"Could not save preset file: {error}", error=True)
            return

        self._set_preset_status(f"Saved preset '{name}'.")

    def _handle_save_as_preset(self) -> None:
        name, accepted = QInputDialog.getText(self, "Save Preset As", "Preset name:")
        if not accepted:
            return

        name = name.strip()
        if not name:
            self._set_preset_status("Preset name cannot be empty.", error=True)
            return
        if name in self._presets:
            self._set_preset_status(f"Preset '{name}' already exists.", error=True)
            return

        self._presets[name] = build_effects_subset(self._state)
        error = save_presets(self._presets, default_state=DEFAULT_CONTROLS)
        if error:
            self._set_preset_status(f"Could not save preset file: {error}", error=True)
            return

        self._refresh_preset_combo(name)
        self._set_preset_status(f"Saved preset '{name}'.")

    def _handle_delete_preset(self) -> None:
        name = self._selected_preset_name()
        if name is None:
            self._set_preset_status("Select a preset first.", error=True)
            return
        if name == DEFAULT_PRESET_NAME:
            self._set_preset_status("Default preset cannot be deleted.", error=True)
            return

        reply = QMessageBox.question(
            self,
            "Delete Preset",
            f"Delete preset '{name}'?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self._presets.pop(name, None)
        error = save_presets(self._presets, default_state=DEFAULT_CONTROLS)
        if error:
            self._set_preset_status(f"Could not save preset file: {error}", error=True)
            return

        self._refresh_preset_combo(DEFAULT_PRESET_NAME)
        self._set_preset_status(f"Deleted preset '{name}'.")

    def _create_category_group(self, title: str, category: str) -> tuple[QGroupBox, QVBoxLayout]:
        group = QGroupBox()
        outer = QVBoxLayout(group)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: 600;")

        restore_button = QPushButton("Restore")
        restore_button.setToolTip(f"Restore {title} settings to defaults.")
        restore_button.clicked.connect(lambda _=False, key=category: self._handle_restore_category(key))

        header.addWidget(title_label)
        header.addStretch(1)
        header.addWidget(restore_button)

        outer.addLayout(header)
        return group, outer

    def _new_form_layout(self, parent: QWidget) -> QFormLayout:
        form = QFormLayout(parent)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        return form

    def _build_input_group(self) -> QGroupBox:
        group, outer = self._create_category_group("Input", "input")

        basic_widget = QWidget(group)
        basic = self._new_form_layout(basic_widget)

        device_combo = QComboBox(basic_widget)
        device_options = {str(i): i for i in range(6)}
        self._bind_combo_map("input_device_index", device_combo, device_options)

        resolution_combo = QComboBox(basic_widget)
        self._bind_resolution_combo(resolution_combo)

        fps_combo = QComboBox(basic_widget)
        fps_options = {"30": 30, "60": 60}
        current_fps = int(getattr(self._state, "input_fps"))
        if str(current_fps) not in fps_options:
            fps_options[str(current_fps)] = current_fps
        self._bind_combo_map("input_fps", fps_combo, fps_options)

        flip = QCheckBox("Flip Horizontal", basic_widget)
        self._bind_checkbox("flip_horizontal", flip)

        button_row = QWidget(basic_widget)
        button_layout = QHBoxLayout(button_row)
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.setSpacing(6)

        start_button = QPushButton("Start", button_row)
        start_button.clicked.connect(self._handle_start)
        stop_button = QPushButton("Stop", button_row)
        stop_button.clicked.connect(self._handle_stop)
        restart_button = QPushButton("Restart", button_row)
        restart_button.clicked.connect(self._handle_restart)

        button_layout.addWidget(start_button)
        button_layout.addWidget(stop_button)
        button_layout.addWidget(restart_button)

        basic.addRow("Device", device_combo)
        basic.addRow("Resolution", resolution_combo)
        basic.addRow("FPS", fps_combo)
        basic.addRow("", flip)
        basic.addRow("", button_row)
        basic.addRow("Status", self._camera_status_label)

        outer.addWidget(basic_widget)

        advanced = AdvancedSection(parent=group)
        placeholder = QLabel("No advanced input options yet.", advanced)
        placeholder.setStyleSheet("color: #666;")
        advanced.body_layout.addWidget(placeholder)
        outer.addWidget(advanced)

        return group

    def _build_detection_group(self) -> QGroupBox:
        group, outer = self._create_category_group("Detection", "detection")

        basic_widget = QWidget(group)
        basic = self._new_form_layout(basic_widget)

        enable = QCheckBox("Enable", basic_widget)
        self._bind_checkbox("detection_enable", enable, on_change=self._handle_detection_toggle)

        fps = QSpinBox(basic_widget)
        fps.setRange(5, 60)
        self._bind_spin_int("detection_fps", fps)

        downscale = QComboBox(basic_widget)
        self._bind_combo_map("detection_downscale", downscale, self._downscale_presets)

        max_faces = QSpinBox(basic_widget)
        max_faces.setRange(1, 4)
        self._bind_spin_int("detection_max_faces", max_faces)

        restart_button = QPushButton("Restart Detection", basic_widget)
        restart_button.clicked.connect(self._handle_restart_detection)

        basic.addRow("", enable)
        basic.addRow("FPS", fps)
        basic.addRow("Downscale", downscale)
        basic.addRow("Max Faces", max_faces)
        basic.addRow("", restart_button)
        basic.addRow("Status", self._detection_status_label)

        outer.addWidget(basic_widget)

        advanced = AdvancedSection(parent=group)
        adv_widget = QWidget(advanced)
        adv = self._new_form_layout(adv_widget)

        search_enable = QCheckBox("Search Mode", adv_widget)
        self._bind_checkbox("detection_search_enable", search_enable)

        search_after = QSpinBox(adv_widget)
        search_after.setRange(100, 5000)
        search_after.setSingleStep(100)
        self._bind_spin_int("detection_search_after_ms", search_after)

        search_downscale = QComboBox(adv_widget)
        self._bind_combo_map(
            "detection_search_downscale",
            search_downscale,
            self._search_downscale_presets,
        )

        assist_enable = QCheckBox("Reacquire Assist", adv_widget)
        self._bind_checkbox("detection_assist_enable", assist_enable)

        assist_pad = QDoubleSpinBox(adv_widget)
        assist_pad.setRange(0.0, 1.0)
        assist_pad.setSingleStep(0.05)
        assist_pad.setDecimals(2)
        self._bind_spin_float("detection_assist_roi_pad", assist_pad)

        assist_min_conf = QDoubleSpinBox(adv_widget)
        assist_min_conf.setRange(0.0, 1.0)
        assist_min_conf.setSingleStep(0.05)
        assist_min_conf.setDecimals(2)
        self._bind_spin_float("detection_assist_face_detector_min_conf", assist_min_conf)

        assist_small_area = QDoubleSpinBox(adv_widget)
        assist_small_area.setRange(0.0, 0.2)
        assist_small_area.setSingleStep(0.005)
        assist_small_area.setDecimals(3)
        assist_small_area.setToolTip(
            "If face bbox area is below this, keep assist active even when tracking."
        )
        self._bind_spin_float("detection_assist_small_face_area", assist_small_area)

        watchdog_enable = QCheckBox("Watchdog Restart", adv_widget)
        self._bind_checkbox("detection_watchdog_enable", watchdog_enable)

        watchdog_ms = QSpinBox(adv_widget)
        watchdog_ms.setRange(1000, 20000)
        watchdog_ms.setSingleStep(500)
        self._bind_spin_int("detection_watchdog_restart_ms", watchdog_ms)

        min_detect = QDoubleSpinBox(adv_widget)
        min_detect.setRange(0.0, 1.0)
        min_detect.setSingleStep(0.05)
        min_detect.setDecimals(2)
        self._bind_spin_float("detection_min_face_detection_confidence", min_detect)

        min_presence = QDoubleSpinBox(adv_widget)
        min_presence.setRange(0.0, 1.0)
        min_presence.setSingleStep(0.05)
        min_presence.setDecimals(2)
        self._bind_spin_float("detection_min_face_presence_confidence", min_presence)

        min_tracking = QDoubleSpinBox(adv_widget)
        min_tracking.setRange(0.0, 1.0)
        min_tracking.setSingleStep(0.05)
        min_tracking.setDecimals(2)
        self._bind_spin_float("detection_min_tracking_confidence", min_tracking)

        debug_console = QCheckBox("Console Debug", adv_widget)
        self._bind_checkbox("detection_debug_console", debug_console)

        debug_to_file = QCheckBox("Debug to File", adv_widget)
        self._bind_checkbox("detection_debug_to_file", debug_to_file)

        freeze = QCheckBox("Freeze Detection", adv_widget)
        self._bind_checkbox("debug_freeze_detection", freeze)

        adv.addRow("", search_enable)
        adv.addRow("Search After (ms)", search_after)
        adv.addRow("Search Downscale", search_downscale)
        adv.addRow("", assist_enable)
        adv.addRow("Assist ROI Pad", assist_pad)
        adv.addRow("Assist Min Conf", assist_min_conf)
        adv.addRow("Assist Small Face Area", assist_small_area)
        adv.addRow("", watchdog_enable)
        adv.addRow("Watchdog (ms)", watchdog_ms)
        adv.addRow("Min Detect", min_detect)
        adv.addRow("Min Presence", min_presence)
        adv.addRow("Min Track", min_tracking)
        adv.addRow("", debug_console)
        adv.addRow("", debug_to_file)
        adv.addRow("", freeze)

        advanced.body_layout.addWidget(adv_widget)
        outer.addWidget(advanced)

        return group

    def _build_tracking_group(self) -> QGroupBox:
        group, outer = self._create_category_group("Tracking", "tracking")

        basic_widget = QWidget(group)
        basic = self._new_form_layout(basic_widget)

        enable = QCheckBox("Enable", basic_widget)
        self._bind_checkbox("tracking_enable", enable)

        smooth_k = QDoubleSpinBox(basic_widget)
        smooth_k.setRange(1.0, 30.0)
        smooth_k.setSingleStep(0.5)
        smooth_k.setDecimals(1)
        self._bind_spin_float("tracking_smooth_k", smooth_k)

        max_speed = QDoubleSpinBox(basic_widget)
        max_speed.setRange(0.1, 5.0)
        max_speed.setSingleStep(0.1)
        max_speed.setDecimals(2)
        self._bind_spin_float("tracking_max_speed", max_speed)

        region_pad = QDoubleSpinBox(basic_widget)
        region_pad.setRange(0.0, 0.25)
        region_pad.setSingleStep(0.01)
        region_pad.setDecimals(2)
        self._bind_spin_float("tracking_region_pad", region_pad)

        deadzone = QDoubleSpinBox(basic_widget)
        deadzone.setRange(0.0, 0.25)
        deadzone.setSingleStep(0.005)
        deadzone.setDecimals(3)
        self._bind_spin_float("tracking_deadzone", deadzone)

        basic.addRow("", enable)
        basic.addRow("Smooth k", smooth_k)
        basic.addRow("Max speed", max_speed)
        basic.addRow("Region pad", region_pad)
        basic.addRow("Deadzone", deadzone)

        outer.addWidget(basic_widget)

        advanced = AdvancedSection(parent=group)
        adv_widget = QWidget(advanced)
        adv = self._new_form_layout(adv_widget)

        grace = QSpinBox(adv_widget)
        grace.setRange(0, 2000)
        self._bind_spin_int("tracking_grace_ms", grace)

        max_age = QSpinBox(adv_widget)
        max_age.setRange(200, 5000)
        max_age.setSingleStep(100)
        self._bind_spin_int("tracking_max_detection_age_ms", max_age)

        reacquire = QSpinBox(adv_widget)
        reacquire.setRange(0, 10000)
        reacquire.setSingleStep(250)
        self._bind_spin_int("tracking_reacquire_anchor_ms", reacquire)

        match_radius = QDoubleSpinBox(adv_widget)
        match_radius.setRange(0.05, 0.5)
        match_radius.setSingleStep(0.01)
        match_radius.setDecimals(2)
        self._bind_spin_float("tracking_match_radius", match_radius)

        switch_frames = QSpinBox(adv_widget)
        switch_frames.setRange(1, 12)
        self._bind_spin_int("tracking_switch_frames", switch_frames)

        switch_margin = QDoubleSpinBox(adv_widget)
        switch_margin.setRange(0.0, 0.5)
        switch_margin.setSingleStep(0.01)
        switch_margin.setDecimals(2)
        self._bind_spin_float("tracking_switch_margin", switch_margin)

        outlier_jump = QDoubleSpinBox(adv_widget)
        outlier_jump.setRange(0.0, 0.75)
        outlier_jump.setSingleStep(0.01)
        outlier_jump.setDecimals(2)
        self._bind_spin_float("tracking_outlier_center_jump", outlier_jump)

        outlier_area = QDoubleSpinBox(adv_widget)
        outlier_area.setRange(1.1, 10.0)
        outlier_area.setSingleStep(0.1)
        outlier_area.setDecimals(1)
        self._bind_spin_float("tracking_outlier_area_ratio", outlier_area)

        adv.addRow("Grace (ms)", grace)
        adv.addRow("Max Detect Age", max_age)
        adv.addRow("Reacquire (ms)", reacquire)
        adv.addRow("Match radius", match_radius)
        adv.addRow("Switch frames", switch_frames)
        adv.addRow("Switch margin", switch_margin)
        adv.addRow("Outlier jump", outlier_jump)
        adv.addRow("Outlier area", outlier_area)

        advanced.body_layout.addWidget(adv_widget)
        outer.addWidget(advanced)

        return group

    def _build_autoframe_group(self) -> QGroupBox:
        group, outer = self._create_category_group("Auto-frame", "autoframe")

        basic_widget = QWidget(group)
        basic = self._new_form_layout(basic_widget)

        enable = QCheckBox("Enable", basic_widget)
        self._bind_checkbox("autoframe_enable", enable)

        zoom = QDoubleSpinBox(basic_widget)
        zoom.setRange(1.0, 3.0)
        zoom.setSingleStep(0.05)
        zoom.setDecimals(2)
        self._bind_spin_float("autoframe_zoom", zoom)

        smart_zoom = QCheckBox("Smart Zoom", basic_widget)
        smart_zoom.setToolTip(
            "When enabled, Zoom sets desired face size; crop zoom auto-adjusts with distance."
        )
        self._bind_checkbox("autoframe_smart_zoom_enable", smart_zoom)

        follow_speed = QDoubleSpinBox(basic_widget)
        follow_speed.setRange(0.1, 1.0)
        follow_speed.setSingleStep(0.05)
        follow_speed.setDecimals(2)
        follow_speed.setToolTip("0.1 = slow drift, 1.0 = fast follow")
        self._bind_spin_float("autoframe_follow_speed", follow_speed)

        deadzone = QDoubleSpinBox(basic_widget)
        deadzone.setRange(0.0, 0.5)
        deadzone.setSingleStep(0.01)
        deadzone.setDecimals(2)
        self._bind_spin_float("autoframe_deadzone", deadzone)

        offset_y = QDoubleSpinBox(basic_widget)
        offset_y.setRange(-0.5, 0.5)
        offset_y.setSingleStep(0.01)
        offset_y.setDecimals(2)
        self._bind_spin_float("autoframe_offset_y", offset_y)

        target = QComboBox(basic_widget)
        target.addItems(["center", "nose"])
        self._bind_combo_text("autoframe_target", target)

        basic.addRow("", enable)
        basic.addRow("Zoom", zoom)
        basic.addRow("", smart_zoom)
        basic.addRow("Follow Speed", follow_speed)
        basic.addRow("Deadzone", deadzone)
        basic.addRow("Offset Y", offset_y)
        basic.addRow("Target", target)

        outer.addWidget(basic_widget)

        advanced = AdvancedSection(parent=group)
        adv_widget = QWidget(advanced)
        adv = self._new_form_layout(adv_widget)

        zoom_speed = QDoubleSpinBox(adv_widget)
        zoom_speed.setRange(0.1, 1.0)
        zoom_speed.setSingleStep(0.05)
        zoom_speed.setDecimals(2)
        zoom_speed.setToolTip("0.1 = slow drift, 1.0 = fast follow")
        self._bind_spin_float("autoframe_zoom_speed", zoom_speed)

        offset_x = QDoubleSpinBox(adv_widget)
        offset_x.setRange(-0.5, 0.5)
        offset_x.setSingleStep(0.01)
        offset_x.setDecimals(2)
        self._bind_spin_float("autoframe_offset_x", offset_x)

        adv.addRow("Zoom Speed", zoom_speed)
        adv.addRow("Offset X", offset_x)

        advanced.body_layout.addWidget(adv_widget)
        outer.addWidget(advanced)

        return group

    def _build_censor_group(self) -> QGroupBox:
        group, outer = self._create_category_group("Censor", "censor")

        basic_widget = QWidget(group)
        basic = self._new_form_layout(basic_widget)

        enable = QCheckBox("Enable", basic_widget)
        self._bind_checkbox("censor_enable", enable)

        mode = QComboBox(basic_widget)
        mode.addItems(["face", "eyes", "mouth", "eyes_mouth"])
        self._bind_combo_text("censor_mode", mode)

        method = QComboBox(basic_widget)
        method.addItems(["blur", "pixelate", "solid"])
        self._bind_combo_text("censor_method", method)

        strength = QDoubleSpinBox(basic_widget)
        strength.setRange(1.0, 50.0)
        strength.setSingleStep(1.0)
        strength.setDecimals(1)
        self._bind_spin_float("censor_strength", strength)

        padding = QDoubleSpinBox(basic_widget)
        padding.setRange(0.0, 0.5)
        padding.setSingleStep(0.01)
        padding.setDecimals(2)
        self._bind_spin_float("censor_padding", padding)

        basic.addRow("", enable)
        basic.addRow("Mode", mode)
        basic.addRow("Method", method)
        basic.addRow("Strength", strength)
        basic.addRow("Padding", padding)

        outer.addWidget(basic_widget)

        advanced = AdvancedSection(parent=group)
        adv_widget = QWidget(advanced)
        adv = self._new_form_layout(adv_widget)

        shape = QComboBox(adv_widget)
        shape.addItems(["rect", "oval"])
        self._bind_combo_text("censor_shape", shape)

        adv.addRow("Shape", shape)

        advanced.body_layout.addWidget(adv_widget)
        outer.addWidget(advanced)

        return group

    def _build_debug_group(self) -> QGroupBox:
        group, outer = self._create_category_group("Debug", "debug")

        basic_widget = QWidget(group)
        basic_layout = QVBoxLayout(basic_widget)
        basic_layout.setContentsMargins(0, 0, 0, 0)
        basic_layout.setSpacing(6)

        grid_container = QWidget(basic_widget)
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
            box.setToolTip(tip)
            self._bind_checkbox(attr, box)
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

        output_button = QPushButton("Output Window", basic_widget)
        output_button.setToolTip("Show/Hide clean program output window for OBS capture")
        output_button.clicked.connect(self._handle_toggle_output_window)

        basic_layout.addWidget(grid_container)
        basic_layout.addWidget(output_button)
        basic_layout.addWidget(self._ui_fps_label)

        outer.addWidget(basic_widget)

        advanced = AdvancedSection(parent=group)
        adv_widget = QWidget(advanced)
        adv_layout = QVBoxLayout(adv_widget)
        adv_layout.setContentsMargins(0, 0, 0, 0)
        adv_layout.setSpacing(6)

        output_resizable = QCheckBox("Output Resizable", adv_widget)
        output_resizable.setToolTip(
            "Allow the output window to be resized and scale content while keeping aspect ratio."
        )
        self._bind_checkbox("output_window_resizable", output_resizable)

        output_scale_label = QLabel("Output Scale: --", adv_widget)
        output_scale = QSlider(Qt.Horizontal, adv_widget)
        output_scale.setRange(25, 200)
        output_scale.setSingleStep(5)
        output_scale.setPageStep(10)
        output_scale.setToolTip("Scale output window size relative to source frame dimensions.")
        self._bind_output_scale(output_scale, output_scale_label)

        output_on_top = QCheckBox("Output Always On Top", adv_widget)
        output_on_top.setToolTip("Keep the output window above other windows.")
        self._bind_checkbox("output_window_always_on_top", output_on_top)

        output_click_through = QCheckBox("Output Click-Through", adv_widget)
        output_click_through.setToolTip("Make the output window ignore mouse input.")
        self._bind_checkbox("output_window_click_through", output_click_through)

        adv_layout.addWidget(output_resizable)
        adv_layout.addWidget(output_scale_label)
        adv_layout.addWidget(output_scale)
        adv_layout.addWidget(output_on_top)
        adv_layout.addWidget(output_click_through)

        advanced.body_layout.addWidget(adv_widget)
        outer.addWidget(advanced)

        return group

    def _set_combo_text(self, combo: QComboBox, text: str) -> None:
        idx = combo.findText(text)
        if idx < 0:
            combo.addItem(text)
            idx = combo.findText(text)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _label_for_mapped_value(self, value: object, mapping: dict[str, object]) -> Optional[str]:
        for label, mapped in mapping.items():
            if mapped == value:
                return label
            if isinstance(mapped, float):
                try:
                    if abs(float(mapped) - float(value)) <= 1e-6:
                        return label
                except Exception:
                    continue
        return None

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
