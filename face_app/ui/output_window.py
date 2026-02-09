"""Clean output window for OBS capture."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMainWindow, QSizePolicy, QWidget

from .video_frame_widget import VideoFrameWidget


class OutputWindow(QMainWindow):
    """Borderless output window showing the clean program feed."""

    _MAX_WIDGET_SIZE = 16777215

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Face App Output")
        self._viewer = VideoFrameWidget(keep_aspect=True, parent=self)
        self._viewer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._viewer.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._frame_size: Optional[tuple[int, int]] = None
        self._resizable = True
        self._scale_percent = 100
        self._always_on_top = False
        self._click_through = False
        self._drag_active = False
        self._drag_offset = QPoint(0, 0)
        self.setCentralWidget(self._viewer)
        self._apply_window_flags()
        self._apply_sizing_mode()

    def apply_options(
        self,
        *,
        resizable: bool,
        scale_percent: int,
        always_on_top: bool,
        click_through: bool,
    ) -> None:
        clamped_scale = max(25, min(200, int(scale_percent)))
        flags_changed = (
            self._always_on_top != bool(always_on_top)
            or self._click_through != bool(click_through)
        )
        size_mode_changed = (
            self._resizable != bool(resizable)
            or self._scale_percent != clamped_scale
        )

        self._resizable = bool(resizable)
        self._scale_percent = clamped_scale
        self._always_on_top = bool(always_on_top)
        self._click_through = bool(click_through)

        if flags_changed:
            self._apply_window_flags()
        if size_mode_changed:
            self._apply_sizing_mode()

    def set_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        if frame_bgr is None:
            return

        height, width = frame_bgr.shape[:2]

        if self._frame_size != (width, height):
            self._frame_size = (width, height)
            if not self._resizable:
                self._apply_sizing_mode()

        self._viewer.set_frame(frame_bgr)

    def _scaled_frame_size(self) -> Optional[tuple[int, int]]:
        if self._frame_size is None:
            return None
        src_w, src_h = self._frame_size
        scaled_w = max(1, int(round(src_w * (self._scale_percent / 100.0))))
        scaled_h = max(1, int(round(src_h * (self._scale_percent / 100.0))))
        return (scaled_w, scaled_h)

    def _apply_sizing_mode(self) -> None:
        if self._resizable:
            self._viewer.setMinimumSize(0, 0)
            self._viewer.setMaximumSize(self._MAX_WIDGET_SIZE, self._MAX_WIDGET_SIZE)
            self.setMinimumSize(0, 0)
            self.setMaximumSize(self._MAX_WIDGET_SIZE, self._MAX_WIDGET_SIZE)
            scaled_size = self._scaled_frame_size()
            if scaled_size is not None:
                self.resize(*scaled_size)
                self._clamp_to_screen()
            return

        scaled_size = self._scaled_frame_size()
        if scaled_size is None:
            return

        width, height = scaled_size
        self._viewer.setFixedSize(width, height)
        self.setFixedSize(width, height)
        self._clamp_to_screen()

    def _apply_window_flags(self) -> None:
        was_visible = self.isVisible()
        geo = self.geometry()

        flags = Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
        if self._always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        transparent_flag = getattr(Qt.WindowType, "WindowTransparentForInput", None)
        if self._click_through and transparent_flag is not None:
            flags |= transparent_flag
        self.setWindowFlags(flags)
        if transparent_flag is None:
            self.setAttribute(Qt.WA_TransparentForMouseEvents, self._click_through)
        else:
            self.setAttribute(Qt.WA_TransparentForMouseEvents, False)

        if was_visible:
            self.show()
            self.setGeometry(geo)
            self.raise_()
            self._clamp_to_screen()

    def _clamp_to_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        bounds = screen.availableGeometry()
        geo = self.geometry()
        x = min(max(geo.x(), bounds.x()), bounds.x() + max(0, bounds.width() - geo.width()))
        y = min(max(geo.y(), bounds.y()), bounds.y() + max(0, bounds.height() - geo.height()))
        self.move(x, y)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if (not self._click_through) and event.button() == Qt.LeftButton:
            self._drag_active = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_active and (event.buttons() & Qt.LeftButton):
            target = event.globalPosition().toPoint() - self._drag_offset
            self.move(target)
            self._clamp_to_screen()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._drag_active = False
        super().mouseReleaseEvent(event)
