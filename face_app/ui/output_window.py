"""Clean output window for OBS capture."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMainWindow, QWidget

from .video_frame_widget import VideoFrameWidget


class OutputWindow(QMainWindow):
    """Borderless output window showing the clean program feed."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Face App Output")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self._viewer = VideoFrameWidget(keep_aspect=False, parent=self)
        self._frame_size: Optional[tuple[int, int]] = None
        self.setCentralWidget(self._viewer)

    def set_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        if frame_bgr is None:
            return

        height, width = frame_bgr.shape[:2]

        if self._frame_size != (width, height):
            self._frame_size = (width, height)
            self._viewer.setFixedSize(width, height)
            self.setFixedSize(width, height)
            self._clamp_to_screen()

        self._viewer.set_frame(frame_bgr)

    def _clamp_to_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        bounds = screen.availableGeometry()
        geo = self.geometry()
        x = min(max(geo.x(), bounds.x()), bounds.x() + max(0, bounds.width() - geo.width()))
        y = min(max(geo.y(), bounds.y()), bounds.y() + max(0, bounds.height() - geo.height()))
        self.move(x, y)
