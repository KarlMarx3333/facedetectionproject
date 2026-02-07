"""Clean output window for OBS capture."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import QMainWindow, QSizePolicy, QLabel, QWidget, QVBoxLayout


class OutputWindow(QMainWindow):
    """Borderless output window showing the clean program feed."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Face App Output")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self._label = QLabel("", self)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setStyleSheet("background-color: black;")
        self._label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._frame_size: Optional[tuple[int, int]] = None
        self._frame_ref: Optional[np.ndarray] = None

        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)
        self.setCentralWidget(container)

    def set_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        if frame_bgr is None:
            return

        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)
        height, width = frame_bgr.shape[:2]
        bytes_per_line = frame_bgr.strides[0]

        if self._frame_size != (width, height):
            self._frame_size = (width, height)
            self._label.setFixedSize(width, height)
            self.setFixedSize(width, height)
            self._clamp_to_screen()

        fmt_bgr = getattr(QImage, "Format_BGR888", None)
        if fmt_bgr is not None:
            self._frame_ref = frame_bgr
            image = QImage(self._frame_ref.data, width, height, bytes_per_line, fmt_bgr)
        else:
            rgb = frame_bgr[:, :, ::-1]
            if not rgb.flags["C_CONTIGUOUS"]:
                rgb = np.ascontiguousarray(rgb)
            self._frame_ref = rgb
            image = QImage(self._frame_ref.data, width, height, self._frame_ref.strides[0], QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image)
        self._label.setPixmap(pixmap)

    def _clamp_to_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        bounds = screen.availableGeometry()
        geo = self.geometry()
        x = min(max(geo.x(), bounds.x()), bounds.x() + max(0, bounds.width() - geo.width()))
        y = min(max(geo.y(), bounds.y()), bounds.y() + max(0, bounds.height() - geo.height()))
        self.move(x, y)
