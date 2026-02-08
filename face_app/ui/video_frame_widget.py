"""Reusable video frame widget that paints numpy-backed QImage directly."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPaintEvent, QPainter
from PySide6.QtWidgets import QWidget


class VideoFrameWidget(QWidget):
    """Render BGR numpy frames directly without per-frame pixmap copies."""

    def __init__(self, keep_aspect: bool = True, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._frame_ref: Optional[np.ndarray] = None
        self._image: Optional[QImage] = None
        self._keep_aspect = bool(keep_aspect)
        self._bg_color = Qt.black
        self._bgr_format = getattr(QImage, "Format_BGR888", None)

    def set_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        if frame_bgr is None:
            return

        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)

        self._frame_ref = frame_bgr
        height, width = frame_bgr.shape[:2]
        bytes_per_line = frame_bgr.strides[0]

        if self._bgr_format is not None:
            self._image = QImage(frame_bgr.data, width, height, bytes_per_line, self._bgr_format)
        else:
            rgb = frame_bgr[:, :, ::-1].copy()
            self._frame_ref = rgb
            self._image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)

        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._bg_color)

        if self._image is None:
            return

        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        target = QRectF(self.rect())
        if self._keep_aspect:
            src_w = float(self._image.width())
            src_h = float(self._image.height())
            dst_w = float(self.width())
            dst_h = float(self.height())
            if src_w > 0.0 and src_h > 0.0 and dst_w > 0.0 and dst_h > 0.0:
                scale = min(dst_w / src_w, dst_h / src_h)
                draw_w = src_w * scale
                draw_h = src_h * scale
                left = (dst_w - draw_w) * 0.5
                top = (dst_h - draw_h) * 0.5
                target = QRectF(left, top, draw_w, draw_h)

        painter.drawImage(target, self._image)
