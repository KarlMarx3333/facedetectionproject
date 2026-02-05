"""Effect utility helpers for censoring."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def clamp_rect(
    x: int,
    y: int,
    w: int,
    h: int,
    width: int,
    height: int,
) -> Optional[Tuple[int, int, int, int]]:
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(width, x + w)
    y1 = min(height, y + h)

    if x1 <= x0 or y1 <= y0:
        return None

    return (x0, y0, x1 - x0, y1 - y0)


def pixelate_region(frame_bgr: np.ndarray, rect: Tuple[int, int, int, int], block_size: int) -> None:
    if cv2 is None:
        return
    x, y, w, h = rect
    if w <= 1 or h <= 1:
        return

    block = max(2, int(block_size))
    roi = frame_bgr[y : y + h, x : x + w]
    small_w = max(1, w // block)
    small_h = max(1, h // block)

    temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    pix = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
    roi[:] = pix


def blur_region(frame_bgr: np.ndarray, rect: Tuple[int, int, int, int], sigma: float) -> None:
    if cv2 is None:
        return
    if sigma <= 0:
        return
    x, y, w, h = rect
    if w <= 1 or h <= 1:
        return
    roi = frame_bgr[y : y + h, x : x + w]
    roi[:] = gaussian_blur_fast(roi, sigma)


def solid_region(frame_bgr: np.ndarray, rect: Tuple[int, int, int, int], color_bgr: Tuple[int, int, int]) -> None:
    x, y, w, h = rect
    if w <= 1 or h <= 1:
        return
    frame_bgr[y : y + h, x : x + w] = color_bgr


def bar_region(frame_bgr: np.ndarray, rect: Tuple[int, int, int, int], color_bgr: Tuple[int, int, int]) -> None:
    solid_region(frame_bgr, rect, color_bgr)


def create_oval_mask(width: int, height: int, feather_px: int = 0) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if cv2 is None:
        return mask

    center = (width // 2, height // 2)
    axes = (max(1, width // 2), max(1, height // 2))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

    if feather_px > 0:
        k = feather_px * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask


def apply_masked_effect(roi: np.ndarray, effected: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    if mask_u8.ndim == 2:
        alpha = (mask_u8.astype(np.float32) / 255.0)[:, :, None]
    else:
        alpha = mask_u8.astype(np.float32) / 255.0
    return (roi * (1.0 - alpha) + effected * alpha).astype(np.uint8)


def apply_effect_in_poly(
    frame_bgr: np.ndarray,
    poly_pts_xy_int: np.ndarray,
    method: str,
    strength: float,
    solid_color_bgr: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    if cv2 is None or poly_pts_xy_int.size == 0:
        return

    x, y, w, h = cv2.boundingRect(poly_pts_xy_int)
    rect = clamp_rect(x, y, w, h, frame_bgr.shape[1], frame_bgr.shape[0])
    if rect is None:
        return
    x, y, w, h = rect
    if w <= 1 or h <= 1:
        return

    roi = frame_bgr[y : y + h, x : x + w]
    if roi.size == 0:
        return

    pts = poly_pts_xy_int.copy()
    pts[:, 0] -= x
    pts[:, 1] -= y

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, pts, 255)

    method = method if method != "bar" else "solid"
    if method == "pixelate":
        block = int(max(4, min(80, strength)))
        effected = roi.copy()
        pixelate_region(effected, (0, 0, w, h), block)
    elif method == "solid":
        effected = np.zeros_like(roi)
        effected[:] = solid_color_bgr
    else:
        sigma = max(0.0, min(40.0, strength))
        effected = gaussian_blur_fast(roi, sigma)

    if mask.dtype == np.uint8:
        cv2.copyTo(effected, mask, roi)
    else:
        roi[:] = apply_masked_effect(roi, effected, mask)


def gaussian_blur_fast(img: np.ndarray, sigma: float) -> np.ndarray:
    if cv2 is None or sigma <= 0:
        return img

    sigma = min(float(sigma), 60.0)
    h, w = img.shape[:2]

    ds = 1
    if sigma > 40:
        ds = 8
    elif sigma > 20:
        ds = 4
    elif sigma > 10:
        ds = 2

    min_dim = min(h, w)
    max_ds_by_size = max(1, min_dim // 24)
    ds = min(ds, max_ds_by_size)

    if ds <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    small_w = max(1, w // ds)
    small_h = max(1, h // ds)
    small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
    small_blur = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma / ds, sigmaY=sigma / ds)
    return cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)


def rect_norm_to_px(
    rect_norm: Tuple[float, float, float, float],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    x, y, w, h = rect_norm
    x_px = int(x * width)
    y_px = int(y * height)
    w_px = int(w * width)
    h_px = int(h * height)
    return (x_px, y_px, w_px, h_px)


def rect_from_landmarks_norm(
    landmarks_norm: list[Tuple[float, float]],
    indices: list[int],
    pad_scale: float,
) -> Optional[Tuple[float, float, float, float]]:
    points = []
    for idx in indices:
        if 0 <= idx < len(landmarks_norm):
            points.append(landmarks_norm[idx])

    if not points:
        return None

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)

    w = max(0.0, max_x - min_x)
    h = max(0.0, max_y - min_y)
    pad = pad_scale * max(w, h)

    x = clamp01(min_x - pad)
    y = clamp01(min_y - pad)
    w = clamp01(w + pad * 2.0)
    h = clamp01(h + pad * 2.0)

    if x + w > 1.0:
        w = max(0.0, 1.0 - x)
    if y + h > 1.0:
        h = max(0.0, 1.0 - y)

    return (x, y, w, h)


def expand_rect_norm_by_padding_frac(
    rect_norm: Tuple[float, float, float, float],
    pad_frac: float,
) -> Tuple[float, float, float, float]:
    """
    Expand rect in normalized coordinates by a fraction of its own size.
    pad_frac matches the UI 'censor_padding' semantics.
    """
    x, y, w, h = rect_norm
    if pad_frac <= 0.0 or w <= 0.0 or h <= 0.0:
        return rect_norm

    pad_x = w * pad_frac
    pad_y = h * pad_frac

    x = clamp01(x - pad_x)
    y = clamp01(y - pad_y)
    w = clamp01(w + pad_x * 2.0)
    h = clamp01(h + pad_y * 2.0)

    if x + w > 1.0:
        w = max(0.0, 1.0 - x)
    if y + h > 1.0:
        h = max(0.0, 1.0 - y)

    return (x, y, w, h)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
