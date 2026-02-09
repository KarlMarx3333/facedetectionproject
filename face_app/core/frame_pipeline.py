"""Frame pipeline with capture, detection, tracking, and effects (Stage 5)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional, TYPE_CHECKING

import numpy as np

from .capture import CaptureService
from .pipeline_state import PipelineState
from .pipeline_types import FrameContext, FramePacket, RenderResult, make_identity_transform
from .timing import RollingFPS, now_ms
from ..detection.types import DetectionFrame
from ..effects import AutoframeEffect, CensorEyesEffect, CensorFaceEffect, CensorMouthEffect, EffectChain
from ..tracking.face_tracker import FaceTracker, TrackedFaceState

if TYPE_CHECKING:
    from .threading import DetectorWorker

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


@dataclass
class ControlsState:
    """Container for UI-controlled settings."""

    input_device_index: int = 0
    input_width: int = 1280
    input_height: int = 720
    input_fps: int = 30
    flip_horizontal: bool = True

    autoframe_enable: bool = False
    autoframe_zoom: float = 1.12
    # Normalized follow/zoom smoothing in [0.1..1.0] (0.1 slow, 1.0 snap).
    autoframe_follow_speed: float = 0.35
    autoframe_zoom_speed: float = 0.28
    autoframe_deadzone: float = 0.08
    autoframe_offset_x: float = 0.0
    autoframe_offset_y: float = -0.05
    autoframe_target: str = "center"
    autoframe_smart_zoom_enable: bool = False

    censor_enable: bool = False
    censor_mode: str = "face"
    censor_method: str = "blur"
    censor_strength: float = 12.0
    censor_padding: float = 0.15
    censor_shape: str = "rect"

    detection_enable: bool = True
    detection_fps: int = 20
    detection_downscale: float = 0.75
    detection_max_faces: int = 1
    detection_search_enable: bool = True
    detection_search_after_ms: int = 700
    detection_search_downscale: float = 1.0
    detection_watchdog_enable: bool = True
    detection_watchdog_restart_ms: int = 5000
    detection_min_face_detection_confidence: float = 0.60
    detection_min_face_presence_confidence: float = 0.60
    detection_min_tracking_confidence: float = 0.60
    detection_assist_enable: bool = True
    detection_assist_face_detector_min_conf: float = 0.35
    detection_assist_roi_pad: float = 0.35
    detection_assist_small_face_area: float = 0.0
    detection_debug_console: bool = False
    detection_debug_to_file: bool = False

    tracking_enable: bool = True
    tracking_grace_ms: int = 500
    tracking_max_detection_age_ms: int = 1500
    tracking_reacquire_anchor_ms: int = 2500
    tracking_smooth_k: float = 10.0
    tracking_max_speed: float = 1.6
    tracking_region_pad: float = 0.10
    tracking_deadzone: float = 0.020
    tracking_match_radius: float = 0.14
    tracking_switch_frames: int = 6
    tracking_switch_margin: float = 0.05
    tracking_outlier_center_jump: float = 0.22
    tracking_outlier_area_ratio: float = 2.2

    debug_show_text: bool = True
    debug_show_overlay: bool = True
    debug_show_landmarks: bool = False
    debug_show_bbox: bool = False
    debug_freeze_detection: bool = False
    debug_show_tracked: bool = True
    debug_show_regions: bool = False
    debug_show_crop: bool = True
    debug_show_deadzone: bool = True
    debug_show_target: bool = False
    debug_show_censor_rect: bool = False

    debug_output_show_overlay: bool = False
    debug_output_show_text: bool = False
    debug_output_show_landmarks: bool = False
    debug_output_show_bbox: bool = False
    debug_output_show_tracked: bool = False
    debug_output_show_regions: bool = False
    debug_output_show_crop: bool = False
    debug_output_show_deadzone: bool = False
    debug_output_show_target: bool = False
    debug_output_show_censor_rect: bool = False

    output_window_resizable: bool = True
    output_window_scale_percent: int = 100
    output_window_always_on_top: bool = False
    output_window_click_through: bool = False


@dataclass(frozen=True)
class OverlayFlags:
    show_text: bool
    show_landmarks: bool
    show_bbox: bool
    show_tracked: bool
    show_regions: bool
    show_crop: bool
    show_deadzone: bool
    show_target: bool
    show_censor_rect: bool


class FramePipeline:
    """Pipeline that renders the latest captured frame with detection overlays."""

    def __init__(
        self,
        get_controls_snapshot: Callable[[], ControlsState],
        capture: CaptureService,
        detector: Optional[DetectorWorker],
    ) -> None:
        self._get_controls_snapshot = get_controls_snapshot
        self._capture = capture
        self._detector = detector
        self._fps = RollingFPS()
        self._tracker = FaceTracker()
        self._frame_index = 0

        self._fx_autoframe = AutoframeEffect()
        self._fx_censor_face = CensorFaceEffect()
        self._fx_censor_eyes = CensorEyesEffect()
        self._fx_censor_mouth = CensorMouthEffect()

    def set_detector(self, detector: Optional[DetectorWorker]) -> None:
        self._detector = detector

    def tick(self, dt: float, preview_enabled: bool = True) -> RenderResult:
        self._frame_index += 1
        controls = self._get_controls_snapshot()
        pipeline_fps = self._fps.update(dt)

        frame, capture_ts = self._capture.read_latest()
        if frame is None:
            placeholder = self._placeholder_frame(controls, pipeline_fps, self._capture.last_error())
            return RenderResult(output_bgr=placeholder, preview_bgr=placeholder)

        if cv2 is None:
            return RenderResult(output_bgr=frame, preview_bgr=frame)

        now = now_ms()

        detection_frame: Optional[DetectionFrame] = None
        detect_status = None
        detect_submit_fps = None
        detect_result_fps = None
        detect_age = None
        detect_search_mode = None
        detect_effective_downscale = None
        detect_assist_active = None
        detect_assist_roi = None
        detect_assist_fails = None
        detect_assist_last_success_age_ms = None
        detect_assist_info = None

        if self._detector is None:
            detect_status = "Detect: unavailable"
        else:
            detection_frame = self._detector.get_latest()
            status = self._detector.get_status()
            detect_submit_fps = status.get("submit_fps")
            detect_result_fps = status.get("result_fps")
            detect_age = status.get("last_result_age_ms")
            detect_search_mode = status.get("search_mode_active")
            detect_effective_downscale = status.get("effective_downscale")
            detect_assist_active = status.get("assist_active")
            detect_assist_roi = status.get("assist_roi_px")
            detect_assist_fails = status.get("assist_fails")
            detect_assist_last_success_age_ms = status.get("assist_last_success_age_ms")
            detect_assist_info = status.get("assist_info")
            last_error = status.get("last_error")
            if last_error:
                detect_status = f"Detect error: {last_error}"

            if not controls.detection_enable:
                detect_status = "Detect: disabled"
                detection_frame = None
                detect_submit_fps = None
                detect_result_fps = None
            elif controls.debug_freeze_detection:
                detect_status = "Detect: frozen"

            if detection_frame is not None:
                detect_age = max(0, now - detection_frame.timestamp_ms)
            elif detect_status is None:
                detect_status = "Detect: no result"

        tracked_state: Optional[TrackedFaceState] = None
        tracking_status = None
        if controls.tracking_enable:
            tracked_state = self._tracker.update(detection_frame, now, dt, controls)
            if tracked_state.valid:
                tracking_status = "Track: STALE" if tracked_state.stale else "Track: OK"
            else:
                tracking_status = "Track: LOST"
        else:
            self._tracker.reset()
            tracking_status = "Track: disabled"

        active_effects = self._build_effects_list(controls)
        effect_names = [effect.name for effect in active_effects]

        # Use the capture frame directly when safe to avoid a full-frame copy.
        # We only require a writable base if we are about to run pixel-modifying effects.
        if controls.flip_horizontal:
            output = cv2.flip(frame, 1)
        elif active_effects:
            output = frame.copy()
        else:
            output = frame

        packet = FramePacket(
            frame_bgr=output,
            transform=make_identity_transform(output.shape[1], output.shape[0]),
        )
        ctx = FrameContext(
            dt=dt,
            now_ms=now,
            frame_index=self._frame_index,
            render_fps=pipeline_fps,
            detect_fps=detect_result_fps,
            detect_age_ms=detect_age,
            tracking_age_ms=tracked_state.age_ms if tracked_state and tracked_state.valid else None,
        )
        state = PipelineState(
            detections=detection_frame,
            tracked=tracked_state if tracked_state and tracked_state.valid else None,
            capture_timestamp_ms=capture_ts,
            detection_timestamp_ms=detection_frame.timestamp_ms if detection_frame else None,
            tracking_timestamp_ms=tracked_state.timestamp_ms if tracked_state and tracked_state.valid else None,
        )

        packet = EffectChain(active_effects).apply(packet, ctx, state, controls)

        base_bgr = packet.frame_bgr

        preview_bgr = base_bgr
        if preview_enabled and controls.debug_show_overlay:
            preview_bgr = base_bgr.copy()
            preview_flags = OverlayFlags(
                show_text=controls.debug_show_text,
                show_landmarks=controls.debug_show_landmarks,
                show_bbox=controls.debug_show_bbox,
                show_tracked=controls.debug_show_tracked,
                show_regions=controls.debug_show_regions,
                show_crop=controls.debug_show_crop,
                show_deadzone=controls.debug_show_deadzone,
                show_target=controls.debug_show_target,
                show_censor_rect=controls.debug_show_censor_rect,
            )
            self._draw_overlay(
                preview_bgr,
                controls,
                pipeline_fps,
                detection_frame,
                detect_submit_fps,
                detect_result_fps,
                detect_age,
                detect_status,
                detect_search_mode,
                detect_effective_downscale,
                detect_assist_active,
                detect_assist_roi,
                detect_assist_fails,
                detect_assist_last_success_age_ms,
                detect_assist_info,
                tracked_state,
                tracking_status,
                effect_names,
                state,
                preview_flags,
                packet.transform,
            )

        output_bgr = base_bgr
        if controls.debug_output_show_overlay:
            output_bgr = base_bgr.copy()
            output_flags = OverlayFlags(
                show_text=controls.debug_output_show_text,
                show_landmarks=controls.debug_output_show_landmarks,
                show_bbox=controls.debug_output_show_bbox,
                show_tracked=controls.debug_output_show_tracked,
                show_regions=controls.debug_output_show_regions,
                show_crop=controls.debug_output_show_crop,
                show_deadzone=controls.debug_output_show_deadzone,
                show_target=controls.debug_output_show_target,
                show_censor_rect=controls.debug_output_show_censor_rect,
            )
            self._draw_overlay(
                output_bgr,
                controls,
                pipeline_fps,
                detection_frame,
                detect_submit_fps,
                detect_result_fps,
                detect_age,
                detect_status,
                detect_search_mode,
                detect_effective_downscale,
                detect_assist_active,
                detect_assist_roi,
                detect_assist_fails,
                detect_assist_last_success_age_ms,
                detect_assist_info,
                tracked_state,
                tracking_status,
                effect_names,
                state,
                output_flags,
                packet.transform,
            )

        return RenderResult(output_bgr=output_bgr, preview_bgr=preview_bgr)

    def _build_effects_list(self, controls: ControlsState) -> list:
        effects = []
        if controls.autoframe_enable:
            effects.append(self._fx_autoframe)

        if controls.censor_enable:
            mode = controls.censor_mode
            if mode == "face":
                effects.append(self._fx_censor_face)
            elif mode == "eyes":
                effects.append(self._fx_censor_eyes)
            elif mode == "mouth":
                effects.append(self._fx_censor_mouth)
            elif mode == "eyes_mouth":
                effects.append(self._fx_censor_eyes)
                effects.append(self._fx_censor_mouth)

        return effects

    def _placeholder_frame(self, controls: ControlsState, pipeline_fps: float, error: str) -> np.ndarray:
        width = max(320, int(controls.input_width))
        height = max(240, int(controls.input_height))

        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (0, 0, 0)

        if cv2 is None:
            return frame

        lines = [
            "Stage 6: Autoframe",
            "Camera stopped / no frame",
        ]
        if error:
            lines.append(f"Error: {error}")
        lines.append(f"Pipeline FPS: {pipeline_fps:0.1f}")

        y = 38
        for line in lines:
            cv2.putText(
                frame,
                line,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            y += 28

        return frame

    def _draw_overlay(
        self,
        frame: np.ndarray,
        controls: ControlsState,
        pipeline_fps: float,
        detection_frame: Optional[DetectionFrame],
        detect_submit_fps: Optional[float],
        detect_result_fps: Optional[float],
        detect_age: Optional[int],
        detect_status: Optional[str],
        detect_search_mode: Optional[bool],
        detect_effective_downscale: Optional[float],
        detect_assist_active: Optional[bool],
        detect_assist_roi: Optional[tuple[int, int]],
        detect_assist_fails: Optional[int],
        detect_assist_last_success_age_ms: Optional[int],
        detect_assist_info: Optional[str],
        tracked_state: Optional[TrackedFaceState],
        tracking_status: Optional[str],
        effect_names: list[str],
        state: PipelineState,
        flags: OverlayFlags,
        transform,
    ) -> None:
        if flags.show_text:
            lines = [
                "Stage 6: Autoframe",
                f"Pipeline FPS: {pipeline_fps:0.1f}",
            ]
            if detect_submit_fps is not None or detect_result_fps is not None:
                submit_text = f"{detect_submit_fps:0.1f}" if detect_submit_fps is not None else "--"
                result_text = f"{detect_result_fps:0.1f}" if detect_result_fps is not None else "--"
                lines.append(f"Detect FPS: submit {submit_text} / result {result_text}")
            if detect_age is not None:
                lines.append(f"Detect age: {detect_age} ms")
            if detect_search_mode is not None:
                mode_text = "ON" if detect_search_mode else "OFF"
                if detect_effective_downscale is not None:
                    lines.append(
                        f"Detect search: {mode_text} (scale {float(detect_effective_downscale):0.2f}x)"
                    )
                else:
                    lines.append(f"Detect search: {mode_text}")
            if detect_assist_active is not None:
                assist_text = "ON" if detect_assist_active else "OFF"
                assist_parts = []
                if detect_assist_roi:
                    assist_parts.append(f"ROI {detect_assist_roi[0]}x{detect_assist_roi[1]}")
                if isinstance(detect_assist_fails, int):
                    assist_parts.append(f"fail {detect_assist_fails}")
                if isinstance(detect_assist_last_success_age_ms, int):
                    assist_parts.append(f"last {detect_assist_last_success_age_ms} ms")
                if detect_assist_info:
                    assist_parts.append(detect_assist_info)
                if assist_parts:
                    lines.append(f"Assist: {assist_text} ({', '.join(assist_parts)})")
                else:
                    lines.append(f"Assist: {assist_text}")
            if detect_status:
                lines.append(detect_status)

            if tracking_status:
                lines.append(tracking_status)
            if tracked_state and tracked_state.valid:
                lines.append(f"Track age: {tracked_state.age_ms} ms")
                lines.append(f"Track face: {tracked_state.face_index}")

            if effect_names:
                lines.append(f"FX: {', '.join(effect_names)}")
            else:
                lines.append("FX: (none)")
            if controls.autoframe_enable:
                z_set = float(getattr(controls, "autoframe_zoom", 1.0))
                z_act = state.notes.get("autoframe_zoom_actual")
                crop_px = state.notes.get("autoframe_crop_px")
                smart_text = (
                    ", Smart Zoom" if bool(getattr(controls, "autoframe_smart_zoom_enable", False)) else ""
                )
                if isinstance(crop_px, tuple) and len(crop_px) == 2:
                    cw, ch = crop_px
                    if isinstance(z_act, (int, float)):
                        lines.append(
                            f"Autoframe: ON (Zoom set {z_set:0.2f}, actual {float(z_act):0.2f}, crop {cw}x{ch}{smart_text})"
                        )
                    else:
                        lines.append(
                            f"Autoframe: ON (Zoom set {z_set:0.2f}, crop {cw}x{ch}{smart_text})"
                        )
                else:
                    lines.append(f"Autoframe: ON (Zoom set {z_set:0.2f}{smart_text})")
            else:
                lines.append("Autoframe: OFF")

            if controls.censor_enable:
                lines.append(
                    f"Censor: {controls.censor_mode} {controls.censor_method} {controls.censor_shape} "
                    f"(strength {controls.censor_strength:0.1f}, pad {controls.censor_padding:0.2f})"
                )

            y = 28
            for line in lines:
                cv2.putText(
                    frame,
                    line,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                y += 22

        if detection_frame is not None:
            for face_index, face in enumerate(detection_frame.faces):
                if flags.show_bbox:
                    rect = _map_norm_rect_to_output_px(face.bbox_norm, transform)
                    if rect is not None:
                        x0, y0, x1, y1 = rect
                        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 2)
                        cv2.putText(
                            frame,
                            f"Face {face_index}",
                            (x0, max(0, y0 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

                if flags.show_landmarks:
                    for lx, ly in face.landmarks_2d:
                        pt = _map_norm_point_to_output_px(lx, ly, transform)
                        if pt is None:
                            continue
                        px, py = pt
                        cv2.circle(frame, (px, py), 1, (0, 255, 0), -1)

        if tracked_state and tracked_state.valid:
            if flags.show_tracked:
                color = (0, 200, 255) if tracked_state.stale else (255, 0, 255)
                rect = _map_norm_rect_to_output_px(tracked_state.bbox_norm, transform)
                if rect is not None:
                    x0, y0, x1, y1 = rect
                    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
                center = _map_norm_point_to_output_px(
                    tracked_state.center_norm[0],
                    tracked_state.center_norm[1],
                    transform,
                )
                if center is not None:
                    cx, cy = center
                    cv2.circle(frame, (cx, cy), 4, color, 2)

            if flags.show_regions:
                left = _map_norm_rect_to_output_px(tracked_state.left_eye_rect_norm, transform)
                right = _map_norm_rect_to_output_px(tracked_state.right_eye_rect_norm, transform)
                mouth = _map_norm_rect_to_output_px(tracked_state.mouth_rect_norm, transform)
                if left is not None:
                    cv2.rectangle(frame, (left[0], left[1]), (left[2], left[3]), (0, 255, 0), 1)
                if right is not None:
                    cv2.rectangle(frame, (right[0], right[1]), (right[2], right[3]), (0, 180, 255), 1)
                if mouth is not None:
                    cv2.rectangle(frame, (mouth[0], mouth[1]), (mouth[2], mouth[3]), (255, 0, 0), 1)

        if controls.autoframe_enable:
            target_norm = state.notes.get("autoframe_target_norm")
            if target_norm and flags.show_target:
                pt = _map_norm_point_to_output_px(target_norm[0], target_norm[1], transform)
                if pt is not None:
                    tx, ty = pt
                    cv2.circle(frame, (tx, ty), 6, (255, 255, 0), 2)

            crop_norm = state.notes.get("autoframe_crop_norm")
            if crop_norm and flags.show_crop:
                if transform.crop_rect_px is None:
                    rect = _map_norm_rect_to_output_px(crop_norm, transform)
                    if rect is not None:
                        x0, y0, x1, y1 = rect
                        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 200, 0), 1)

            dz_norm = state.notes.get("autoframe_deadzone_norm")
            if dz_norm and flags.show_deadzone:
                rect = _map_norm_rect_to_output_px(dz_norm, transform)
                if rect is not None:
                    x0, y0, x1, y1 = rect
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 0), 1)

        if flags.show_censor_rect:
            _draw_censor_rects(frame, state)


def rect_norm_to_px(rect: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    x0 = int(max(0.0, min(1.0, x)) * width)
    y0 = int(max(0.0, min(1.0, y)) * height)
    x1 = int(max(0.0, min(1.0, x + w)) * width)
    y1 = int(max(0.0, min(1.0, y + h)) * height)
    return (x0, y0, x1, y1)


def clone_controls(state: ControlsState) -> ControlsState:
    """Return a shallow copy of ControlsState."""
    return replace(state)


def _map_norm_point_to_output_px(
    x_norm: float,
    y_norm: float,
    transform,
) -> Optional[tuple[int, int]]:
    src_w, src_h = transform.src_size
    dst_w, dst_h = transform.dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None

    abs_x = x_norm * src_w
    abs_y = y_norm * src_h

    if transform.crop_rect_px is None:
        out_x = x_norm * dst_w
        out_y = y_norm * dst_h
    else:
        crop_x, crop_y, crop_w, crop_h = transform.crop_rect_px
        if crop_w <= 0 or crop_h <= 0:
            return None
        out_x = (abs_x - crop_x) / crop_w * dst_w
        out_y = (abs_y - crop_y) / crop_h * dst_h

    if out_x < 0 or out_x >= dst_w or out_y < 0 or out_y >= dst_h:
        return None

    return (int(out_x), int(out_y))


def _map_norm_rect_to_output_px(
    rect_norm: tuple[float, float, float, float],
    transform,
) -> Optional[tuple[int, int, int, int]]:
    src_w, src_h = transform.src_size
    dst_w, dst_h = transform.dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None

    x, y, w, h = rect_norm
    abs_x = x * src_w
    abs_y = y * src_h
    abs_w = w * src_w
    abs_h = h * src_h

    if transform.crop_rect_px is None:
        out_x = x * dst_w
        out_y = y * dst_h
        out_w = w * dst_w
        out_h = h * dst_h
    else:
        crop_x, crop_y, crop_w, crop_h = transform.crop_rect_px
        if crop_w <= 0 or crop_h <= 0:
            return None
        out_x = (abs_x - crop_x) / crop_w * dst_w
        out_y = (abs_y - crop_y) / crop_h * dst_h
        out_w = abs_w / crop_w * dst_w
        out_h = abs_h / crop_h * dst_h

    x0 = max(0, int(out_x))
    y0 = max(0, int(out_y))
    x1 = min(dst_w, int(out_x + out_w))
    y1 = min(dst_h, int(out_y + out_h))

    if x1 <= x0 or y1 <= y0:
        return None

    return (x0, y0, x1, y1)


def _draw_rect_outline(frame: np.ndarray, rect: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x, y, w, h = rect
    x0 = int(x)
    y0 = int(y)
    x1 = int(x + w)
    y1 = int(y + h)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1)


def _draw_oval_outline(frame: np.ndarray, rect: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x, y, w, h = rect
    center = (int(x + w / 2), int(y + h / 2))
    axes = (max(1, int(w / 2)), max(1, int(h / 2)))
    cv2.ellipse(frame, center, axes, 0, 0, 360, color, 1)


def _iter_censor_rects(state: PipelineState) -> list[tuple[tuple[int, int, int, int], str]]:
    rects: list[tuple[tuple[int, int, int, int], str]] = []

    face_rect = state.notes.get("censor_face_rect_px")
    if face_rect:
        rects.append((face_rect, state.notes.get("censor_face_shape", "rect")))

    eyes_rects = state.notes.get("censor_eyes_rects_px")
    if eyes_rects:
        shape = state.notes.get("censor_eyes_shape", "rect")
        for rect in eyes_rects:
            rects.append((rect, shape))

    mouth_rect = state.notes.get("censor_mouth_rect_px")
    if mouth_rect:
        rects.append((mouth_rect, state.notes.get("censor_mouth_shape", "rect")))

    return rects


def _draw_censor_rects(frame: np.ndarray, state: PipelineState) -> None:
    rects = _iter_censor_rects(state)
    for rect, shape in rects:
        _draw_rect_outline(frame, rect, (0, 255, 255))
        if shape == "oval":
            _draw_oval_outline(frame, rect, (0, 255, 255))
