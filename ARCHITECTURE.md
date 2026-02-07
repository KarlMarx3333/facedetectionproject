# Architecture

This document describes the current implementation of the Face App as it exists in the repo.

## High-Level Data Flow

```
Capture thread
  -> Latest frame store
  -> DetectorWorker (MediaPipe Live Stream)
  -> DetectionFrame (latest-only)
  -> FaceTracker (smoothing + primary selection)
  -> Effects chain (autoframe -> censor)
  -> UI render (preview + optional output window)
```

Rendering always uses the latest available detection/tracking state (latest-frame wins, no queues).

## Threading Model
- **Capture thread** (`core/capture.py`): Continuously reads frames from `cv2.VideoCapture` and stores only the latest frame + timestamp.
- **DetectorWorker thread** (`core/threading.py`): Pulls the latest frame, optionally downsamples, submits to MediaPipe, and parses results into a latest-only `DetectionFrame`.
- **UI thread** (`ui/main_window.py`): Runs a `QTimer` polling loop with fixed-step pipeline ticks (target 60 Hz), then updates preview/output widgets.

Capture and detection inference are off-thread; frame pipeline/effects/render presentation happen on the UI thread.

## Core Modules and Responsibilities

### `face_app/core/capture.py`
- Owns `CaptureService` (threaded capture).
- Stores latest frame + timestamp (monotonic ms).

### `face_app/core/threading.py`
- `DetectorWorker` runs MediaPipe submissions off-thread.
- Parses raw landmark results into `DetectionFrame`.
- Handles search mode (full-res when results are missing) and watchdog restarts.

### `face_app/detection/mp_face_landmarker.py`
- MediaPipe Tasks Face Landmarker wrapper (LIVE_STREAM).
- Callback is minimal; raw results are drained by the worker.
- Supports restart + stats.

### `face_app/detection/types.py`
- `FaceDetection`: landmarks (normalized), bbox (normalized), confidence.
- `DetectionFrame`: timestamp + list of faces.

### `face_app/tracking/face_tracker.py`
- Selects a primary face and smooths center/size with dt-based smoothing.
- Supports grace period and reacquire anchor memory.

### `face_app/tracking/smoothing.py`
- dt-based exponential smoothing and velocity clamps.

### `face_app/effects/*`
- `base.py`: effect interface.
- `chain.py`: sequential effect runner.
- `autoframe.py`: smooth crop/zoom/offset/deadzone.
- `censor_face.py`, `censor_eyes.py`, `censor_mouth.py`: apply blur/pixelate/solid (legacy `bar` values map to solid).
- `utils.py`: region helpers and fast blur.

### `face_app/core/frame_pipeline.py`
- Owns `ControlsState` defaults and per-tick orchestration.
- Pulls latest capture frame and detection/tracking state.
- Runs effects chain then draws debug overlays into the frame.

### `face_app/ui/*`
- `main_window.py`: QMainWindow, QTimer loop, service orchestration, status text.
- `widgets.py`: control panels + `PreviewWidget` wrapper around `VideoFrameWidget`.
- `output_window.py`: borderless OBS-friendly output window.
- `video_frame_widget.py`: direct `QImage` painter path for preview/output frame rendering.

## Key Data Structures

- **DetectionFrame** (`detection/types.py`)
  - `timestamp_ms`, `faces: List[FaceDetection]`

- **FaceDetection** (`detection/types.py`)
  - `landmarks_2d` (normalized 0..1), `bbox_norm`, `confidence`

- **TrackedFaceState** (`tracking/face_tracker.py`)
  - Smoothed bbox/center and eye/mouth rects, valid/stale flags

- **FramePacket / FrameContext / PipelineState** (`core/pipeline_types.py`, `core/pipeline_state.py`)
  - Packet: frame + transform metadata
  - Context: per-tick timing + FPS values
  - State: latest detection/tracking + debug notes for effects

## Coordinate Spaces and Mapping
- Landmarks and bboxes are normalized (0..1) in source frame space.
- Effects can modify the frame (e.g., autoframe crop + resize). The active crop is stored in `FramePacket.transform.crop_rect_px`.
- Overlay and censor effects map normalized coordinates to output pixels using the crop rect when present.

## Smoothing Approach
- Tracking and autoframe use dt-based exponential smoothing with velocity clamps.
- Deadzones reduce micro-jitter by ignoring tiny target movements.

## Extension Points
- Add a new effect by implementing an `Effect` in `effects/` and wiring it in `FramePipeline._build_effects_list()`.
- Additional detectors (e.g., object detection) would slot into the detector worker pipeline and feed a new state object for effects to consume.

## Packaging Notes
- `resource_path()` (`core/timing.py`) resolves assets for dev and PyInstaller builds.
- Model asset expected at `face_app/assets/models/face_landmarker.task`.
- For PyInstaller, bundle the `face_app/assets/` directory so the model is available at runtime.
