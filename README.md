# Face App

A Python desktop app that captures webcam video, runs MediaPipe Face Landmarker, applies tracking/smoothing and effects (auto-framing + censoring), and renders a live preview with a PySide6 UI.

## Features
- Live webcam preview
- MediaPipe Face Landmarker (Tasks API, LIVE_STREAM)
- Tracking + smoothing for a stable primary face
- Auto-framing controls (zoom, smart zoom, follow speed, zoom speed, offsets, deadzone, target)
- Censoring: face / eyes / mouth / eyes_mouth with blur, pixelate, or solid; rect/oval shapes
- Restore Defaults (global and per-category)
- Basic/Advanced sections per control category
- Effect presets for Auto-frame + Censor (Apply / Save / Save As / Delete)
- Debug overlays with independent Preview/Output toggles (overlay, text, landmarks, bbox, tracked, regions, crop, deadzone, target, censor)
- Borderless Output Window for OBS capture

## Quick Start

### Python
Use Python 3.11 (64-bit recommended). Dependencies are pinned in `requirements.txt` for reproducible installs.

### Install
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Model asset
The app expects the Face Landmarker model at:
```
face_app/assets/models/face_landmarker.task
```
If the model is missing or empty, detection will be disabled and the UI will show an error. Download the official MediaPipe Face Landmarker `.task` model and place it at that path.

### Run
```bash
python -m face_app.app
```

## Controls Overview

- Global **Restore Defaults** resets all controls at once.
- Each category includes a per-category **Restore** button.
- Categories are split into always-visible **Basic** settings and collapsible **Advanced** settings.
- **Presets** affect only Auto-frame + Censor settings and persist across restarts.

### Input
- Device index, resolution, FPS
- Flip horizontal
- Start/Stop/Restart camera

### Detection
- Enable detection
- FPS cap
- Downscale (0.5x / 0.75x / 1.0x)
- Max faces
- Search mode (full-res when results are missing for a period)
- Reacquire Assist (ROI pad, min confidence, small-face threshold)
- Watchdog restart (auto-restart landmarker on stalls)
- Confidence thresholds (min detection/presence/tracking)

### Tracking
- Enable tracking
- Grace period (hold last result briefly)
- Max detection age
- Reacquire anchor window
- Smoothing + max speed
- Deadzone + matching/switching thresholds
- Outlier rejection thresholds

### Auto-frame
- Enable auto-framing
- Zoom + Smart Zoom, follow speed, zoom speed
- Deadzone
- Offsets (X/Y)
- Target (center or nose)

### Censor
- Enable censor
- Mode: face / eyes / mouth / eyes_mouth
- Method: blur / pixelate / solid
- Shape: rect / oval
- Strength + padding

### Debug
- Two toggle rows: Preview and Output
- Columns: Overlay / Text / LM / BBox / Trk / Reg / Crop / DZ / Tgt / Censor
- Output Window button toggles a clean borderless output window for OBS capture

## Troubleshooting
- **Camera won’t open**: try a different device index, verify camera permissions, or close other apps using the camera.
- **Detection not running**: ensure the model file exists at `face_app/assets/models/face_landmarker.task` and MediaPipe is installed. Check the Detection status label.
- **Performance**: lower detection FPS or use Downscale; disable landmarks/bbox overlays.

## Repo Layout
```
face_app/
  app.py
  core/
    capture.py
    frame_pipeline.py
    pipeline_state.py
    pipeline_types.py
    threading.py
    timing.py
  detection/
    mp_face_landmarker.py
    types.py
  effects/
    base.py
    chain.py
    autoframe.py
    censor_face.py
    censor_eyes.py
    censor_mouth.py
    utils.py
  tracking/
    face_tracker.py
    smoothing.py
  ui/
    main_window.py
    output_window.py
    video_frame_widget.py
    widgets.py
Docs/
  DESIGN_SPEC.md
  DESIGN_PLAN.md
```

## License
No license file found in this repo.

## Known limitations
- Detection confidence scores aren’t exposed by the current MediaPipe landmarks output, so `FaceDetection.confidence` is treated as `1.0`.
- There is no recording or virtual camera output in the current codebase.
