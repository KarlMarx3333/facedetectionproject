## Goal

Build a **real-time face landmark + auto-framing + censoring** desktop app (no object detection yet) with:

* Webcam/video input
* MediaPipe Face Landmarker (live stream)
* Auto-framing: speed / zoom / offset / deadzone
* Censoring:

  * Face region box/oval + multiple censor methods
  * “Focused” regions like **eyes-only** / **mouth-only** using landmarks
* PySide6 UI with live preview + controls
* Clean architecture so object detection can be added later without rewrites

---

# Phase 0 — Decisions + Constraints (1 time)

### Tech choices

* **Language**: Python
* **UI**: PySide6
* **Capture**: OpenCV (cv2.VideoCapture)
* **Detection**: MediaPipe **Tasks** Face Landmarker (NOT the old solutions API)
* **Render pipeline**: frame → detection results (async) → effects → preview

### Performance targets

* Preview: 30 or 60 fps
* Detection: 15–30 fps (configurable), decoupled from render loop
* Latency: keep “camera operator feel” smooth (smoothing + dt-based)

### Output (for MVP)

* Preview only
* Optional: record to file can come later (but plan hooks now)

---

# Phase 1 — Repo + Skeleton

## 1. Folder layout (keep it boring and scalable)

```
face_app/
  app.py
  ui/
    main_window.py
    widgets.py
  core/
    capture.py
    timing.py
    frame_pipeline.py
    threading.py
  detection/
    mp_face_landmarker.py
    types.py
  tracking/
    smoothing.py
    face_tracker.py
  effects/
    base.py
    autoframe.py
    censor_face.py
    censor_eyes.py
    censor_mouth.py
    utils.py
  assets/
    models/
      face_landmarker.task
  docs/
    NOTES.md
```

### Key rule

**Keep UI work bounded.** Camera capture + detection run off-thread; rendering uses a fixed-step UI tick.

## 2. App loop concept

* A `QTimer` polls at high frequency and advances a fixed-step loop (target ~60hz):

  * grab latest camera frame (or from capture thread)
  * fetch latest detection results (from detector worker)
  * run effects (auto-frame + censor)
  * convert frame to QImage and display

**Detection runs separately** and updates “latest results” atomically.

---

# Phase 2 — Capture Layer

## 1. `core/capture.py`

Provide a class:

* `start(device_index, width, height, fps)`
* `read_latest()` returns (frame_bgr, timestamp)
* `stop()`

Implementation options:

* **Simple**: read in UI timer (works but can stutter)
* **Better** (recommended): a capture thread that constantly reads and stores latest frame

Since you like robust pipelines: do the threaded capture now.

### Capture thread details

* Stores `latest_frame` and `latest_time` under a lock
* Drops frames instead of queueing (lowest latency)

---

# Phase 3 — Detection Layer (Face Landmarks)

## 1. `detection/mp_face_landmarker.py`

Responsibilities:

* Load model (`face_landmarker.task`) once
* Provide `process(frame_rgb, timestamp_ms)` for live stream mode
* Convert MediaPipe output into your own plain dataclasses

### Your internal detection types (`detection/types.py`)

Define:

* `FaceDetection`:

  * `landmarks_2d`: list of (x, y) normalized [0..1]
  * `bbox_norm`: (x, y, w, h) normalized
  * `confidence` (if available / else 1.0)
  * optional `transform` (later)

* `DetectionFrame`:

  * `timestamp_ms`
  * `faces: list[FaceDetection]`

## 2. Detector worker thread

`core/threading.py`:

* A worker thread that:

  * pulls the latest captured frame (downscaled copy)
  * runs face landmarker
  * writes latest `DetectionFrame` into shared state
* Has a configurable **detection FPS cap** (e.g., 20)

### Key: mapping scales

If detection runs on a downscaled frame:

* you still get normalized landmark coords, so mapping back is trivial
* bbox can be derived from landmarks in normalized space

---

# Phase 4 — Tracking + Smoothing (the “camera operator” feel)

This is where your app stops looking like a jittery demo.

## 1. `tracking/smoothing.py`

Implement dt-based smoothing helpers:

### Scalar smoothing (critically damped-ish EMA)

* `smooth = lerp(current, target, 1 - exp(-k * dt))`
  Where:
* `k` is responsiveness (bigger = faster)

### Clamp velocity

Limit change per second:

* `max_step = max_speed * dt`
* `current += clamp(target-current, -max_step, +max_step)`

Use both:

* smooth first, then clamp (or clamp then smooth)

## 2. `tracking/face_tracker.py`

This selects and maintains a stable “primary face”:

* If multiple faces exist, pick:

  * highest confidence
  * or closest to last known position
* Keep face ID-like stability using nearest-center matching

Outputs `TrackedFaceState`:

* smoothed center (norm coords)
* smoothed bbox size (norm)
* smoothed key regions (eyes rect, mouth rect)

Also implement:

* **lost grace period**: keep last target for N ms, then disable auto-frame/censor gracefully

---

# Phase 5 — Effects System (the heart)

Make effects composable, like:

1. auto-frame (changes camera crop)
2. censor overlay (changes pixels)

## 1. Effect interface (`effects/base.py`)

A tiny protocol:

* `apply(frame_bgr, state, controls) -> frame_bgr`
  Where:
* `state` includes tracked face info and frame metadata
* `controls` are UI-driven settings

Also separate:

* **geometry stage** (compute rects)
* **pixel stage** (apply blur/mosaic/solid)

## 2. Auto-framing (`effects/autoframe.py`)

### Inputs

* target point (face center, or nose tip)
* `zoom`
* `offset_x, offset_y` in normalized units
* `follow_speed` (center responsiveness)
* `zoom_speed`
* `deadzone` (normalized)
* output resolution (match preview size or fixed export size later)

### Output

Compute a crop rectangle in source frame pixels:

* target center = tracked_center + offset
* desired crop size = base_size / zoom
* deadzone: if target is inside deadzone region of current crop, don’t adjust center

Then:

* smooth crop center and crop size with dt
* clamp crop within bounds
* crop + resize to output size

**Important detail:** Don’t blur/rescale twice.

* Best: auto-frame first (crop to output), then apply censor in output space.

## 3. Censoring effects

Shared helpers in `effects/utils.py`:

* `pixelate_region(frame, rect, block_size)`
* `blur_region(frame, rect, sigma)`
* `solid_region(frame, rect, color)`
* optional: feather mask

### A) Face censor (`effects/censor_face.py`)

Rect source:

* from tracked face bbox (landmark min/max + padding)
* method: blur / pixelate / solid (legacy `bar` values map to solid)
* padding slider
* optional shape: rectangle vs oval (oval is a mask)

### B) Eyes censor (`effects/censor_eyes.py`)

Compute two eye rects (left and right):

* Use landmarks for each eye group
* Compute min/max bounds
* Expand by padding
  Then apply method to each region

### C) Mouth censor (`effects/censor_mouth.py`)

Same approach, different landmark group

## 4. Landmark groups

You’ll need the landmark indices for:

* left eye contour
* right eye contour
* mouth contour

Plan:

* Put these index lists in `detection/landmark_indices.py`
* Keep it isolated so you can swap them if you change models later

---

# Phase 6 — UI (PySide6)

## 1. Main layout

Left: preview widget
Right: controls panels

### Preview widget

* A preview widget that draws QImage frames directly (no per-frame QPixmap scaling)
* A “debug overlay” toggle to draw landmarks/rects (super useful)

## 2. Controls (right panel)

Group boxes:

### Input

* camera device dropdown
* resolution dropdown
* fps
* flip horizontal toggle (selfie)

### Auto-frame

* enable
* follow speed slider
* zoom slider
* x/y offsets
* deadzone slider
* “target point” dropdown: face center / nose

### Censor

* enable
* mode dropdown: face / eyes / mouth / eyes_mouth
* method dropdown: blur / pixelate / solid
* strength slider (sigma or block size)
* padding slider
* shape dropdown (rect/oval) for face mode

### Debug

* Preview + Output overlay rows
* show text / landmarks / bbox / tracked / regions / crop / deadzone / target / censor rects

## 3. Data flow

UI edits a `ControlsState` object that the pipeline reads each frame.

Implementation:

* store controls in a dataclass
* UI updates it on change
* pipeline reads a snapshot copy each tick

---

# Phase 7 — Debugging + Calibration Tools (do this early)

These save hours.

## 1. On-screen debug overlay

* draw landmarks
* draw face bbox
* draw eye rects / mouth rect
* draw crop rect and deadzone

## 2. Timing stats overlay

* render fps
* detection fps
* ms per frame (render + detect)
* frame latency estimate

## 3. “Freeze detection” button

Holds last detections so you can visually check rect math.

---

# Phase 8 — Packaging (future-proof it now)

Even if you don’t package immediately, plan the hooks.

## 1. Model asset handling

* store `.task` in `assets/models/`
* load via a robust `resource_path()` helper so PyInstaller works later

## 2. Requirements stability

Keep requirements pinned once stable.

---

# Milestones (what “done” looks like)

### MVP 1: Detection + overlays

* camera preview
* landmarks show reliably
* face selection stable
* FPS stable

### MVP 2: Auto-frame feels good

* smooth follow
* deadzone works
* zoom/offset controls behave predictably

### MVP 3: Face censoring solid

* face blur/pixelate/solid
* padding/shape
* works with auto-frame

### MVP 4: Eyes & mouth censoring

* eyes-only rectangle censor
* mouth-only censor
* stable when turning head (as much as 2D landmarks allow)

### MVP 5: Cleanup

* settings persistence (optional)
* better defaults
* basic error handling (no camera, model missing)

---

# Testing checklist (important)

* Different lighting
* Glasses
* Face partially off-screen
* Multiple faces
* Rapid head movement
* CPU-only vs GPU (if applicable)
* Low-res webcam
* Flip on/off correctness

---

# Implementation order (the “don’t get stuck” path)

1. Threaded capture (store latest frame)
2. Face landmarker worker thread (store latest detections)
3. Preview render loop + debug landmarks
4. Face tracker (choose primary face + smoothing)
5. Auto-frame effect
6. Face censor effect
7. Eyes censor
8. Mouth censor
9. UI polishing + presets

---

If you want the next step, I can write:

* a **Codex prompt** that tells it exactly how to create this repo skeleton + implement capture/detection/tracking pipeline first (no censoring yet), *or*
* the full “core loop” pseudocode (classes + thread responsibilities) so you can implement it yourself cleanly.
