# Face Tracking + Auto-Framing Desktop App

## Design Specification (Source of Truth)

---

## 1. Purpose

Build a real-time desktop application that performs **face landmark detection**, drives **auto-framing**, and applies **selective censoring effects** using a stable, low-latency video pipeline.

The system must prioritize:

* Smooth motion (camera-operator feel)
* Low latency
* Expandable architecture
* Deterministic behavior
* UI responsiveness
* Clean separation of responsibilities

Object detection is intentionally **out of scope for V1** but the architecture must allow it to be added later without structural rewrites.

---

## 2. Core Design Principles

### 2.1 Real-Time First

The system is a live video processor — not a batch analyzer.

Requirements:

* Frames must never queue indefinitely.
* Latest-frame wins over completeness.
* Dropping frames is acceptable.
* Latency is worse than frame loss.

---

### 2.2 Non-Blocking UI

The UI thread must **never** perform:

* camera reads
* model inference

Capture and model inference run off-thread. The current implementation performs tracking/effects/render composition on the UI tick.

---

### 2.3 Expandable Pipeline

The architecture must allow future insertion of:

* object detection
* gesture tracking
* pose detection
* segmentation
* recording
* virtual camera output

without rewriting the core loop.

---

### 2.4 Stability Over Reactivity

Avoid jitter.

Prefer smoothed motion over perfectly accurate instantaneous tracking.

Users perceive smoothness as intelligence.

---

### 2.5 Deterministic Frame Flow

Every rendered frame follows:

Capture → Detection → Tracking → Effects → Render

Responsibilities must never be mixed between layers.

---

## 3. System Architecture

### High-Level Pipeline

Camera Thread
↓
Latest Frame Store
↓
Detection Worker
↓
Detection State
↓
Tracking / Smoothing
↓
Effects Engine
↓
Preview/Output Renderer (UI Thread)

Detection runs asynchronously from rendering.

Rendering always uses the **most recent available detection state**.

---

## 4. Module Breakdown

---

## 4.1 Capture Layer

### Responsibilities

* Interface with webcam or video source
* Continuously grab frames
* Store only the newest frame
* Timestamp frames

### Rules

* Never allow frame backlog
* Prefer overwriting frames

### Output

(frame_bgr, timestamp_ms)

---

## 4.2 Detection Layer

### Technology

MediaPipe **Face Landmarker (Tasks API)**.

Do NOT use deprecated “solutions” APIs.

### Responsibilities

* Run inference in live-stream mode
* Convert output into internal dataclasses
* Avoid leaking MediaPipe types outside this layer

### Internal Types

**FaceDetection**

* landmarks_2d normalized to 0–1
* bbox_norm (x, y, w, h)
* confidence

**DetectionFrame**

* timestamp_ms
* faces[]

---

## 4.3 Tracking Layer

Detection alone is not stable enough for framing.

Tracking converts raw detections into **cinematic motion**.

### Responsibilities

* Select primary face
* Maintain temporal continuity
* Smooth position and size
* Handle temporary detection loss

---

### Face Selection Strategy

Priority order:

1. Closest to previous face
2. Highest confidence
3. Nearest screen center

Avoid rapid switching.

---

### Detection Loss Behavior

When a face disappears:

**Grace Period:** hold last state briefly.

After timeout:

* disable auto-framing
* disable censoring
* return to neutral framing

Never snap.

Fade behavior is preferred.

---

## 5. Motion Smoothing

All smoothing must be **dt-based**, not frame-based.

### Recommended Model

Exponential smoothing:

alpha = 1 - exp(-k * dt)
value = lerp(current, target, alpha)

Where **k** controls responsiveness.

---

### Velocity Clamp

Prevent sudden jumps:

max_step = max_speed * dt
delta = clamp(target - current, ±max_step)

Use for:

* crop center
* crop size
* censor rectangles

---

## 6. Effects Engine

Effects operate after tracking.

Each effect behaves like a pure function.

### Effect Interface

apply(frame, tracked_state, controls) → frame

Effects must not mutate shared state.

---

## 7. Auto-Framing

### Goal

Simulate a smart camera operator — not robotic tracking.

---

### Inputs

* target point (face center or nose)
* zoom
* offsets
* follow speed
* zoom speed
* deadzone

---

### Deadzone Behavior

If the target remains inside the deadzone:

→ Do nothing.

This prevents micro-adjustments and is critical for perceived stability.

---

### Crop Algorithm

1. Compute desired crop rectangle
2. Smooth center
3. Smooth crop size
4. Clamp to frame bounds
5. Crop
6. Resize to output resolution

---

### Ordering Rule (Important)

Auto-frame FIRST
Censor SECOND

Never censor pre-crop unless intentionally designing source-space effects.

---

## 8. Censoring System

Censoring is landmark-driven.

Object detection is NOT required for eyes or mouth — landmarks are faster and more stable.

---

### Supported Regions (V1)

* Full face
* Eyes
* Mouth

---

### Region Computation

For each landmark group:

1. Compute min/max bounds
2. Expand with padding
3. Smooth rectangle
4. Apply effect

---

### Censor Methods

* Gaussian blur
* Pixelation
* Solid fill
* (legacy `bar` values map to solid fill internally)

Optional future upgrades:

* feathered masks
* oval masks

---

## 9. Threading Model

### Threads

**Capture Thread**
Owns the camera.

**Detection Thread**
Owns model inference.

**UI Thread**
Fixed-step pipeline tick + render presentation.

Never violate ownership boundaries.

---

### Shared State Rules

* Use atomic replacement or locks
* Never partially update structures

---

## 10. Performance Targets

Render: 30–60 FPS
Detection: 15–30 FPS
Latency: Minimize

---

### Optimization Strategy

If needed:

* Downscale frames for detection
* Map normalized coordinates back to full resolution

This is preferred over running inference at full resolution.

---

## 11. UI Architecture

Layout:

Preview on the left.
Controls on the right.

### Control Groups

**Input**

* camera
* resolution
* fps
* mirror toggle

**Auto Frame**

* enable
* zoom
* follow speed
* offsets
* deadzone

**Censor**

* enable
* region
* method
* strength
* padding

**Debug**

* landmarks
* bounding boxes
* crop rectangle
* FPS

Debug overlays are mandatory during development.

---

## 12. Failure Handling

System must tolerate:

* camera disconnect
* model load failure
* zero faces
* multiple faces
* low light
* motion blur

Fail soft.

Never crash the UI loop.

---

## 13. Packaging Considerations

Plan for PyInstaller early.

### Model Loading

Use a resource-path helper so bundled assets resolve correctly.

Avoid hardcoded paths.

---

## 14. Out of Scope (V1)

* object detection
* recording
* virtual camera
* segmentation
* GPU inference tuning
* multi-person framing

The design must **not block** these later.

---

## 15. MVP Definition

V1 is complete when:

* Stable face detection
* Smooth auto-framing
* Face blur works
* Eyes-only censor works
* Mouth censor works
* UI remains responsive
* No major jitter

---

## 16. Guiding Philosophy

Smooth > Fast
Stable > Reactive
Modular > Clever
Latest Frame > All Frames

Build it like a real-time system — not a demo.
