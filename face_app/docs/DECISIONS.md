# Stage 0 Decisions

Status: done.

Key choices:
- PySide6 for the UI.
- Frame pipeline returns a placeholder numpy frame with simple overlays.
- Resource paths resolved via `core/timing.py::resource_path` for PyInstaller compatibility.
