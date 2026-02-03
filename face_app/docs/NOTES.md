# Face App Notes

Run the app:

```bash
python -m face_app.app
```

Dependencies (Stage 1):
- Python 3.10+
- PySide6
- numpy
- opencv-python (used for placeholder text in the pipeline; optional but recommended)

Stage 3 prerequisites:
- Install MediaPipe Tasks: `python -m pip install mediapipe`
- Ensure the model file exists at `face_app/assets/models/face_landmarker.task`

Model placeholder:
- Replace `face_app/assets/models/face_landmarker.task` with the real MediaPipe model in later stages.
