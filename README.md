# Virtual-mouse

Hand-tracking OS mouse controller in Python supporting cursor movement, left click, pinch-to-drag, and vertical scrolling.

## Project Structure

```text
src/hand_ctrl/
├── capture/
│   └── camera.py        # Webcam capture
├── control/
│   ├── cursor.py        # Cursor smoothing and mapping
│   └── mouse.py         # OS mouse events
├── gesture/
│   ├── geometry.py      # Landmark math / distances
│   └── pinch.py         # Pinch, drag, and scroll logic
├── perception/
│   └── landmarks.py     # Hand landmark tracking
└── main.py              # Entry point
```

## Setup
1. Create and activate a virtual environment:
    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    ```
2. Install your dependencies (opencv-python, mediapipe, pyautogui, etc.).

3. Place the MediaPipe hand landmarker model file at:

    **models/hand_landmarker.task**

    (Ignored by .gitignore due to file size.)

## Run

From the project root in PowerShell:
```powershell
    $env:PYTHONPATH="src"
    python -m hand_ctrl.main
```


## Controls

- **Move cursor:** Hand tracking
- **Left click / Drag:** Pinch gesture
- **Scroll Up / Down:** Touch scroll gesture

## Notes

- Currently parked at v0.1 as a working modular baseline.

- Future ideas: index-only pointing to reduce hand fatigue, pyproject.toml for packaging, and a pinned requirements.txt.