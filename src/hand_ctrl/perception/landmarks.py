from __future__ import annotations

from typing import Any

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode as VisionRunningMode,
)
import numpy as np


@dataclass
class HandFrame:
    """Single-hand landmark detection result for one video frame."""

    timestamp_ms: float
    landmarks: list[tuple[float, float, float]]
    handedness: str | None


class HandTracker:
    """MediaPipe Tasks `HandLandmarker` wrapper for video streams."""

    def __init__(
        self,
        model_path: str | Path = "models/hand_landmarker.task",
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if num_hands < 1:
            raise ValueError(f"num_hands must be >= 1, got {num_hands}")

        resolved = Path(model_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Hand landmarker model not found: {resolved}")

        base_options = BaseOptions(model_asset_path=str(resolved))
        options = HandLandmarkerOptions(
            base_options=base_options,
            running_mode=VisionRunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._landmarker: Any = HandLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def process_bgr(
        self,
        frame_bgr: np.ndarray | None,
        timestamp_ms: int | float | None = None,
    ) -> HandFrame | None:
        """Convert a BGR frame to RGB, run video hand detection, and return the primary hand."""
        if frame_bgr is None or frame_bgr.size == 0 or self._landmarker is None:
            return None

        img_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        raw_ms = int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)
        ts_ms = max(raw_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.hand_landmarks:
            return None

        coords = [(lm.x, lm.y, lm.z) for lm in result.hand_landmarks[0]]
        handedness = (
            result.handedness[0][0].category_name
            if result.handedness and result.handedness[0]
            else None
        )

        return HandFrame(
            timestamp_ms=float(ts_ms),
            landmarks=coords,
            handedness=handedness,
        )

    def close(self) -> None:
        """Release the underlying MediaPipe landmarker instance."""
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()