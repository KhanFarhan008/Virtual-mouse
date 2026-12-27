from __future__ import annotations

import cv2
import numpy as np


class Camera:
    """Thin wrapper around cv2.VideoCapture with optional mirroring and context support."""

    def __init__(
        self,
        index: int = 0,
        width: int | None = None,
        height: int | None = None,
        mirror: bool = True,
        backend: int | None = None,
    ) -> None:
        if index < 0:
            raise ValueError(f"Camera index must be non-negative, got {index}")

        self.mirror = mirror
        cap = (
            cv2.VideoCapture(index, backend)
            if backend is not None
            else cv2.VideoCapture(index)
        )
        self.webcam: cv2.VideoCapture | None = cap

        if cap is None or not cap.isOpened():
            self.release()
            raise RuntimeError(f"Failed to open camera at index {index}")

        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    @property
    def is_opened(self) -> bool:
        return self.webcam is not None and self.webcam.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.is_opened or self.webcam is None:
            return (False, None)

        ret, frame = self.webcam.read()
        if not ret or frame is None:
            return (False, None)

        if self.mirror:
            return (True, cv2.flip(frame, 1))
        return (True, frame)

    def release(self) -> None:
        if self.webcam is not None:
            self.webcam.release()
            self.webcam = None

    def __enter__(self) -> Camera:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()