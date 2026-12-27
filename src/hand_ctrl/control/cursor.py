from __future__ import annotations

from dataclasses import dataclass


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` to the inclusive ``[low, high]`` range."""
    if value < low:
        return low
    if value > high:
        return high
    return value


@dataclass
class CursorSmoother:
    """Exponential moving-average filter for normalized landmark coordinates."""

    alpha: float = 0.25
    x: float | None = None
    y: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("alpha must be in (0.0, 1.0]")

    def reset(self) -> None:
        """Clear filter history so the next sample seeds directly."""
        self.x = None
        self.y = None

    def update(self, target_x: float, target_y: float) -> tuple[float, float]:
        """Blend a new normalized coordinate into the smoothed position."""
        if self.x is None or self.y is None:
            self.x, self.y = target_x, target_y
        else:
            blend = 1.0 - self.alpha
            self.x = self.alpha * target_x + blend * self.x
            self.y = self.alpha * target_y + blend * self.y
        return self.x, self.y


class RoiMapper:
    """Maps normalized webcam ROI coordinates to clamped screen pixel coordinates."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        screen_width: int,
        screen_height: int,
        margin_x: float = 0.15,
        margin_y: float = 0.15,
    ) -> None:
        if not (0.0 <= margin_x < 0.5) or not (0.0 <= margin_y < 0.5):
            raise ValueError("margins must be in [0.0, 0.5)")
        if min(frame_width, frame_height, screen_width, screen_height) <= 0:
            raise ValueError("frame and screen dimensions must be positive")

        self.x_min = margin_x
        self.x_max = 1.0 - margin_x
        self.y_min = margin_y
        self.y_max = 1.0 - margin_y

        self.frame_width = frame_width
        self.frame_height = frame_height
        self.screen_width = screen_width
        self.screen_height = screen_height

    def to_screen(self, norm_x: float, norm_y: float) -> tuple[int, int]:
        """Convert normalized camera coordinates into clamped screen pixels."""
        roi_x = _clamp((norm_x - self.x_min) / (self.x_max - self.x_min), 0.0, 1.0)
        roi_y = _clamp((norm_y - self.y_min) / (self.y_max - self.y_min), 0.0, 1.0)

        screen_x = int(_clamp(roi_x * self.screen_width, 0.0, float(self.screen_width - 1)))
        screen_y = int(_clamp(roi_y * self.screen_height, 0.0, float(self.screen_height - 1)))
        return screen_x, screen_y

    def get_frame(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return top-left and bottom-right ROI corners in frame pixel coordinates."""
        point1 = (int(self.x_min * self.frame_width), int(self.y_min * self.frame_height))
        point2 = (int(self.x_max * self.frame_width), int(self.y_max * self.frame_height))
        return point1, point2


# Backward-compatible alias for older imports.
ROI_Mapper = RoiMapper