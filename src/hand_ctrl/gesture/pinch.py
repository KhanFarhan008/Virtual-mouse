from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Literal

PinchEvent = Literal["none", "press", "release"]


@dataclass
class PinchState:
    """Debounced hysteresis state machine for index-thumb pinch press/release."""

    enter_threshold: float = 0.23
    exit_threshold: float = 0.28
    press_frames: int = 2
    release_frames: int = 2
    active: bool = False
    _press_streak: int = field(default=0, init=False, repr=False)
    _release_streak: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 <= self.enter_threshold < self.exit_threshold):
            raise ValueError(
                "enter_threshold must be >= 0.0 and strictly less than exit_threshold"
            )
        if self.press_frames < 1 or self.release_frames < 1:
            raise ValueError("press_frames and release_frames must be >= 1")

    def reset(self) -> None:
        """Clear active pinch state and debouncing streaks."""
        self.active = False
        self._press_streak = 0
        self._release_streak = 0

    def update(self, distance: float | None) -> PinchEvent:
        """Advance state machine for one normalized pinch distance sample."""
        if distance is None or math.isnan(distance) or distance < 0.0:
            self._press_streak = 0
            if self.active:
                self._release_streak += 1
                if self._release_streak >= self.release_frames:
                    self.active = False
                    self._release_streak = 0
                    return "release"
            else:
                self._release_streak = 0
            return "none"

        if not self.active:
            self._release_streak = 0
            if distance <= self.enter_threshold:
                self._press_streak += 1
                if self._press_streak >= self.press_frames:
                    self.active = True
                    self._press_streak = 0
                    return "press"
            else:
                self._press_streak = 0
            return "none"

        self._press_streak = 0
        if distance >= self.exit_threshold:
            self._release_streak += 1
            if self._release_streak >= self.release_frames:
                self.active = False
                self._release_streak = 0
                return "release"
        else:
            self._release_streak = 0
        return "none"


@dataclass
class TouchScrollState:
    """Debounced thumb-touch scroll detector (-1 = down/middle, +1 = up/ring)."""

    enter_threshold: float = 0.22
    exit_threshold: float = 0.30
    press_frames: int = 2
    cooldown_s: float = 0.25
    step_notches: int = 2
    wheel_delta: int = 120

    active_dir: int = 0
    _down_streak: int = field(default=0, init=False, repr=False)
    _up_streak: int = field(default=0, init=False, repr=False)
    _last_fire_t: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 <= self.enter_threshold <= self.exit_threshold):
            raise ValueError(
                "enter_threshold must be >= 0.0 and <= exit_threshold"
            )
        if self.press_frames < 1:
            raise ValueError("press_frames must be >= 1")
        if self.cooldown_s < 0.0:
            raise ValueError("cooldown_s must be non-negative")
        if self.step_notches < 1:
            raise ValueError("step_notches must be >= 1")

    def reset(self) -> None:
        """Clear latched scroll direction and consecutive press streaks."""
        self.active_dir = 0
        self._down_streak = 0
        self._up_streak = 0

    def update(
        self,
        middle_dist: float | None,
        ring_dist: float | None,
        now: float | None = None,
    ) -> int:
        """Return a signed Win32 wheel delta to emit this frame, or 0 if idle."""
        if now is None:
            now = time.perf_counter()

        if (
            middle_dist is None
            or ring_dist is None
            or math.isnan(middle_dist)
            or math.isnan(ring_dist)
            or middle_dist < 0.0
            or ring_dist < 0.0
        ):
            self.reset()
            return 0

        if self.active_dir == -1 and middle_dist > self.exit_threshold:
            self.active_dir = 0
            self._down_streak = 0
        elif self.active_dir == 1 and ring_dist > self.exit_threshold:
            self.active_dir = 0
            self._up_streak = 0

        down_cand = middle_dist <= self.enter_threshold
        up_cand = ring_dist <= self.enter_threshold
        if down_cand and up_cand:
            if middle_dist <= ring_dist:
                up_cand = False
            else:
                down_cand = False

        self._down_streak = self._down_streak + 1 if down_cand else 0
        self._up_streak = self._up_streak + 1 if up_cand else 0

        new_dir = 0
        if self.active_dir == 0:
            if self._down_streak >= self.press_frames:
                self.active_dir = -1
                new_dir = -1
            elif self._up_streak >= self.press_frames:
                self.active_dir = 1
                new_dir = 1

        if new_dir != 0 and (now - self._last_fire_t) >= self.cooldown_s:
            self._last_fire_t = now
            return new_dir * self.step_notches * self.wheel_delta

        return 0