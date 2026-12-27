from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Any, Literal

_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_WHEEL = 0x0800

PinchEvent = Literal["none", "press", "release"]


@dataclass
class MouseController:
    """Win32 `user32` wrapper for cursor movement, left-button drag, and wheel scrolls."""

    enabled: bool = False
    pressed: bool = False
    _user32: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        windll = getattr(ctypes, "windll", None)
        user32 = getattr(windll, "user32", None) if windll is not None else None
        if user32 is None:
            return

        user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        user32.SetCursorPos.restype = ctypes.c_bool
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.restype = ctypes.c_bool
        user32.mouse_event.argtypes = [
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
        ]
        user32.mouse_event.restype = None
        self._user32 = user32

    def move_to(self, x: int, y: int) -> None:
        """Move the OS cursor to ``(x, y)`` when controller output is enabled."""
        if self._user32 is None or not self.enabled:
            return
        self._user32.SetCursorPos(int(x), int(y))

    def left_down(self) -> None:
        """Press and hold the left mouse button if not already down."""
        if self._user32 is None or not self.enabled or self.pressed:
            return
        self._user32.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0, 0, None)
        self.pressed = True

    def left_up(self) -> None:
        """Release the left mouse button if currently held down."""
        if self._user32 is None or not self.pressed:
            return
        self._user32.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0, 0, None)
        self.pressed = False

    def apply_pinch_event(self, event: PinchEvent | str) -> None:
        """Translate a pinch state-machine transition into a left-button action."""
        if event == "press":
            self.left_down()
        elif event == "release":
            self.left_up()

    def set_enabled(self, enabled: bool, *, pinch_active: bool = False) -> None:
        """Enable or disable OS mouse output, releasing any stuck drag on disable."""
        self.enabled = enabled
        if not enabled:
            self.left_up()
        elif pinch_active:
            self.left_down()

    def release(self) -> None:
        """Release any held button and disable output during shutdown."""
        self.left_up()
        self.enabled = False

    def toggle(self, *, pinch_active: bool = False) -> bool:
        """Flip ``enabled`` state and return the new value."""
        self.set_enabled(not self.enabled, pinch_active=pinch_active)
        return self.enabled

    def get_pos(self) -> tuple[int, int]:
        """Return the current OS cursor position in screen pixels."""
        if self._user32 is None:
            return (0, 0)
        pt = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(pt)):
            return (0, 0)
        return (int(pt.x), int(pt.y))

    def scroll_wheel(self, delta: int) -> None:
        """Emit a vertical mouse wheel event using signed Win32 wheel units."""
        if self._user32 is None or not self.enabled or delta == 0:
            return
        wheel_data = ctypes.c_uint32(ctypes.c_int32(int(delta)).value).value
        self._user32.mouse_event(_MOUSEEVENTF_WHEEL, 0, 0, wheel_data, None)