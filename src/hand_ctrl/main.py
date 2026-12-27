from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2

from hand_ctrl.capture import Camera
from hand_ctrl.control import CursorSmoother, MouseController, ROI_Mapper
from hand_ctrl.gesture import (
    INDEX_TIP,
    Landmark,
    MIDDLE_TIP,
    RING_TIP,
    THUMB_TIP,
    PinchState,
    TouchScrollState,
    is_fist,
    normalized_pinch_distance,
)
from hand_ctrl.perception import HandTracker


@dataclass
class ControlConfig:
    """Tuning knobs for relative cursor movement, clutch, drag, and scroll locks."""

    gain_x_factor: float = 3.0
    gain_y_factor: float = 3.2
    accel_k: float = 18.0
    max_accel: float = 2.4
    deadzone: float = 0.0018
    grace_window: int = 2

    fist_on_threshold: int = 4
    fist_off_threshold: int = 6

    pinch_grace_s: float = 0.18
    drag_threshold_px: float = 14.0

    scroll_pinch_lock_s: float = 0.25


@dataclass
class ControllerState:
    """Mutable per-frame state for cursor deltas, fist clutch, and mode guards."""

    was_present: bool = False
    reentry_grace_frames: int = 0
    prev_hand: tuple[float, float] | None = None
    accum_x: float = 0.0
    accum_y: float = 0.0

    fist_on_streak: int = 0
    fist_off_streak: int = 0
    fist_clutch: bool = False

    pinch_lock_until: float = 0.0
    pinch_anchor_pos: tuple[int, int] | None = None

    was_scrolling: bool = False
    scroll_pinch_lock_until: float = 0.0

    def reset_cursor(self) -> None:
        """Clear relative cursor history and sub-pixel accumulators."""
        self.prev_hand = None
        self.accum_x = 0.0
        self.accum_y = 0.0


def _hud_pill(
    frame: Any,
    top: int,
    text: str,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int] = (255, 255, 255),
    width: int = 225,
) -> int:
    cv2.rectangle(frame, (10, top), (10 + width, top + 40), bg, thickness=-1)
    cv2.putText(
        frame,
        text,
        (18, top + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        fg,
        2,
        cv2.LINE_AA,
    )
    return top + 50


def draw_hud(
    display_frame: Any,
    fps: float,
    label: str | None,
    pinch: float | None,
    pinch_active: bool,
    mouse_enabled: bool,
    clutch_active: bool = False,
    scroll_dir: int = 0,
) -> None:
    """Draw status pills (FPS, handedness, pinch, mouse toggle, clutch, scroll)."""
    y = _hud_pill(display_frame, 12, f"FPS: {int(fps)}", (0, 0, 0), (0, 255, 0), width=155)
    if label is not None:
        y = _hud_pill(display_frame, y, label, (0, 0, 0), (0, 255, 0), width=150)
    if pinch is not None:
        bg = (0, 110, 0) if pinch_active else (0, 0, 0)
        y = _hud_pill(display_frame, y, f"Pinch: {pinch:.2f}", bg, (0, 255, 255))
    mouse_bg = (0, 140, 0) if mouse_enabled else (60, 60, 60)
    y = _hud_pill(display_frame, y, f"Mouse: {'ON' if mouse_enabled else 'OFF'}", mouse_bg)
    if clutch_active:
        y = _hud_pill(display_frame, y, "CLUTCH: ON", (0, 120, 180))
    if scroll_dir != 0:
        scroll_label = "Scroll: DOWN" if scroll_dir < 0 else "Scroll: UP"
        _hud_pill(display_frame, y, scroll_label, (30, 0, 180))


def draw_overlay(
    display_frame: Any,
    landmarks: list[Landmark] | None,
    smooth_xy: tuple[float, float],
    roi: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    """Draw detected landmarks, smoothed index dot, and ROI rectangle."""
    h, w = display_frame.shape[:2]
    if landmarks is not None:
        for x, y, _ in landmarks:
            px = min(max(int(x * w), 0), w - 1)
            py = min(max(int(y * h), 0), h - 1)
            cv2.circle(display_frame, (px, py), 4, (0, 255, 0), -1)
        sx = min(max(int(smooth_xy[0] * w), 0), w - 1)
        sy = min(max(int(smooth_xy[1] * h), 0), h - 1)
        cv2.circle(display_frame, (sx, sy), 7, (255, 0, 255), 2)
    cv2.rectangle(display_frame, roi[0], roi[1], (255, 200, 0), 2)


def update_fist_clutch(
    state: ControllerState,
    cfg: ControlConfig,
    has_hand: bool,
    raw_fist: bool,
    mouse: MouseController,
) -> None:
    """Debounce closed-fist clutch state and release any active drag on entry."""
    if not has_hand:
        state.fist_on_streak = state.fist_off_streak = 0
        state.fist_clutch = False
    elif raw_fist:
        state.fist_on_streak += 1
        state.fist_off_streak = 0
        if state.fist_on_streak >= cfg.fist_on_threshold:
            state.fist_clutch = True
    else:
        state.fist_off_streak += 1
        state.fist_on_streak = 0
        if state.fist_off_streak >= cfg.fist_off_threshold:
            state.fist_clutch = False

    if state.fist_clutch:
        state.reset_cursor()
        if mouse.pressed:
            mouse.left_up()


def _toggle_mouse_mode(
    mouse: MouseController,
    pinch_state: PinchState,
    touch_scroll: TouchScrollState,
    state: ControllerState,
    smoother: CursorSmoother,
) -> None:
    if mouse.pressed:
        mouse.left_up()
    pinch_state.reset()
    touch_scroll.reset()
    smoother.reset()
    state.was_scrolling = False
    state.scroll_pinch_lock_until = 0.0
    state.pinch_anchor_pos = None
    state.pinch_lock_until = 0.0
    state.reset_cursor()
    mouse.set_enabled(not mouse.enabled, pinch_active=False)


def _get_screen_size() -> tuple[int, int]:
    windll = getattr(ctypes, "windll", None)
    user32 = getattr(windll, "user32", None) if windll is not None else None
    if user32 is None:
        return (1920, 1080)
    try:
        user32.SetProcessDPIAware()
    except AttributeError:
        pass
    return (int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1)))


def main() -> None:
    """Run the webcam hand-tracking loop for cursor motion, pinch drag, and touch scroll."""
    cfg = ControlConfig()
    state = ControllerState()
    camera: Camera | None = None
    tracker: HandTracker | None = None
    mouse: MouseController | None = None

    screen_w, screen_h = _get_screen_size()
    gain_x = screen_w * cfg.gain_x_factor
    gain_y = screen_h * cfg.gain_y_factor

    model_path = Path("models/hand_landmarker.task")

    try:
        camera = Camera(mirror=False)
        tracker = HandTracker(model_path=model_path)
        ok, first_frame = camera.read()
        if not ok or first_frame is None:
            raise RuntimeError("Failed to read initial frame from camera.")
        frame_h, frame_w = first_frame.shape[:2]

        mapper = ROI_Mapper(frame_w, frame_h, screen_w, screen_h, margin_x=0.15, margin_y=0.15)
        smoother = CursorSmoother(alpha=0.25)
        pinch_state = PinchState()
        touch_scroll = TouchScrollState()
        mouse = MouseController()
        prev_time = time.perf_counter()

        cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Webcam", 640, 360)

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            fps = (1.0 / dt) if dt > 0 else 0.0

            hand_frame = tracker.process_bgr(frame)
            landmarks = hand_frame.landmarks if hand_frame is not None else None
            present = landmarks is not None

            if present != state.was_present:
                state.reentry_grace_frames = cfg.grace_window if present else 0
                state.reset_cursor()
                smoother.reset()
                state.was_present = present

            target_pos: tuple[int, int] | None = None
            pinch: float | None = None
            middle_pinch: float | None = None
            ring_pinch: float | None = None
            label: str | None = None
            smooth_xy = (0.0, 0.0)

            if landmarks is not None:
                pinch = normalized_pinch_distance(landmarks, THUMB_TIP, INDEX_TIP)
                middle_pinch = normalized_pinch_distance(landmarks, THUMB_TIP, MIDDLE_TIP)
                ring_pinch = normalized_pinch_distance(landmarks, THUMB_TIP, RING_TIP)
                label = hand_frame.handedness or "Hand"
                ix, iy, _ = landmarks[INDEX_TIP]
                smooth_xy = smoother.update(ix, iy)

                if state.reentry_grace_frames > 0:
                    state.reentry_grace_frames -= 1
                    state.prev_hand = smooth_xy
                elif not mouse.enabled:
                    state.reset_cursor()
                elif state.prev_hand is None:
                    state.prev_hand = smooth_xy
                else:
                    dx = -(smooth_xy[0] - state.prev_hand[0])
                    dy = smooth_xy[1] - state.prev_hand[1]
                    state.prev_hand = smooth_xy
                    if abs(dx) < cfg.deadzone:
                        dx = 0.0
                    if abs(dy) < cfg.deadzone:
                        dy = 0.0

                    speed = (dx * dx + dy * dy) ** 0.5
                    accel = 1.0 if pinch_state.active else min(cfg.max_accel, 1.0 + cfg.accel_k * speed)
                    state.accum_x += dx * gain_x * accel
                    state.accum_y += dy * gain_y * accel
                    step_x, step_y = int(state.accum_x), int(state.accum_y)
                    if step_x or step_y:
                        state.accum_x -= step_x
                        state.accum_y -= step_y
                        cur_x, cur_y = mouse.get_pos()
                        target_pos = (
                            min(max(cur_x + step_x, 0), screen_w - 1),
                            min(max(cur_y + step_y, 0), screen_h - 1),
                        )

            raw_fist = landmarks is not None and is_fist(landmarks)
            update_fist_clutch(state, cfg, present, raw_fist, mouse)
            if state.fist_clutch:
                target_pos = None

            # Mutual exclusion: block index-pinch clicks/drags during active or imminent thumb scrolling.
            touch_scroll_busy = (
                touch_scroll.active_dir != 0
                or (middle_pinch is not None and middle_pinch <= touch_scroll.enter_threshold)
                or (ring_pinch is not None and ring_pinch <= touch_scroll.enter_threshold)
                or (now < state.scroll_pinch_lock_until)
            )
            allow_pinch = (
                landmarks is not None
                and not raw_fist
                and not state.fist_clutch
                and not touch_scroll_busy
            )
            event = pinch_state.update(pinch if allow_pinch else None)
            if event != "none":
                print(f"Pinch: {event}")

            if event == "press":
                state.pinch_lock_until = now + cfg.pinch_grace_s
                state.pinch_anchor_pos = mouse.get_pos() if mouse.enabled else None
            elif event == "release":
                state.pinch_lock_until = 0.0
                state.pinch_anchor_pos = None
                state.accum_x = state.accum_y = 0.0

            if target_pos is not None and mouse.enabled and pinch_state.active:
                if now < state.pinch_lock_until:
                    target_pos = None
                elif state.pinch_anchor_pos is not None:
                    dist = (
                        (target_pos[0] - state.pinch_anchor_pos[0]) ** 2
                        + (target_pos[1] - state.pinch_anchor_pos[1]) ** 2
                    ) ** 0.5
                    if dist < cfg.drag_threshold_px:
                        target_pos = None

            mouse.apply_pinch_event(event)

            if landmarks is not None and mouse.enabled and not state.fist_clutch and not pinch_state.active:
                scroll_delta = touch_scroll.update(middle_pinch, ring_pinch, now)
                if scroll_delta != 0:
                    direction = -1 if scroll_delta < 0 else 1
                    print(f"SCROLL_TOUCH dir={direction} mid={middle_pinch:.2f} ring={ring_pinch:.2f}")
                    mouse.scroll_wheel(scroll_delta)
                    state.reset_cursor()
            else:
                touch_scroll.reset()

            scroll_active = touch_scroll.active_dir != 0
            if scroll_active and not state.was_scrolling:
                print(f"SCROLL_ENTER dir={touch_scroll.active_dir}")
            elif state.was_scrolling and not scroll_active:
                print("SCROLL_EXIT")
                state.reentry_grace_frames = cfg.grace_window
                state.scroll_pinch_lock_until = now + cfg.scroll_pinch_lock_s
                pinch_state.reset()
                if mouse.pressed:
                    mouse.left_up()
                smoother.reset()
            state.was_scrolling = scroll_active

            if scroll_active:
                target_pos = None

            if target_pos is not None:
                mouse.move_to(*target_pos)

            display_frame = frame.copy()
            draw_overlay(display_frame, landmarks, smooth_xy, mapper.get_frame())
            draw_hud(
                display_frame,
                fps,
                label,
                pinch,
                pinch_state.active,
                mouse.enabled,
                clutch_active=state.fist_clutch,
                scroll_dir=touch_scroll.active_dir,
            )
            cv2.imshow("Webcam", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("m"), ord("M")):
                _toggle_mouse_mode(mouse, pinch_state, touch_scroll, state, smoother)
    finally:
        if mouse:
            mouse.release()
        if camera:
            camera.release()
        cv2.destroyAllWindows()
        if tracker:
            tracker.close()


if __name__ == "__main__":
    main()
    