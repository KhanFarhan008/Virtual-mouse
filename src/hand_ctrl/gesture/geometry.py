from __future__ import annotations

from collections.abc import Sequence
import math

Landmark = tuple[float, float, float]

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

_FINGER_TIP_PIP_PAIRS: tuple[tuple[int, int], ...] = (
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
)


def _distance_xy(a: Landmark, b: Landmark) -> float:
    """Euclidean distance between two landmarks in normalized (x, y) space."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _require_landmarks(landmarks: Sequence[Landmark], min_index: int) -> None:
    if min_index < 0:
        raise ValueError("Landmark index must be non-negative")
    if len(landmarks) <= min_index:
        raise ValueError(f"Expected at least {min_index + 1} landmarks, got {len(landmarks)}")


def palm_scale(landmarks: Sequence[Landmark], eps: float = 1e-6) -> float:
    """Return wrist-to-middle-MCP distance as a scale-invariant hand size."""
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    _require_landmarks(landmarks, MIDDLE_MCP)
    scale = _distance_xy(landmarks[WRIST], landmarks[MIDDLE_MCP])
    return max(scale, eps)


def normalized_pinch_distance(
    landmarks: Sequence[Landmark],
    tip_a: int = THUMB_TIP,
    tip_b: int = INDEX_TIP,
    eps: float = 1e-6,
) -> float:
    """Return Euclidean distance between two landmarks divided by palm_scale."""
    _require_landmarks(landmarks, max(WRIST, MIDDLE_MCP, tip_a, tip_b))
    scale = palm_scale(landmarks, eps=eps)
    dist = _distance_xy(landmarks[tip_a], landmarks[tip_b])
    return dist / scale


def is_fist(landmarks: Sequence[Landmark], curl_ratio: float = 0.85) -> bool:
    """Return True when index, middle, ring, and pinky are curled toward the wrist."""
    max_idx = max(WRIST, *(idx for pair in _FINGER_TIP_PIP_PAIRS for idx in pair))
    _require_landmarks(landmarks, max_idx)

    wrist = landmarks[WRIST]
    curled = 0
    for tip_idx, pip_idx in _FINGER_TIP_PIP_PAIRS:
        if _distance_xy(landmarks[tip_idx], wrist) < _distance_xy(landmarks[pip_idx], wrist) * curl_ratio:
            curled += 1

    return curled == 4


__all__ = [
    "INDEX_MCP",
    "INDEX_PIP",
    "INDEX_TIP",
    "Landmark",
    "MIDDLE_MCP",
    "MIDDLE_PIP",
    "MIDDLE_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_TIP",
    "RING_MCP",
    "RING_PIP",
    "RING_TIP",
    "THUMB_TIP",
    "WRIST",
    "is_fist",
    "normalized_pinch_distance",
    "palm_scale",
]