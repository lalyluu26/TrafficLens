"""Vehicle Motion Module (MVR, section "Vehicle motion module"): straight / left / right / stop from the box centres.

A line is fitted to the first and to the last part of the trajectory; the angle between the two directions decides the
turn. x and y are fitted against time, so a vertical track is no special case. Angles are counter-clockwise as seen on
the screen (positive = left turn), which also holds on the road: a camera above the ground does not mirror the scene.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

STRAIGHT, LEFT, RIGHT, STOP = "straight", "left", "right", "stop"
TURNS = (STRAIGHT, LEFT, RIGHT, STOP)
# MVR: "if the angle falls between -10 and 5 degrees, the vehicle is classified as moving straight". Used in ../training.
STRAIGHT_RANGE = (-10.0, 5.0)
# Used on our cameras: on the straight roads of UA-DETRAC (ground-truth tracks at 4 frames/s) the range of the paper calls
# 13 of 39 vehicles turning, ±25° one of 39 (../tools/check_turns.py, backend/data/eval/dualbranch/turns.json). How many
# real turns ±25° misses has not been measured.
ROAD_STRAIGHT_RANGE = (-25.0, 25.0)
SEGMENT_SECONDS = 2.0  # first / last part; MLVR, which MVR builds on, uses 20 frames of 10 frames/s videos
MIN_POINTS = 3
MIN_SHIFT = 0.5  # a segment shorter than this many object sizes has no reliable direction
MIN_FIT = 0.9  # R² of the fitted lines; below it the track jumps between objects and the angle means nothing
JUMP = 0.75  # object sizes between an observation and the line through its two neighbours


def jumps(t: np.ndarray, xy: np.ndarray, size: np.ndarray | float, track: np.ndarray | None = None) -> np.ndarray:
    """Mask of single observations that lie on another object: at 2–4 frames/s the tracker sometimes swaps two neighbours
    for one frame. ``track`` separates several tracks that are stored one after the other."""
    n = len(t)
    out = np.zeros(n, dtype=bool)
    if n < 3:
        return out
    before, after = xy[:-2], xy[2:]
    w = ((t[1:-1] - t[:-2]) / np.maximum(t[2:] - t[:-2], 1e-9))[:, None]
    off = np.linalg.norm(xy[1:-1] - before * (1 - w) - after * w, axis=1)
    out[1:-1] = (off > JUMP * np.broadcast_to(size, n)[1:-1]) & (off > np.linalg.norm(after - before, axis=1))
    if track is not None:
        out[1:-1] &= track[:-2] == track[2:]
    if out.any():  # "A B A B": each of them is off its neighbours, only every second one is removed
        first = np.flatnonzero(out & ~np.concatenate([[False], out[:-1]]))
        row = np.flatnonzero(out)
        out[row[(row - first[np.searchsorted(first, row, "right") - 1]) % 2 == 1]] = False
    return out


def _segment(t: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Displacement over the segment according to the fitted line, and the R² of the fit."""
    dt, d = t - t.mean(), xy - xy.mean(axis=0)
    slope = (dt[:, None] * d).sum(axis=0) / float((dt**2).sum())
    left = d - dt[:, None] * slope
    return slope * float(t[-1] - t[0]), 1.0 - float((left**2).sum()) / max(float((d**2).sum()), 1e-9)


def turn_angle(t: Sequence[float], xy: Sequence[Sequence[float]], size: float, seconds: float = SEGMENT_SECONDS) -> float | None:
    """Angle in degrees from the start direction to the end direction; None when the track is too short, too still or
    too irregular.

    ``t`` in seconds, ``xy`` box centres in pixels, ``size`` typical object size in pixels (√ of the box area)."""
    times, points = np.asarray(t, dtype=float), np.asarray(xy, dtype=float).reshape(-1, 2)
    kept = ~jumps(times, points, size)
    times, points = times[kept], points[kept]
    n = len(times)
    if n < 2 * MIN_POINTS:
        return None
    half = n // 2  # the two parts never overlap
    first = min(half, max(MIN_POINTS, int(np.searchsorted(times, times[0] + seconds, side="right"))))
    last = min(half, max(MIN_POINTS, n - int(np.searchsorted(times, times[-1] - seconds, side="left"))))
    (start, fit_start), (end, fit_end) = _segment(times[:first], points[:first]), _segment(times[-last:], points[-last:])
    if min(np.hypot(*start), np.hypot(*end)) < MIN_SHIFT * max(size, 1.0) or min(fit_start, fit_end) < MIN_FIT:
        return None
    cross = start[0] * end[1] - start[1] * end[0]  # the image y axis points down: > 0 is clockwise
    return math.degrees(math.atan2(-cross, float(start @ end)))


def turn_of(angle: float | None, motion: str | None, straight: tuple[float, float] = ROAD_STRAIGHT_RANGE) -> str | None:
    """``motion`` is the state computed by the original aggregator (moving / stopped / stop_go)."""
    if motion == "stopped":
        return STOP
    if angle is None:
        return None
    if angle <= straight[0]:
        return RIGHT
    return LEFT if angle >= straight[1] else STRAIGHT
