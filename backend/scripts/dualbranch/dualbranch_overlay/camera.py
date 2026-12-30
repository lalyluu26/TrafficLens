"""Movement of the camera itself (somebody holds it, or it pans), measured on the background.

On a panning image a truck that comes closer may drift up and sideways, so its direction cannot be read from its boxes
alone. Corner points outside the detected objects are followed from frame to frame, and the similarity transform (shift,
rotation, zoom) that most of them share is the movement of the camera.

A position is a row ``[segment, a, b, x, y]``: within one segment the point p of the segment's first frame is seen at
``[[a, −b], [b, a]]·p + [x, y]``. When the movement could not be measured (a cut, a fast swing) a new segment starts, and
directions are never read across its border.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

SIDE = 480  # longer side of the image on which the movement is measured
MIN_POINTS = 15
MIN_AGREEING = 0.3  # share of the points that follow the common movement; correct pans of real videos: 0.33–0.9
MIN_CELLS = 4  # of 4 × 3 parts of the image must agree before a still camera counts as moving: not just one object
MAX_ZOOM = 0.1  # between two frames; more is a wrong match
STILL = 0.004  # of the image width: a smaller step is a camera that stands still
MOVED = 0.01  # of the image width within WINDOW_MS. Fixed cameras: below 0.006
WINDOW_MS = 2000
IDENTITY = (1.0, 0.0, 0.0, 0.0)


def _compose(later: Sequence[float], earlier: Sequence[float]) -> tuple[float, float, float, float]:
    a, b, x, y = later
    c, d, u, v = earlier
    return a * c - b * d, a * d + b * c, a * u - b * v + x, b * u + a * v + y


class CameraMotion:
    """State of one run. It lives on the tracker, so it is pickled into the checkpoint of the run with it."""

    def __init__(self) -> None:
        self.segment, self.position, self.moving = 0, IDENTITY, False
        self.previous: np.ndarray | None = None  # small grey image
        self.boxes: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:  # 130 kB → about 20 kB
        state = dict(self.__dict__)
        if self.previous is not None:
            state["previous"] = cv2.imencode(".jpg", self.previous, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if state["previous"] is not None:
            self.previous = cv2.imdecode(np.frombuffer(state["previous"], np.uint8), cv2.IMREAD_GRAYSCALE)

    def step(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[float]:
        """The next frame and its detections → its position."""
        k = min(1.0, SIDE / max(image.shape[:2]))
        grey = cv2.cvtColor(cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.previous is not None and self.previous.shape == grey.shape:
            found = _shared_movement(self.previous, grey, self.boxes, 1 if self.moving else MIN_CELLS)
            if found is None and not self.moving:  # a dark or empty street: a camera that stood still is still standing
                found = IDENTITY
            if found is None or found == "wrong":
                self.segment, self.position, self.moving = self.segment + 1, IDENTITY, True
            else:
                a, b, x, y = found
                step = (a, b, x / k, y / k)
                h, w = image.shape[:2]
                self.moving = float(np.hypot(*(_apply(step, w / 2, h / 2) - (w / 2, h / 2)))) > STILL * w
                self.position = _compose(step, self.position)
        elif self.previous is not None:
            self.segment, self.position = self.segment + 1, IDENTITY
        self.previous, self.boxes = grey, np.asarray(boxes, dtype=float).reshape(-1, 4) * k
        return [float(self.segment), *(float(v) for v in self.position)]


def _apply(m: Sequence[float], x: float, y: float) -> np.ndarray:
    return np.array([m[0] * x - m[1] * y + m[2], m[1] * x + m[0] * y + m[3]])


def _shared_movement(previous: np.ndarray, current: np.ndarray, boxes: np.ndarray, min_cells: int):
    """(a, b, x, y); None: too few points to say anything; "wrong": the points do not agree."""
    mask = np.full(previous.shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes.astype(int):
        dx, dy = 3 + (x2 - x1) // 10, 3 + (y2 - y1) // 10
        mask[max(0, y1 - dy) : y2 + dy, max(0, x1 - dx) : x2 + dx] = 0
    points = cv2.goodFeaturesToTrack(previous, 400, 0.01, 6, mask=mask)
    if points is None or len(points) < MIN_POINTS or _cells(points, previous.shape) < min_cells:
        return None
    options = {"winSize": (21, 21), "maxLevel": 4}
    there, ok1, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(current, previous, there, None, **options)
    ok = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 1)
    if ok.sum() < MIN_POINTS:  # there was enough to follow, and it is gone: a cut
        return "wrong" if len(points) >= 4 * MIN_POINTS else None
    matrix, inliers = cv2.estimateAffinePartial2D(points[ok], there[ok], ransacReprojThreshold=1.5)
    if matrix is None or inliers.mean() < MIN_AGREEING or abs(np.hypot(matrix[0, 0], matrix[1, 0]) - 1) > MAX_ZOOM:
        return "wrong"
    if _cells(points[ok][inliers.ravel() == 1], previous.shape) < min_cells:
        return None
    return float(matrix[0, 0]), float(matrix[1, 0]), float(matrix[0, 2]), float(matrix[1, 2])


def _cells(points: np.ndarray, shape: tuple[int, ...]) -> int:
    x, y = points.reshape(-1, 2).T
    return len(np.unique((x * 4 // shape[1]).astype(int) * 3 + (y * 3 // shape[0]).astype(int)))


# --------------------------------------------------------------------------------------- positions of a whole track
def to_first_frame(points: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """(n, 2) points seen at (n, 5) positions → where they are in the first frame of their segment."""
    a, b, x, y = positions[:, 1:].T
    px, py = points[:, 0] - x, points[:, 1] - y
    return np.stack([a * px + b * py, -b * px + a * py], axis=1) / (a**2 + b**2)[:, None]


def from_first_frame(vectors: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Displacements in the first frame of a segment → as seen at the positions."""
    a, b = positions[:, 1:3].T
    return np.stack([a * vectors[:, 0] - b * vectors[:, 1], b * vectors[:, 0] + a * vectors[:, 1]], axis=1)


def of_track(t: np.ndarray, positions: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """Positions relative to the first frame of the track in each segment; None when the camera stood still meanwhile."""
    out = np.array(positions, dtype=float).reshape(-1, 5)
    for segment in np.unique(out[:, 0]):
        rows = np.flatnonzero(out[:, 0] == segment)
        a, b, x, y = out[rows[0], 1:]
        s = a * a + b * b
        inverse = (a / s, -b / s, -(a * x + b * y) / s, (b * x - a * y) / s)
        for r in rows:
            out[r, 1:] = _compose(out[r, 1:], inverse)
    if out[0, 0] == out[-1, 0]:
        centre = np.stack([out[:, 1] * width / 2 - out[:, 2] * height / 2 + out[:, 3], out[:, 2] * width / 2 + out[:, 1] * height / 2 + out[:, 4]], axis=1)
        late = np.searchsorted(t, t + WINDOW_MS, "right") - 1
        if np.linalg.norm(centre[late] - centre, axis=1).max() < MOVED * width:
            return None
    out[:, 0] -= out[0, 0]
    return out
