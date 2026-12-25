"""Spatial-temporal pair reranker (Luồng 3): which subject and which anchor stand in the asked relation, and when.

A pair (m, c) is valid when both tracks belong to the same run (one video of one camera, so the same ``camera_id``),
|t_m − t_c| ≤ Δt and the two boxes satisfy the relation at that moment. Its score is
``S(m, c) = w1·Sim_sub + w2·Sim_anc + w3·Attr_soft + w4·Spatial_score``.

Distances are measured on the image, in object sizes, between the parts of the boxes that stand on the road. The
direction in which the anchor drives is the axis: "cạnh" means that the two overlap along it, "trước / sau" that one has
passed the other. Two objects that were seen in the same frames are
judged on those frames only; Δt bridges frames in which one of them was not detected, and the anchor's box is then moved
along its own speed to the time of the subject. The numbers in this file are design choices of this project, looked at on
real videos (../README.md); no paper gives them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

from .camera import from_first_frame, to_first_frame
from .matching import match_control
from .motion import jumps

BESIDE, NEAR, FRONT, BEHIND = "cạnh", "gần", "trước", "sau"
RELATIONS = (BESIDE, NEAR, FRONT, BEHIND)

HEADING_REACH_MS = 1000  # the direction at time t is the displacement from t−1 s to t+1 s
HEADING_SHIFT = 0.3  # … if it is at least this many object sizes (detector jitter is well below)
HEADING_POINTS = 3  # … and the track has at least this many observations: two are often a jump between two objects
# While the camera moves, the direction comes from the positions without its movement (camera.py). Under a low camera a
# vehicle that comes straight closer hardly moves on the image, but its box grows: when width and height both change by
# GROWTH (natural logarithm) within the same two seconds, that decides between towards and away from the camera.
GROWTH = 0.15
GROWTH_NOISE = 0.05  # first growing, then shrinking by more than this: an occlusion or another object
EDGE = 3.0  # pixels: closer to the edge of the image, that side of the box is cut off
SAME_FRAME_MS = 60
# YOLO sometimes gives one object two boxes: that is not a pair. Two boxes of one kind may differ more, because one of
# them often holds the motorbike and the other the motorbike with its rider.
SAME_OBJECT_IOU, SAME_KIND_IOU = 0.6, 0.4
KIND = {"motorcycle": 2, "bicycle": 2, "person": 1}  # everything else has four wheels
_KEY = 10**10  # separates the tracks in one sorted array of "track index · _KEY + time in ms"
_MAX_ROWS = 400_000  # rows of (subject observation, anchor observation) evaluated at once
# Typical height in metres: two boxes whose heights disagree with it by a large factor are at different depths.
HEIGHT = {"car": 1.5, "truck": 2.6, "bus": 3.0, "other": 2.0, "motorcycle": 1.3, "bicycle": 1.3, "person": 1.65}
# Share of the box height, from the bottom, that lies on the road, for a camera looking down by about 25°:
# length·sin / (length·sin + height·cos).
FOOTPRINT = {"motorcycle": 0.35, "bicycle": 0.35, "person": 0.15}
VEHICLE_FOOTPRINT = 0.5


@dataclass(frozen=True)
class SpatialRule:
    max_dt_ms: int = 1500
    # largest gap between the two footprints, in mean object sizes
    limits: dict[str, float] = field(default_factory=lambda: {BESIDE: 0.8, NEAR: 2.5, FRONT: 2.5, BEHIND: 2.5})
    min_alignment: float = 0.25  # see _alignment
    max_depth_ratio: float = 2.5


@dataclass(frozen=True)
class Weights:
    subject: float = 0.3
    anchor: float = 0.2
    attributes: float = 0.2
    spatial: float = 0.3

    def score(self, subject: float | None, anchor: float | None, attributes: float, spatial: float) -> float:
        """Weighted mean; a similarity that is not available (None) leaves the sum together with its weight."""
        terms = [(w, x) for w, x in ((self.subject, subject), (self.anchor, anchor), (self.attributes, attributes), (self.spatial, spatial))
                 if x is not None]
        return sum(w * x for w, x in terms) / max(sum(w for w, _ in terms), 1e-9)


@dataclass
class Trajectory:
    track_id: str
    run_id: str
    vehicle_type: str
    t: np.ndarray  # (n,) int64 ms since the start of the run, increasing
    box: np.ndarray  # (n, 4) x1 y1 x2 y2 in pixels
    frame: tuple[float, float] = (np.inf, np.inf)  # width and height of the image
    camera: np.ndarray | None = None  # (n, 5) camera.py; None: it stood still


@dataclass
class Candidate:
    trajectory: Trajectory
    similarity: float | None  # 0–1; None when the text could not be embedded
    attributes: float  # 0–1, soft agreement with the asked attributes
    exact: bool = True  # type and colour match exactly (MVR Algorithm 2, stage 1)


@dataclass(frozen=True)
class Moment:
    """The evidence: the best moment of a pair."""

    subject_ms: int
    anchor_ms: int
    subject_box: tuple[float, float, float, float]
    anchor_box: tuple[float, float, float, float]  # as detected at anchor_ms
    gap: float  # in object sizes
    direction_known: bool  # False: nobody moves, "trước / sau" are read as closer to / farther from the camera
    held_frames: int  # frames in which the relation holds …
    shared_frames: int  # … out of those that show both objects


@dataclass(frozen=True)
class Pair:
    subject: Candidate
    anchor: Candidate
    score: float
    spatial: float
    moment: Moment

    @property
    def exact(self) -> bool:
        return self.subject.exact and self.anchor.exact

    @property
    def attributes(self) -> float:
        return (self.subject.attributes + self.anchor.attributes) / 2


class _Observations:
    """All trajectories of one role in flat arrays, without the observations that lie on another object."""

    def __init__(self, trajectories: Sequence[Trajectory]) -> None:
        self.track = np.repeat(np.arange(len(trajectories)), [len(x.t) for x in trajectories])
        self.t = np.concatenate([x.t for x in trajectories]).astype(np.int64)
        self.box = np.concatenate([x.box for x in trajectories]).astype(float)
        corner, extent = self.box[:, :2], self.box[:, 2:] - self.box[:, :2]
        kept = ~jumps(self.t, corner + extent / 2, np.sqrt(np.maximum(extent.prod(axis=1), 1.0)), self.track)
        still = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
        self.camera = np.concatenate([np.tile(still, (len(x.t), 1)) if x.camera is None else x.camera for x in trajectories])[kept]
        self.track, self.t, self.box = self.track[kept], self.t[kept], self.box[kept]
        self.panned = np.array([x.camera is not None for x in trajectories])[self.track]
        frame = np.array([x.frame for x in trajectories], dtype=float)[self.track]
        self.cut = (self.box[:, :2] <= EDGE) | (self.box[:, 2:] >= frame - EDGE)  # (n, 2): width, height
        lengths = np.bincount(self.track, minlength=len(trajectories))  # ≥ 1: the ends of a track are never removed
        self.end = np.cumsum(lengths)
        self.start = self.end - lengths
        self.key = self.track * _KEY + self.t
        self.first, self.last = self.t[self.start], self.t[self.end - 1]
        self.width = np.maximum(self.box[:, 2] - self.box[:, 0], 1.0)
        height = np.maximum(self.box[:, 3] - self.box[:, 1], 1.0)
        self.size = np.sqrt(self.width * height)
        types = [x.vehicle_type for x in trajectories]
        self.kind = np.array([KIND.get(v, 4) for v in types])[self.track]
        self.depth = np.array([HEIGHT.get(v, 1.6) for v in types])[self.track] / height
        self.foot = np.array([FOOTPRINT.get(v, VEHICLE_FOOTPRINT) for v in types])[self.track] * height
        self.ground = np.stack([(self.box[:, 0] + self.box[:, 2]) / 2, self.box[:, 3] - self.foot / 2], axis=1)
        self._motion()

    def _at(self, t: np.ndarray, values: np.ndarray) -> np.ndarray:
        """``values`` of the same tracks at other times, by linear interpolation."""
        key = self.track * _KEY + t
        right = np.clip(np.searchsorted(self.key, key, "left"), self.start[self.track], self.end[self.track] - 1)
        left = np.maximum(right - 1, self.start[self.track])
        span = np.maximum(self.t[right] - self.t[left], 1)
        w = np.clip((t - self.t[left]) / span, 0.0, 1.0)[:, None]
        return values[left] * (1 - w) + values[right] * w

    def _without_camera(self, lo: np.ndarray, hi: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """The displacement of every observation as if the camera had not moved between lo and hi."""
        part = np.cumsum(np.concatenate([[True], (np.diff(self.track) != 0) | (np.diff(self.camera[:, 0]) != 0)])) - 1
        first = np.flatnonzero(np.concatenate([[True], np.diff(part) != 0]))
        last = np.concatenate([first[1:], [len(part)]]) - 1
        lo, hi = np.maximum(lo, self.t[first][part]), np.minimum(hi, self.t[last][part])  # not across a segment border
        ground = to_first_frame(self.ground, self.camera)
        steady = from_first_frame(self._at(hi, ground) - self._at(lo, ground), self.camera)

        zoom = np.log(np.hypot(self.camera[:, 1], self.camera[:, 2]))
        sides = np.log(np.stack([self.width, np.maximum(self.box[:, 3] - self.box[:, 1], 1.0)], axis=1)) - zoom[:, None]
        before, after = sides - self._at(lo, sides), self._at(hi, sides) - sides
        cut = self.cut | (self._at(lo, self.cut.astype(float)) > 0) | (self._at(hi, self.cut.astype(float)) > 0)
        # A side that is cut off says nothing, unless it grows all the same.
        closer = (np.minimum(before, after) >= -GROWTH_NOISE) & (before + after >= GROWTH)
        away = (np.maximum(before, after) <= GROWTH_NOISE) & (before + after <= -GROWTH) & ~cut
        depth = np.where((closer | cut).all(axis=1) & closer.any(axis=1), 1.0, np.where(away.all(axis=1), -1.0, 0.0))
        by_size = (depth != 0) & ((depth * steady[:, 1] < 0) | (np.hypot(*steady.T) < HEADING_SHIFT * self.size))
        steady[by_size] = np.stack([np.zeros(by_size.sum()), depth[by_size] * self.size[by_size]], axis=1)
        return np.where(self.panned[:, None], steady, shift)

    def _motion(self) -> None:
        """Speed (pixels per ms) and unit direction of travel. While an object stands still it keeps the direction it had
        at the nearest moment in motion; NaN for an object that never moves."""
        lo = np.maximum(self.t - HEADING_REACH_MS, self.first[self.track])
        hi = np.minimum(self.t + HEADING_REACH_MS, self.last[self.track])
        shift = self._at(hi, self.ground) - self._at(lo, self.ground)
        few = (self.end - self.start)[self.track] < HEADING_POINTS
        shift[few] = 0.0
        self.speed = shift / np.maximum(hi - lo, 1)[:, None]  # on the image, with the movement of the camera
        if self.panned.any():
            shift = self._without_camera(lo, hi, shift)
            shift[few] = 0.0
        length = np.hypot(shift[:, 0], shift[:, 1])
        self.heading = np.full((len(self.t), 2), np.nan)
        moving = np.flatnonzero(length >= HEADING_SHIFT * self.size)
        if not len(moving):
            return
        right = np.minimum(np.searchsorted(self.key[moving], self.key, "left"), len(moving) - 1)
        left = np.maximum(right - 1, 0)
        gap = np.where(self.track[moving[[left, right]]] == self.track, np.abs(self.t[moving[[left, right]]] - self.t), _KEY)
        nearest = np.where(gap[0] <= gap[1], moving[left], moving[right])
        known = gap.min(axis=0) < _KEY
        self.heading[known] = (shift[nearest] / length[nearest, None])[known]


def _alignment(relation: str, along: np.ndarray, across: np.ndarray) -> np.ndarray:
    """How well a displacement fits the relation, 0–1. ``along`` (> 0: the subject is ahead) and ``across`` the axis are in
    units of the half extents of the two footprints together: at 1 they just stop overlapping. The next lane is at
    about 1–1.5 across."""
    if relation == NEAR:
        return np.ones_like(along)
    if relation == BESIDE:
        return np.clip(1.5 - np.abs(along), 0.0, 1.0) * np.clip(across / 0.5, 0.0, 1.0)
    lead = along if relation == FRONT else -along
    return np.clip((lead - 0.5) / 0.75, 0.0, 1.0) * np.clip((2.5 - across) / 2.0, 0.0, 1.0)


def _evaluate(relation: str, rule: SpatialRule, s: _Observations, a: _Observations, i: np.ndarray, j: np.ndarray, dt: np.ndarray):
    """Spatial score, validity, gap and "direction known" of the observation pairs (s[i], a[j]); dt = t_anchor − t_subject."""
    move = -a.speed[j] * np.where(np.abs(dt) > SAME_FRAME_MS, dt, 0)[:, None]  # the anchor at the time of the subject
    bs, ba = s.box[i], a.box[j] + np.concatenate([move, move], axis=1)
    fs, fa = s.foot[i], a.foot[j]
    gx = np.maximum(0.0, np.maximum(bs[:, 0], ba[:, 0]) - np.minimum(bs[:, 2], ba[:, 2]))
    gy = np.maximum(0.0, np.maximum(bs[:, 3] - fs, ba[:, 3] - fa) - np.minimum(bs[:, 3], ba[:, 3]))
    gap = np.hypot(gx, gy) / ((s.size[i] + a.size[j]) / 2)
    ratio = s.depth[i] / a.depth[j]
    ratio = np.maximum(ratio, 1.0 / ratio)
    inter = (np.clip(np.minimum(bs[:, 2], ba[:, 2]) - np.maximum(bs[:, 0], ba[:, 0]), 0, None)
             * np.clip(np.minimum(bs[:, 3], ba[:, 3]) - np.maximum(bs[:, 1], ba[:, 1]), 0, None))
    same = inter >= np.where(s.kind[i] == a.kind[j], SAME_KIND_IOU, SAME_OBJECT_IOU) * (s.size[i] ** 2 + a.size[j] ** 2 - inter)

    # Axis: the anchor's direction, else the subject's (same road), else away from / towards the camera.
    own, other = a.heading[j], s.heading[i]
    axis = np.where(np.isnan(own), other, own)
    still = np.isnan(axis[:, 0])
    axis = np.where(still[:, None], np.array([0.0, 1.0]), axis)
    sure = ~still if relation == BESIDE else ~np.isnan(own[:, 0])  # "cạnh" needs the axis, "trước / sau" its sense too
    # Displacement along and across the axis, in units of the extents of the two footprints on that axis.
    d = s.ground[i] - a.ground[j] - move
    ux, uy = axis[:, 0], axis[:, 1]
    widths, depths = (s.width[i] + a.width[j]) / 2, (fs + fa) / 2
    along = (d[:, 0] * ux + d[:, 1] * uy) / np.maximum(widths * np.abs(ux) + depths * np.abs(uy), 1.0)
    across = np.abs(d[:, 1] * ux - d[:, 0] * uy) / np.maximum(widths * np.abs(uy) + depths * np.abs(ux), 1.0)
    aligned = _alignment(relation, along, across)

    limit = rule.limits[relation]
    valid = (~same & (gap <= limit) & (ratio <= rule.max_depth_ratio) & (np.abs(dt) <= rule.max_dt_ms)
             & (aligned >= rule.min_alignment))
    closeness = np.clip(1.0 - gap / limit, 0.0, 1.0)
    score = closeness if relation == NEAR else (closeness + np.where(sure, aligned, aligned / 2)) / 2
    score = score * np.clip(1.0 - 0.5 * (ratio - 1.5), 0.5, 1.0) * (1.0 - 0.5 * np.abs(dt) / max(rule.max_dt_ms, 1))
    return np.where(valid, score, 0.0), valid, gap, sure


def _overlapping(s: _Observations, a: _Observations, subjects: Sequence[Trajectory], anchors: Sequence[Trajectory],
                 max_dt: int) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs of different tracks of one run that are visible within Δt of each other."""
    runs = {run: n for n, run in enumerate({x.run_id for x in (*subjects, *anchors)})}
    ids = {track: n for n, track in enumerate({x.track_id for x in (*subjects, *anchors)})}
    rs, ra = (np.array([runs[x.run_id] for x in side]) for side in (subjects, anchors))
    ts, ta = (np.array([ids[x.track_id] for x in side]) for side in (subjects, anchors))
    together = ((rs[:, None] == ra) & (ts[:, None] != ta)  # "xe máy cạnh xe máy": a track is not its own neighbour
                & (s.first[:, None] <= a.last + max_dt) & (a.first <= s.last[:, None] + max_dt))
    return np.nonzero(together)


def spatial_scores(
    subjects: Sequence[Trajectory], anchors: Sequence[Trajectory], relation: str, rule: SpatialRule
) -> Iterator[tuple[int, int, float, Moment]]:
    """(subject index, anchor index, spatial score, moment) of every valid pair."""
    if not subjects or not anchors:
        return
    s, a = _Observations(subjects), _Observations(anchors)
    p, q = _overlapping(s, a, subjects, anchors, rule.max_dt_ms)
    lo = np.maximum(np.searchsorted(s.key, p * _KEY + a.first[q] - rule.max_dt_ms, "left"), s.start[p])
    hi = np.minimum(np.searchsorted(s.key, p * _KEY + a.last[q] + rule.max_dt_ms, "right"), s.end[p])
    count = np.maximum(hi - lo, 0)
    chunk = np.cumsum(count) // _MAX_ROWS
    for c in np.unique(chunk):
        sel = np.flatnonzero((chunk == c) & (count > 0))
        if not len(sel):
            continue
        n = count[sel]
        first = np.cumsum(n) - n
        pair = np.repeat(np.arange(len(sel)), n)
        i = np.arange(int(n.sum())) - np.repeat(first, n) + np.repeat(lo[sel], n)
        track = q[sel][pair]
        # nearest observation of the anchor in time
        right = np.searchsorted(a.key, track * _KEY + s.t[i], "left")
        after = np.where(right < a.end[track], a.t[np.minimum(right, len(a.t) - 1)] - s.t[i], _KEY)
        before = np.where(right > a.start[track], s.t[i] - a.t[np.maximum(right - 1, 0)], _KEY)
        j = np.where(before < after, right - 1, right)
        dt = np.where(before < after, -before, after)
        score, valid, gap, sure = _evaluate(relation, rule, s, a, i, j, dt)
        together = np.abs(dt) <= SAME_FRAME_MS
        shared = np.bincount(pair, weights=together, minlength=len(sel))
        valid &= together | (shared[pair] == 0)  # seen together: only those frames count
        score = np.where(valid, score, 0.0)
        held = np.bincount(pair, weights=together & valid, minlength=len(sel))
        best = np.lexsort((-score, pair))[first]  # rows are grouped by pair: the first of each group has the highest score
        for k in np.flatnonzero(valid[best]):
            row, x, y = best[k], int(p[sel[k]]), int(q[sel[k]])
            hold = held[k] / shared[k] if shared[k] else 0.0
            moment = Moment(int(s.t[i[row]]), int(a.t[j[row]]), tuple(s.box[i[row]].tolist()), tuple(a.box[j[row]].tolist()),
                            round(float(gap[row]), 3), bool(sure[row]), int(held[k]), int(shared[k]))
            # A relation that lasts is better evidence than one frame in which two objects happen to pass each other, or
            # than two objects that no frame shows together.
            yield x, y, float(score[row] * (0.5 + 0.5 * hold)), moment


def rerank(
    subjects: Sequence[Candidate], anchors: Sequence[Candidate], relation: str,
    rule: SpatialRule | None = None, weights: Weights | None = None, mcs_penalty: float = 0.0,
) -> list[Pair]:
    """One pair per subject (its best anchor), best first. Pairs whose type and colour match exactly on both sides come
    before the others whatever their score (MVR Algorithm 2). ``mcs_penalty`` > 0 applies Match Control: an anchor that
    already explains its best subject counts less for the others."""
    rule, weights = rule or SpatialRule(), weights or Weights()
    if relation not in RELATIONS:
        raise ValueError(f"unknown relation {relation!r}")
    found: dict[tuple[int, int], tuple[float, float, Moment]] = {}
    for x, y, spatial, moment in spatial_scores([c.trajectory for c in subjects], [c.trajectory for c in anchors], relation, rule):
        m, c = subjects[x], anchors[y]
        found[x, y] = (weights.score(m.similarity, c.similarity, (m.attributes + c.attributes) / 2, spatial), spatial, moment)
    if not found:
        return []
    ranked = {key: value[0] for key, value in found.items()}
    if mcs_penalty > 0:
        matrix = np.full((len(subjects), len(anchors)), -np.inf)
        for (x, y), score in ranked.items():
            matrix[x, y] = score
        matrix = match_control(matrix, mcs_penalty)
        ranked = {(x, y): float(matrix[x, y]) for x, y in ranked}
    best: dict[int, tuple[bool, float, int]] = {}
    for (x, y), score in ranked.items():
        key = (subjects[x].exact and anchors[y].exact, score, y)
        if x not in best or key > best[x]:
            best[x] = key
    pairs = [Pair(subjects[x], anchors[y], max(0.0, score), found[x, y][1], found[x, y][2]) for x, (_, score, y) in best.items()]
    return sorted(pairs, key=lambda p: (not p.exact, -p.score, p.subject.trajectory.track_id))
