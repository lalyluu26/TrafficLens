"""Trajectory aggregation (thesis section 2.4.1): per-frame detections → one metadata record per track.

When a track ends (not observed for ``timeout`` seconds, or the run ends) the aggregator votes the vehicle
type and colour (confidence-weighted), votes the plate character by character, averages the best
appearance embeddings, keeps the best-shot thumbnail and derives the movement direction, the motion state
(moving / stopped / stop-and-go, how long it stood still) and the activity it implies ("bus at the stop",
"person walking", "person standing").
"""

from __future__ import annotations

import math
from statistics import median
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..domain.vocabulary import activity_of
from .riders import remember, summarize, vote


def doubtful_car(state, confidence, paints):
    """Ignore tiny stationary clutter only when no independent car evidence exists."""
    if confidence >= .5 or state.plates or paints or state.frames < 5:
        return False
    boxes = getattr(state, "boxes", [])
    if len(boxes) < 5:
        return False
    widths = [r-x for _,x,y,r,b in boxes]
    heights = [b-y for _,x,y,r,b in boxes]
    w,h = median(widths), median(heights)
    if w > .033 or h > .045 or w*h > .0011:
        return False
    xs = [(x+r)/2 for _,x,y,r,b in boxes]
    ys = [(y+b)/2 for _,x,y,r,b in boxes]
    return max(xs)-min(xs) < .25*w and max(ys)-min(ys) < .25*h


@dataclass
class Observation:
    offset_ms: int
    event_time: datetime
    vehicle_type: str
    conf: float
    bbox: tuple[float, float, float, float]
    frame_w: int
    frame_h: int
    quality: float = 0.0
    embedding: list[float] | None = None
    color: str | None = None
    color_conf: float = 0.0
    plate: str | None = None
    plate_conf: float = 0.0
    thumbnail_b64: str | None = None
    color_evidence: dict[str, Any] | None = None
    rider_view: dict | None = None
    color_trials: dict | None = None
    paint_view: dict | None = None


@dataclass
class _TrackState:
    run_id: str
    camera_id: str
    source_id: str
    track_no: int
    first: Observation | None = None
    last: Observation | None = None
    frames: int = 0
    type_votes: Counter = field(default_factory=Counter)
    color_votes: Counter = field(default_factory=Counter)
    color_weight: float = 0.0
    color_samples: dict[str, list[Observation]] = field(default_factory=dict)
    plates: list[tuple[str, float]] = field(default_factory=list)
    embeddings: list[tuple[float, list[float]]] = field(default_factory=list)
    best: Observation | None = None
    path: list[list[float]] = field(default_factory=list)
    # [offset_ms, x1, y1, x2, y2], normalised to the analysed frame.
    boxes: list[list[float]] = field(default_factory=list)
    # (offset_ms, centre x px, centre y px, object size px) of every observation, for the motion state
    motion: list[tuple[int, float, float, float]] = field(default_factory=list)


@dataclass
class FinalTrack:
    run_id: str
    camera_id: str
    source_id: str
    track_no: int
    vehicle_type: str
    vehicle_conf: float
    color: str | None
    color_conf: float
    plate: str | None
    plate_conf: float
    first_offset_ms: int
    last_offset_ms: int
    best_offset_ms: int
    first_time: datetime
    last_time: datetime
    best_time: datetime
    frames: int
    quality: float
    direction: str | None
    embedding: list[float]
    thumbnail_b64: str | None
    path: list[list[float]]
    motion: str | None = None
    stop_seconds: float = 0.0
    activity: str | None = None
    boxes: list[list[float]] = field(default_factory=list)
    color_evidence: dict[str, Any] | None = None
    attributes: dict | None = None
    color_trials: dict = field(default_factory=dict)

    @property
    def track_id(self) -> str:
        # Prefix r_{runId}_ is required by the frontend (saved results / Reset locking).
        return f"r_{self.run_id}_{self.best_offset_ms // 1000}_{self.track_no}"


class TrackAggregator:
    def __init__(
        self,
        timeout_seconds: float,
        min_frames: int,
        max_embeddings: int = 5,
        still_speed: float = 0.25,
        min_stop_seconds: float = 3.0,
    ) -> None:
        self.timeout_ms = int(timeout_seconds * 1000)
        self.min_frames = min_frames
        self.max_embeddings = max_embeddings
        self.still_speed = still_speed
        self.min_stop_seconds = min_stop_seconds
        self._tracks: dict[str, dict[int, _TrackState]] = defaultdict(dict)

    def observe(self, run_id: str, camera_id: str, source_id: str, track_no: int, obs: Observation) -> None:
        state = self._tracks[run_id].get(track_no)
        if state is None:
            state = _TrackState(run_id, camera_id, source_id, track_no)
            self._tracks[run_id][track_no] = state
        state.first = state.first or obs
        state.last = obs
        state.frames += 1
        state.type_votes[obs.vehicle_type] += obs.conf
        if obs.paint_view:
            paints = state.__dict__.setdefault("paint_views", {}).setdefault(obs.vehicle_type, [])
            paints.append(dict(obs.paint_view, offsetMs=obs.offset_ms))
            del paints[:-10]
        remember(state.__dict__.setdefault("rider_views", {}), obs.offset_ms, obs.vehicle_type, obs.rider_view)
        if obs.color:
            state.color_votes[obs.color] += obs.color_conf
            state.color_weight += obs.color_conf
        if obs.embedding or obs.color_evidence:
            samples = state.__dict__.setdefault("color_samples", {}).setdefault(obs.vehicle_type, [])
            samples.append(obs)
            # A long run of blurry/occluded frames must not outvote a few clear views.
            samples.sort(key=lambda item: -item.quality)
            del samples[self.max_embeddings:]
        if obs.plate:
            state.plates.append((obs.plate, obs.plate_conf))
        if obs.embedding:
            state.embeddings.append((obs.quality, obs.embedding))
            state.embeddings.sort(key=lambda item: -item[0])
            del state.embeddings[self.max_embeddings :]
        if obs.thumbnail_b64 and (state.best is None or obs.quality >= state.best.quality):
            state.best = obs
        x1, y1, x2, y2 = obs.bbox
        # setdefault also upgrades trusted checkpoints made before boxes were retained.
        state.__dict__.setdefault("boxes", []).append([
            obs.offset_ms,
            *(round(min(1.0, max(0.0, value / max(size, 1))), 6)
              for value, size in zip(obs.bbox, (obs.frame_w, obs.frame_h, obs.frame_w, obs.frame_h))),
        ])
        state.path.append(
            [obs.offset_ms, round((x1 + x2) / 2 / max(obs.frame_w, 1), 4), round((y1 + y2) / 2 / max(obs.frame_h, 1), 4)]
        )
        size = math.sqrt(max(x2 - x1, 1.0) * max(y2 - y1, 1.0))
        state.motion.append((obs.offset_ms, (x1 + x2) / 2, (y1 + y2) / 2, size))

    def expire(self, run_id: str, now_offset_ms: int) -> list[FinalTrack]:
        """Finalise tracks of ``run_id`` not seen for ``timeout`` (event time of the run)."""
        tracks = self._tracks.get(run_id, {})
        done = [no for no, st in tracks.items() if st.last and now_offset_ms - st.last.offset_ms > self.timeout_ms]
        return self._finalise(run_id, done)

    def flush(self, run_id: str) -> list[FinalTrack]:
        """End of run: finalise everything still open."""
        final = self._finalise(run_id, list(self._tracks.get(run_id, {})))
        self._tracks.pop(run_id, None)
        return final

    def drop(self, run_id: str) -> None:
        self._tracks.pop(run_id, None)

    def open_runs(self) -> list[str]:
        return list(self._tracks)

    def pending_count(self, run_id: str) -> int:
        return len(self._tracks.get(run_id, {}))

    def _finalise(self, run_id: str, numbers: list[int]) -> list[FinalTrack]:
        out: list[FinalTrack] = []
        for no in numbers:
            state = self._tracks[run_id].pop(no)
            final = self._build(state)
            if final is not None:
                out.append(final)
        return out

    def _build(self, st: _TrackState) -> FinalTrack | None:
        if st.frames < self.min_frames or not st.embeddings or st.first is None or st.last is None:
            return None
        best = st.best or max((o for o in (st.first, st.last)), key=lambda o: o.quality)
        vehicle_type, type_weight = st.type_votes.most_common(1)[0]
        if vehicle_type == "car":
            car_views = getattr(st, "paint_views", {}).get("car")
            if doubtful_car(st, type_weight/st.frames, car_views):
                return None
            # Conflicting car/truck votes on a small, nearly square cargo vehicle.
            boxes = getattr(st, "boxes", [])
            if (len(boxes) >= 5 and st.type_votes["truck"] >= .35*type_weight
                    and type_weight/st.frames < .45 and not st.plates
                    and median(b[3]-b[1] for b in boxes) < .06
                    and median((b[3]-b[1])*best.frame_w / max(1,(b[4]-b[2])*best.frame_h)
                               for b in boxes) < 1.2):
                vehicle_type = "other"
        color, color_conf = (None, 0.0)
        if st.color_votes:
            color, weight = st.color_votes.most_common(1)[0]
            color_conf = weight / max(st.color_weight, 1e-6)
        evidence = None
        samples = st.__dict__.get("color_samples", {}).get(vehicle_type, [])
        if samples:
            votes: Counter = Counter()
            for sample in samples:
                if sample.color:
                    votes[sample.color] += sample.color_conf * max(sample.quality, 0.001)
            total = sum(votes.values())
            top = votes.most_common(2)
            color, color_conf = (top[0][0], top[0][1] / total) if top else (None, 0.0)
            # A tie between good views is uncertainty, not an arbitrary winning label.
            if color_conf < 0.6:
                color = None
            supporting = [s for s in samples if s.color == color] if color else samples
            chosen = max(supporting, key=lambda s: s.quality)
            evidence = dict(chosen.color_evidence or {})
            evidence.pop("preview", None)
            previews = [dict(s.color_evidence["preview"], offsetMs=s.offset_ms, color=s.color,
                             method=s.color_evidence.get("method", "clip"))
                        for s in samples if (s.color_evidence or {}).get("preview")]
            if previews:
                evidence["views"] = sorted(previews, key=lambda v: v["offsetMs"])
            evidence.update({"samples": len(samples), "acceptedSamples": sum(s.color is not None for s in samples),
                             "consensus": round(color_conf, 4),
                             "reason": None if color else ("conflicting_views" if top else evidence.get("reason") or "low_confidence")})
            # Retain absolute model confidence; agreement alone is not 100% certainty.
            if color:
                weights = [max(s.quality, 0.001) for s in supporting]
                color_conf *= sum(s.color_conf * w for s, w in zip(supporting, weights)) / sum(weights)
        paints = getattr(st, "paint_views", {}).get(vehicle_type)
        if paints:
            from ..ai.track_colors import paint
            trained = paint(vehicle_type, paints, color)
            if trained:
                color, color_conf, evidence = trained
        plate, plate_conf = vote_plate(st.plates)
        motion, stop_seconds, speed = motion_of(st.motion, self.still_speed, self.min_stop_seconds)
        visible_seconds = (st.last.offset_ms - st.first.offset_ms) / 1000.0
        direction = direction_of(st.path)
        views = getattr(st, "rider_views", {})
        trials = {name: vote([(*s.color_trials[name], s.quality) for s in samples
                              if getattr(s, "color_trials", None) and name in s.color_trials], 1, .6)[0]
                  for name in ("clip", "hsv", "grabcut_clip") if any(getattr(s, "color_trials", None) for s in samples)}
        return FinalTrack(
            run_id=st.run_id,
            camera_id=st.camera_id,
            source_id=st.source_id,
            track_no=st.track_no,
            vehicle_type=vehicle_type,
            vehicle_conf=round(type_weight / st.frames, 4),
            color=color,
            color_conf=round(color_conf, 4),
            plate=plate,
            plate_conf=round(plate_conf, 4),
            first_offset_ms=st.first.offset_ms,
            last_offset_ms=st.last.offset_ms,
            best_offset_ms=best.offset_ms,
            first_time=st.first.event_time,
            last_time=st.last.event_time,
            best_time=best.event_time,
            frames=st.frames,
            quality=round(best.quality, 4),
            direction=direction,
            attributes=summarize(vehicle_type, views, direction, motion) if views else None,
            color_trials=trials,
            embedding=mean_vector([v for _, v in st.embeddings]),
            thumbnail_b64=best.thumbnail_b64,
            path=st.path[-200:],
            boxes=getattr(st, "boxes", []),
            color_evidence=evidence,
            motion=motion,
            stop_seconds=stop_seconds,
            activity=activity_of(vehicle_type, motion, speed, stop_seconds / max(visible_seconds, 1e-6)),
        )


def vote_plate(readings: list[tuple[str, float]]) -> tuple[str | None, float]:
    """Character-wise weighted vote over readings of the most frequent length (section 2.2.4)."""
    if not readings:
        return None, 0.0
    lengths = Counter()
    for text, conf in readings:
        lengths[len(text)] += conf
    length = lengths.most_common(1)[0][0]
    same = [(t, c) for t, c in readings if len(t) == length]
    chars: list[str] = []
    confidences: list[float] = []
    total = sum(c for _, c in same)
    for i in range(length):
        votes: Counter = Counter()
        for text, conf in same:
            votes[text[i]] += conf
        ch, weight = votes.most_common(1)[0]
        chars.append(ch)
        confidences.append(weight / max(total, 1e-6))
    agreement = min(confidences) if confidences else 0.0
    mean_conf = total / len(same)
    return "".join(chars), round(min(1.0, agreement * mean_conf), 4)


def mean_vector(vectors: list[list[float]]) -> list[float]:
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vec in vectors:
        for i, value in enumerate(vec):
            acc[i] += value
    norm = math.sqrt(sum(v * v for v in acc)) or 1.0
    return [v / norm for v in acc]


def direction_of(path: list[list[float]], threshold: float = 0.02) -> str | None:
    if len(path) < 2:
        return None
    from statistics import median
    # Median endpoint groups resist a single displaced detection. Coordinates
    # remain normalized by image width/height, matching annotation conventions.
    count = min(3, max(1, len(path) // 3))
    dx = median(p[1] for p in path[-count:]) - median(p[1] for p in path[:count])
    dy = median(p[2] for p in path[-count:]) - median(p[2] for p in path[:count])
    jitter = 0.0
    if len(path) >= 5:
        jitter = max(median(abs(path[i+1][axis] - 2*path[i][axis] + path[i-1][axis])
                            for i in range(1, len(path)-1)) for axis in (1, 2))
    if max(abs(dx), abs(dy)) < max(threshold, 3*jitter):
        return None
    if abs(dx) >= abs(dy):
        return "ltr" if dx > 0 else "rtl"
    return "down" if dy > 0 else "up"


def motion_of(
    samples: list[tuple[int, float, float, float]],
    still_speed: float = 0.25,
    min_stop_seconds: float = 3.0,
    max_gap_seconds: float = 2.0,
    min_observed_seconds: float = 1.0,
) -> tuple[str | None, float, float]:
    """Motion state of a track → ``(motion, seconds stationary, median moving speed)``.

    Speed is measured in object sizes per second (centre shift / sqrt(box area), plus the relative change
    of size for objects moving towards or away from the camera), so the same threshold works for a
    person close to the camera and a bus far away. Between two observations the object is *still* when
    that speed is below ``still_speed`` (detector jitter of a parked car is ~0.1, a walking person ~1.3,
    a car in traffic several units). Gaps longer than ``max_gap_seconds`` (occlusion) are not counted.
    """
    still = moving = 0.0
    speeds: list[float] = []
    for (t0, x0, y0, s0), (t1, x1, y1, s1) in zip(samples, samples[1:]):
        dt = (t1 - t0) / 1000.0
        if dt <= 0 or dt > max_gap_seconds:
            continue
        size = max((s0 + s1) / 2.0, 1.0)
        speed = (math.hypot(x1 - x0, y1 - y0) / size + abs(math.log(max(s1, 1.0) / max(s0, 1.0)))) / dt
        if speed < still_speed:
            still += dt
        else:
            moving += dt
            speeds.append(speed)
    observed = still + moving
    if observed < min_observed_seconds:
        return None, round(still, 1), 0.0
    speeds.sort()
    median = speeds[len(speeds) // 2] if speeds else 0.0
    mostly_still = still / observed >= 0.8
    if still >= min_stop_seconds:
        motion = "stopped" if mostly_still else "stop_go"
    else:
        motion = "stopped" if mostly_still else "moving"  # short track: what it did while visible
    return motion, round(still, 1), round(median, 3)
