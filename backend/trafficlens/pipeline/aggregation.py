"""Trajectory aggregation (thesis section 2.4.1): per-frame detections → one metadata record per track.

When a track ends (not observed for ``timeout`` seconds, or the run ends) the aggregator votes the vehicle
type and colour (confidence-weighted), votes the plate character by character, averages the best
appearance embeddings, keeps the best-shot thumbnail and derives the movement direction.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime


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
    plates: list[tuple[str, float]] = field(default_factory=list)
    embeddings: list[tuple[float, list[float]]] = field(default_factory=list)
    best: Observation | None = None
    path: list[list[float]] = field(default_factory=list)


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

    @property
    def track_id(self) -> str:
        # Prefix r_{runId}_ is required by the frontend (saved results / Reset locking).
        return f"r_{self.run_id}_{self.best_offset_ms // 1000}_{self.track_no}"


class TrackAggregator:
    def __init__(self, timeout_seconds: float, min_frames: int, max_embeddings: int = 5) -> None:
        self.timeout_ms = int(timeout_seconds * 1000)
        self.min_frames = min_frames
        self.max_embeddings = max_embeddings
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
        if obs.color:
            state.color_votes[obs.color] += obs.color_conf
            state.color_weight += obs.color_conf
        if obs.plate:
            state.plates.append((obs.plate, obs.plate_conf))
        if obs.embedding:
            state.embeddings.append((obs.quality, obs.embedding))
            state.embeddings.sort(key=lambda item: -item[0])
            del state.embeddings[self.max_embeddings :]
        if obs.thumbnail_b64 and (state.best is None or obs.quality >= state.best.quality):
            state.best = obs
        x1, y1, x2, y2 = obs.bbox
        state.path.append(
            [obs.offset_ms, round((x1 + x2) / 2 / max(obs.frame_w, 1), 4), round((y1 + y2) / 2 / max(obs.frame_h, 1), 4)]
        )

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
        color, color_conf = (None, 0.0)
        if st.color_votes:
            color, weight = st.color_votes.most_common(1)[0]
            color_conf = weight / max(st.color_weight, 1e-6)
        plate, plate_conf = vote_plate(st.plates)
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
            direction=direction_of(st.path),
            embedding=mean_vector([v for _, v in st.embeddings]),
            thumbnail_b64=best.thumbnail_b64,
            path=st.path[-200:],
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


def direction_of(path: list[list[float]], threshold: float = 0.12) -> str | None:
    if len(path) < 2:
        return None
    dx = path[-1][1] - path[0][1]
    dy = path[-1][2] - path[0][2]
    if max(abs(dx), abs(dy)) < threshold:
        return None
    if abs(dx) >= abs(dy):
        return "ltr" if dx > 0 else "rtl"
    return "down" if dy > 0 else "up"
