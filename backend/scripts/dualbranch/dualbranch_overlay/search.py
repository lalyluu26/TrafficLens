"""Luồng 3: "xe máy đỏ cạnh ô tô xanh" → subjects and anchors searched in parallel → spatial-temporal pair reranker.

1. PostgreSQL: the tracks of each role by type, camera, time and motion; colours are soft (exact, similar or unknown).
2. Only tracks that were visible within Δt of a track of the other role in the same run can form a pair.
3. Qdrant (moto_vecs / car_vecs): similarity of these tracks with the descriptions of the role → Top-K1 and Top-K2.
4. The reranker of pairing.py on the stored boxes. No valid pair → the best subjects and the flag ``no_anchor``.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import case, or_, select

from trafficlens.core.errors import ServiceUnavailableError
from trafficlens.core.performance import measure
from trafficlens.core.util import iso
from trafficlens.db.models import TrackRow
from trafficlens.domain.vocabulary import result_title
from trafficlens.infra.vectors import VectorFilter
from trafficlens.nlq.parser import plate_distance
from trafficlens.services.search_service import _motion_filters

from .branches import BRANCH_OF, BRANCHES, CAR, branch_of
from trafficlens.repositories.riders import filter_riders
from .config import DualSettings
from .matching import fuse_descriptions
from .pairing import Candidate, Pair, Trajectory, rerank
from .relation import ObjectSlots, Relation
from .store import CLIP, JOINT, TrackBoxesRow, TrackCameraRow, unpack_boxes, unpack_positions
from .text import standard_texts

logger = logging.getLogger(__name__)

# Colours that a camera (or CLIP) easily confuses; a track of such a colour may fill a gap but never precedes an exact one.
SIMILAR_COLOURS = {
    "white": ("silver",), "silver": ("white", "gray"), "gray": ("silver", "black"), "black": ("gray",), "red": ("orange", "brown"),
    "orange": ("red", "yellow", "brown"), "yellow": ("orange",), "brown": ("red", "orange"), "blue": ("green",), "green": ("blue",),
}
EXACT, SIMILAR, UNKNOWN = 1.0, 0.5, 0.4  # Attr_soft of one attribute
VEHICLES = (*BRANCH_OF, "bicycle")  # "xe" without a type


@dataclass(frozen=True)
class Scope:
    """What the question and the search form allow."""

    runs: list[str]
    cameras: list[str]
    time_from: datetime | None = None
    time_to: datetime | None = None
    keep: Callable[[list], list] = lambda rows: rows  # date and hour fields of the form
    count: bool = False  # "bao nhiêu …": every exact pair, and no fallback


@dataclass
class Found:
    """A track that may play one of the two roles."""

    row: Any
    attributes: float
    exact: bool
    similarity: float | None = None
    cosine: float | None = None

    def rank(self) -> tuple[bool, float]:
        return self.exact, (self.similarity or 0.0) + self.attributes


@dataclass
class Role:
    slots: ObjectSlots
    clip: np.ndarray | None = None  # one vector per description: the words of the user, then the standard ones
    joint: dict[str, Any] | None = None  # the standard ones in the space of the car encoder

    @property
    def types(self) -> tuple[str, ...]:
        return self.slots.types or VEHICLES


@dataclass
class Answer:
    relation: Relation
    pairs: list[Pair] = field(default_factory=list)
    alone: list[tuple[Found, float]] = field(default_factory=list)  # fallback: (subject, score)
    rows: dict[str, Any] = field(default_factory=dict)
    frames: dict[str, tuple[int, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    milliseconds: int = 0

    @property
    def no_anchor(self) -> bool:
        return not self.pairs

    @property
    def scores(self) -> dict[str, float]:
        """Subject track → score. Strictly decreasing in the order of the ranking, because every list downstream sorts by
        score and pairs that match exactly come first whatever their score."""
        out: dict[str, float] = {}
        last = 1.0
        for track_id, score in ([(p.subject.trajectory.track_id, p.score) for p in self.pairs]
                                or [(f.row.id, s) for f, s in self.alone]):
            last = max(min(score, last - 1e-4), 0.0) if out else min(score, 1.0)
            out[track_id] = round(last, 4)
        return out


def _short(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def attributes(row: Any, slots: ObjectSlots) -> tuple[float, bool] | None:
    """(Attr_soft, everything exact); None when the track contradicts the description."""
    values = []
    if slots.colours:
        if row.color in slots.colours:
            values.append(EXACT)
        elif row.color is None:
            values.append(UNKNOWN)
        elif any(row.color in SIMILAR_COLOURS.get(c, ()) for c in slots.colours):
            values.append(SIMILAR)
        else:
            return None
    if slots.turn:
        if row.turn not in (slots.turn, None):
            return None
        values.append(EXACT if row.turn else UNKNOWN)
    if slots.plate and "*" not in slots.plate and len(slots.plate) >= 7:
        distance = plate_distance(row.plate, slots.plate) if row.plate else 9
        if distance > 1:  # one character: an OCR confusion, as in the original search
            return None
        values.append(EXACT if distance == 0 else SIMILAR)
    return (float(np.mean(values)), min(values) == EXACT) if values else (1.0, True)


def visible_together(subjects: Sequence[Found], anchors: Sequence[Found], max_dt_ms: int) -> tuple[list[Found], list[Found]]:
    """The tracks that overlap in time (± Δt) with at least one track of the other role in the same run."""
    by_run: dict[str, tuple[list[Found], list[Found]]] = defaultdict(lambda: ([], []))
    for side, found in ((0, subjects), (1, anchors)):
        for f in found:
            by_run[f.row.run_id][side].append(f)
    kept: tuple[list[Found], list[Found]] = ([], [])
    for s, a in by_run.values():
        if not s or not a:
            continue
        s0, s1 = (np.array([getattr(f.row, name) for f in s]) for name in ("first_offset_ms", "last_offset_ms"))
        a0, a1 = (np.array([getattr(f.row, name) for f in a]) for name in ("first_offset_ms", "last_offset_ms"))
        ids_s, ids_a = np.array([f.row.id for f in s]), np.array([f.row.id for f in a])
        together = (s0[:, None] <= a1 + max_dt_ms) & (a0 <= s1[:, None] + max_dt_ms) & (ids_s[:, None] != ids_a)
        kept[0].extend(f for f, ok in zip(s, together.any(axis=1), strict=True) if ok)
        kept[1].extend(f for f, ok in zip(a, together.any(axis=0), strict=True) if ok)
    return kept


class PairSearch:
    def __init__(self, ctx: Any, settings: DualSettings) -> None:
        self.ctx, self.s = ctx, settings
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="dual-search")
        self._no_encoder_until = 0.0

    # -------------------------------------------------------------------------------------------------- descriptions
    def _roles(self, relation: Relation, notes: list[str]) -> tuple[Role, Role]:
        """MVR: each description is searched as typed and in the standard form "colour type motion" (text.py)."""
        roles = Role(relation.subject), Role(relation.anchor)
        standard = [standard_texts(r.slots.types, r.slots.colours, r.slots.turn, limit=3) for r in roles]
        texts = [[r.slots.text, *s] for r, s in zip(roles, standard, strict=True)]
        try:
            vectors = np.asarray(self.ctx.ai.embed_text([t for group in texts for t in group]), dtype=float)
            roles[0].clip, roles[1].clip = vectors[: len(texts[0])], vectors[len(texts[0]) :]
        except ServiceUnavailableError as exc:
            logger.warning("%s", exc.message)
            notes.append("AI service chưa sẵn sàng; chỉ xếp hạng theo thuộc tính và vị trí.")
            return roles
        for role, group in zip(roles, standard, strict=True):
            # "xe cứu thương" is not in the vocabulary of the standard texts: only CLIP can rank it.
            if any(branch_of(t) == CAR for t in role.types) and not role.slots.open_description:
                role.joint = self._embed_joint(group)
        return roles

    def _embed_joint(self, texts: list[str]) -> dict[str, Any] | None:
        if time.monotonic() < self._no_encoder_until:
            return None
        ai = self.ctx.ai
        try:
            answer = (ai._post("/v1/dual/embed/text", {"texts": texts}) if hasattr(ai, "_post")
                      else ai.engine.dual_encoders.embed_texts(texts))
        except (ServiceUnavailableError, AttributeError) as exc:  # an AI worker without this overlay
            logger.warning("dualbranch: no car encoder text service (%s)", exc)
            answer = {"encoder": None}
        if answer["encoder"] is None:
            self._no_encoder_until = time.monotonic() + 60
            return None
        return answer

    # -------------------------------------------------------------------------------------------------- PostgreSQL
    def _rows(self, role: Role, scope: Scope) -> list[Found]:
        slots, T, B = role.slots, TrackRow, TrackBoxesRow
        motions, activities = _motion_filters(list(role.types), slots.motion, slots.activity)
        stmt = select(
            T.id, T.run_id, T.camera_id, T.vehicle_type, T.color, T.plate, T.motion, T.activity, T.first_offset_ms, T.last_offset_ms,
            T.best_offset_ms, T.best_time, B.turn, B.track_id.is_not(None).label("has_boxes"),
        ).outerjoin(B, B.track_id == T.id).where(T.run_id.in_(scope.runs), T.vehicle_type.in_(role.types))
        order = [T.best_time.desc()]
        stmt = filter_riders(stmt, slots.rider_count, slots.riders)
        if scope.cameras:
            stmt = stmt.where(T.camera_id.in_(scope.cameras))
        if scope.time_from is not None:
            stmt = stmt.where(T.last_time >= scope.time_from)
        if scope.time_to is not None:
            stmt = stmt.where(T.first_time <= scope.time_to)
        if motions:
            stmt = stmt.where(T.motion.in_(motions))
        if activities:
            stmt = stmt.where(T.activity.in_(activities))
        if slots.direction:
            stmt = stmt.where(T.direction.is_(None) if slots.direction == "unknown" else T.direction == slots.direction)
        if slots.plate and ("*" in slots.plate or len(slots.plate) < 7):
            stmt = stmt.where(T.plate.like("%" + slots.plate.replace("*", "%").strip("%") + "%"))
        if slots.colours:
            near = {s for c in slots.colours for s in SIMILAR_COLOURS.get(c, ())}
            stmt = stmt.where(or_(T.color.in_({*slots.colours, *near}), T.color.is_(None)))
            order.insert(0, case((T.color.in_(slots.colours), 0), else_=1))
        with self.ctx.db.session() as session:
            rows = session.execute(stmt.order_by(*order).limit(self.s.candidates)).all()
        judged = [(row, attributes(row, slots)) for row in scope.keep(rows)]
        return [Found(row, *verdict) for row, verdict in judged if verdict is not None]

    def _trajectories(self, ids: Sequence[str], rows: dict[str, Any], frames: dict[str, tuple[int, int]]) -> dict[str, Trajectory]:
        out = {}
        with self.ctx.db.session() as session:
            for b in session.execute(select(TrackBoxesRow.track_id, TrackBoxesRow.frame_w, TrackBoxesRow.frame_h, TrackBoxesRow.boxes, TrackCameraRow.positions)
                                     .outerjoin(TrackCameraRow, TrackCameraRow.track_id == TrackBoxesRow.track_id)
                                     .where(TrackBoxesRow.track_id.in_(ids))):
                t, boxes = unpack_boxes(b.boxes, b.frame_w, b.frame_h)
                frames[b.track_id] = (b.frame_w, b.frame_h)
                out[b.track_id] = Trajectory(b.track_id, rows[b.track_id].run_id, rows[b.track_id].vehicle_type, t, boxes,
                                             (b.frame_w, b.frame_h), unpack_positions(b.positions) if b.positions else None)
        return out

    # ------------------------------------------------------------------------------------------------------ Qdrant
    def _add_similarity(self, role: Role, found: Sequence[Found], limit: int) -> None:
        """Eq. 6 of MVR over the descriptions; a track counts with the mean and the best of its crops."""
        if role.clip is None or not found:
            return
        index = self.ctx.vectors.dual
        by_id = {f.row.id: f for f in found}
        todo = set(by_id)

        def accept(scores: dict[str, np.ndarray], low: float, high: float) -> None:
            for track_id, m in scores.items():
                f = by_id[track_id]
                f.cosine = float(m.max())
                f.similarity = float(np.clip((fuse_descriptions((m.mean(axis=1) + m.max(axis=1)) / 2) - low) / (high - low), 0.0, 1.0))
                todo.discard(track_id)

        crops = 6 * limit
        for branch in BRANCHES:
            ids = [i for i in todo if branch_of(by_id[i].row.vehicle_type) == branch]
            if branch == CAR and role.joint and ids:
                accept(index.similarities(CAR, JOINT, role.joint["vectors"], ids, crops, role.joint["encoder"]), role.joint["low"], role.joint["high"])
                ids = [i for i in ids if i in todo]
            accept(index.similarities(branch, CLIP, role.clip, ids, crops), self.s.clip_low, self.s.clip_high)
            for i in ids:
                if i in todo and by_id[i].row.has_boxes:  # written by this overlay, so it is there: below the best crops
                    by_id[i].cosine = by_id[i].similarity = 0.0
                    todo.discard(i)
        if todo:  # people, bicycles, and tracks from before this overlay: the original index, one vector per track
            ids = list(todo)
            scores: dict[str, np.ndarray] = {i: np.zeros((len(role.clip), 1)) for i in ids}
            for k, vector in enumerate(role.clip):
                for hit in self.ctx.vectors.search(vector.tolist(), VectorFilter(track_ids=ids), limit=min(len(ids), limit)):
                    scores[hit.track_id][k, 0] = hit.score
            accept(scores, self.s.clip_low, self.s.clip_high)

    def _best(self, role: Role, found: Sequence[Found], limit: int) -> list[Found]:
        self._add_similarity(role, found, limit)
        kept = list(found)
        if role.slots.open_description and role.clip is not None:  # "xe cứu thương": as strict as the original semantic search
            kept = [f for f in kept if (f.cosine or 0.0) >= self.ctx.settings.semantic_min_score]
        return sorted(kept, key=lambda f: f.rank(), reverse=True)[:limit]

    # ------------------------------------------------------------------------------------------------------ search
    def run(self, relation: Relation, scope: Scope) -> Answer:
        started = time.perf_counter()
        answer = Answer(relation)
        with measure("search", "pairs", input_count=1, unit="requests"):
            roles = self._roles(relation, answer.notes)
            if scope.runs:
                self._search(roles, scope, answer)
        self._explain(answer, scope)
        answer.milliseconds = int((time.perf_counter() - started) * 1000)
        logger.info("Pair search '%s' %s '%s' → %d pairs, %d alone in %d ms", relation.subject.text, relation.relation,
                    relation.anchor.text, len(answer.pairs), len(answer.alone), answer.milliseconds)
        return answer

    def _both(self, call: Callable, first: tuple, second: tuple) -> tuple[Any, Any]:
        """The two roles at the same time, each with its own database session."""
        futures = self.pool.submit(call, *first), self.pool.submit(call, *second)
        return futures[0].result(), futures[1].result()

    def _search(self, roles: tuple[Role, Role], scope: Scope, answer: Answer) -> None:
        subjects, anchors = self._both(self._rows, (roles[0], scope), (roles[1], scope))
        if scope.count:
            subjects, anchors = [f for f in subjects if f.exact], [f for f in anchors if f.exact]
        old = sum(not f.row.has_boxes for f in (*subjects, *anchors))
        if old:
            answer.notes.append(f"{old} đối tượng được xử lý trước khi có nhánh đôi nên chưa có quỹ đạo để xét vị trí; "
                                "bấm “Xử lý lại” ở lượt phát đó để dùng câu hỏi hai đối tượng.")
        near_s, near_a = visible_together([f for f in subjects if f.row.has_boxes], [f for f in anchors if f.row.has_boxes], self.s.max_dt_ms)
        if near_s:
            k1, k2 = (len(near_s), len(near_a)) if scope.count else (self.s.top_subjects, self.s.top_anchors)
            near_s, near_a = self._both(self._best, (roles[0], near_s, k1), (roles[1], near_a, k2))
            answer.rows = {f.row.id: f.row for f in (*near_s, *near_a)}
            paths = self._trajectories(list(answer.rows), answer.rows, answer.frames)
            sides = [[Candidate(paths[f.row.id], f.similarity, f.attributes, f.exact) for f in side if f.row.id in paths] for side in (near_s, near_a)]
            answer.pairs = rerank(*sides, answer.relation.relation, self.s.rule, self.s.weights, self.s.mcs_penalty)
        if not answer.pairs and not scope.count:
            best = self._best(roles[0], subjects, self.s.top_subjects)
            answer.alone = [(f, self.s.weights.score(f.similarity, None, f.attributes, 0.0)) for f in best]
            answer.rows = {f.row.id: f.row for f in best}

    def _explain(self, answer: Answer, scope: Scope) -> None:
        r = answer.relation
        if answer.pairs:
            answer.notes.append("Ảnh minh chứng: khung đỏ là đối tượng cần tìm, khung xanh là mốc.")
            inexact = sum(not p.exact for p in answer.pairs)
            if inexact:
                answer.notes.append(f"{inexact} kết quả cuối danh sách chỉ gần đúng (màu tương tự hoặc chưa rõ).")
            return
        missing = f"Không thấy “{r.subject.text}” nào {r.relation} “{r.anchor.text}” (cùng camera, cách nhau tối đa {self.s.max_dt_ms / 1000:g} giây)"
        if answer.alone:
            answer.notes.append(f"{missing}; đang hiển thị các đối tượng khớp “{r.subject.text}”, chưa có mốc (no_anchor).")
        else:
            answer.notes.append(missing + ".")

    # ------------------------------------------------------------------------------------------------------ output
    def describe(self, answer: Answer, limit: int) -> list[dict[str, Any]]:
        """JSON for the API and for the ``dual_pairs`` document of the UI."""
        scores = answer.scores
        if answer.no_anchor:
            return [{"score": scores[f.row.id], "exact": f.exact, "similarity": {"subject": _short(f.similarity)},
                     "attributes": _short(f.attributes), "cameraId": f.row.camera_id, "runId": f.row.run_id, "time": iso(f.row.best_time),
                     "subject": self._side(f.row), "anchor": None} for f, _ in answer.alone[:limit]]
        out = []
        for p in answer.pairs[:limit]:
            s, a, m = answer.rows[p.subject.trajectory.track_id], answer.rows[p.anchor.trajectory.track_id], p.moment
            w, h = answer.frames[s.id]
            out.append({
                "score": scores[s.id], "exact": p.exact, "spatial": _short(p.spatial), "attributes": _short(p.attributes),
                "similarity": {"subject": _short(p.subject.similarity), "anchor": _short(p.anchor.similarity)},
                "cameraId": s.camera_id, "runId": s.run_id, "time": iso(s.best_time + timedelta(milliseconds=m.subject_ms - s.best_offset_ms)),
                "gap": m.gap, "directionKnown": m.direction_known, "heldFrames": m.held_frames, "sharedFrames": m.shared_frames,
                "frame": {"width": w, "height": h},
                "subject": {**self._side(s), "offsetMs": m.subject_ms, "bbox": [round(v, 1) for v in m.subject_box]},
                "anchor": {**self._side(a), "offsetMs": m.anchor_ms, "bbox": [round(v, 1) for v in m.anchor_box]},
                "evidenceUrl": f"{self.ctx.settings.public_api_url.rstrip('/')}/dual/evidence/{s.id}/{a.id}?t={m.subject_ms}&u={m.anchor_ms}",
            })
        return out

    @staticmethod
    def _side(row: Any) -> dict[str, Any]:
        return {"trackId": row.id, "vehicleType": row.vehicle_type, "color": row.color, "plate": row.plate, "turn": row.turn,
                "title": result_title(row.vehicle_type, row.color, row.plate)}
