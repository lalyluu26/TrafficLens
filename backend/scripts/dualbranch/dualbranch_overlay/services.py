"""How the original API services use the pair search. Every hook wraps an original method: questions about one object,
image search, history, saving and tracing keep their code path."""

from __future__ import annotations

import functools
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import select

from trafficlens.core.util import norm, parse_iso
from trafficlens.nlq.parser import RuleBasedParser
from trafficlens.repositories.library import DocumentRepository
from trafficlens.repositories.tracks import TrackRepository
from trafficlens.schemas.state import SearchState

from . import store
from .config import DualSettings
from .evidence import Evidence
from .journey import RouteSearch, name_cameras, take_route
from .relation import TURN_LABELS_VI, DualParsedQuery, parse_relation, take_turn
from .search import Answer, PairSearch, Scope
from .branches import branch_of
from .store import CLIP, REID

DOCUMENT = "dual_pairs"  # the pairs behind the results that the UI is showing


# ------------------------------------------------------------------------------------------------------- understanding
def install_understanding() -> None:
    from trafficlens.nlq.understanding import QueryUnderstanding

    parse = QueryUnderstanding.parse

    @functools.wraps(parse)
    def _parse(self, text: str, now: datetime, cameras: dict[str, str]):
        aliases = self.topology.aliases()  # the same gazetteer as the original method
        for camera_id, name in cameras.items():
            aliases.setdefault(norm(name), camera_id)
        text = name_cameras(text, cameras)
        route, without_route = take_route(text, aliases, cameras)
        pair = parse_relation(RuleBasedParser(aliases, list(cameras)), text, now)
        if pair is not None:
            if route:
                pair.notes.append("Chưa kết hợp được quan hệ giữa hai đối tượng với thứ tự camera; đã tìm ở tất cả camera trong câu hỏi.")
            return pair
        turn, rest = take_turn(without_route)
        if turn is None and not route:
            return parse(self, text, now, cameras)
        parsed = DualParsedQuery.model_validate(parse(self, rest, now, cameras).model_dump())
        parsed._turn = turn
        if route:
            parsed._route = parsed.filters.cameras = route
            parsed.intent = "trace" if parsed.intent == "search" else parsed.intent  # the UI offers "Xem lộ trình"
            parsed.notes.append(f"Thứ tự camera: {' → '.join(cameras.get(c, c) for c in route)}.")
        return parsed

    QueryUnderstanding.parse = _parse


# -------------------------------------------------------------------------------------------------------------- search
def scope_of(service: Any, q: SearchState, parsed: DualParsedQuery, runs: list[str]) -> Scope:
    cameras = list(parsed.filters.cameras)
    if q.camera != "all":
        if cameras and q.camera not in cameras:
            parsed.notes.append(f"Bộ lọc camera {q.camera} không khớp vị trí trong câu hỏi.")
            runs = []
        cameras = [q.camera]
    window = parsed.filters.time_range
    time_from, time_to = (parse_iso(v) for v in window) if window else (None, None)
    return Scope(runs, cameras, time_from, time_to, lambda rows: service._apply_ui_filters(q, rows), parsed.intent == "count")


def _form(q: SearchState) -> tuple[str, ...]:
    return q.query, q.camera, q.date, q.start, q.end


def by_turn(session: Any, parsed: DualParsedQuery, tracks: list, scores: dict[str, float]) -> tuple[list, dict[str, float]]:
    """"xe máy rẽ trái": one object, no relation. The turn of MVR's motion module is a filter here."""
    turn, T = parsed._turn, store.TrackBoxesRow
    turns = dict(session.execute(select(T.track_id, T.turn).where(T.track_id.in_([t.id for t in tracks]))).all())
    kept = [t for t in tracks if turns.get(t.id) == turn]
    unknown = sum(turns.get(t.id) is None for t in tracks)
    parsed.notes.append(f"Lọc theo hướng đi “{TURN_LABELS_VI[turn]}”." + (f" Bỏ qua {unknown} đối tượng chưa xác định được hướng." if unknown else ""))
    return kept, {t.id: scores[t.id] for t in kept if t.id in scores}


def install_search() -> None:
    from trafficlens.services.search_service import SearchService

    prepare, text_candidates, execute = SearchService.prepare, SearchService._text_candidates, SearchService.execute
    rerank_images = SearchService._rerank_image_candidates

    def _rerank_image_candidates(self, session, q, tracks, scores, prepared):
        reference = TrackRepository(session).get(q.reference_id or "")
        kind = reference.vehicle_type if reference else prepared.image_vehicle_type
        branch = branch_of(kind)
        index = getattr(self.ctx.vectors, "dual", None)
        enriched = dict(scores)
        if branch and index and tracks:
            query = prepared.image_description.get("dual") or {}
            query_vectors = query.get("vectors") or {}
            for name in (CLIP, REID):
                if reference:
                    features, encoder, _ = index.reid_features(branch, reference.id, name)
                else:
                    features = [query_vectors[name]] if name in query_vectors else []
                    encoder = query.get("encoder")
                # Re-ID spaces are checkpoint-specific. A vector from another
                # checkpoint must never be treated as compatible appearance evidence.
                if len(features) == 0 or (name == REID and not encoder):
                    continue
                similarities = index.similarities(branch, name, features, [t.id for t in tracks],
                                                  encoder=encoder if name == REID else None)
                if name == REID and similarities:
                    # Use the same baseline for legacy candidates and candidates
                    # with a compatible checkpoint; do not mix two CLIP crop spaces.
                    enriched = dict(scores)
                for track_id, matrix in similarities.items():
                    similarity = float(np.mean(np.max(matrix, axis=1)))
                    weight = self.ctx.settings.image_reid_weight if name == REID else 1.0
                    enriched[track_id] = (1 - weight) * enriched.get(track_id, 0.0) + weight * similarity
        return rerank_images(self, session, q, tracks, enriched, prepared)

    def find(self, q: SearchState, parsed: DualParsedQuery, runs: list[str]) -> Answer:
        return self.dual.run(parsed._relation, scope_of(self, q, parsed, runs))

    @functools.wraps(prepare)
    def _prepare(self, image_b64=None):
        prepared = prepare(self, image_b64)
        parsed = prepared.parsed
        if getattr(parsed, "_relation", None) is not None:  # the slow part, still outside the global lock
            with self.ctx.db.session() as session:
                q = SearchState.model_validate(DocumentRepository(session).get("search") or {})
                runs = self._searchable_runs(session)
            parsed._answer = (_form(q), find(self, q, parsed, runs))
        return prepared

    @functools.wraps(text_candidates)
    def _text_candidates(self, session, q, parsed, searchable, prepared=None):
        if getattr(parsed, "_relation", None) is None:
            tracks, scores = text_candidates(self, session, q, parsed, searchable, prepared)
            return by_turn(session, parsed, tracks, scores) if getattr(parsed, "_turn", None) else (tracks, scores)
        if parsed._answer is None or parsed._answer[0] != _form(q):  # the form changed after prepare()
            parsed._answer = (_form(q), find(self, q, parsed, searchable))
        answer: Answer = parsed._answer[1]
        parsed.notes.extend(n for n in answer.notes if n not in parsed.notes)
        if parsed.intent == "trace" and answer.no_anchor:
            parsed.intent = "search"  # the first of the fallback list need not be the vehicle that was meant
            parsed.notes.append("Chưa truy vết vì không tìm thấy cặp đối tượng nào.")
        scores = answer.scores
        rows = TrackRepository(session).get_many(scores)
        return [rows[i] for i in scores if i in rows], scores

    @functools.wraps(execute)
    def _execute(self, session, add_history, prepared=None):
        parsed = execute(self, session, add_history, prepared)
        found = getattr(parsed, "_answer", None)
        document = None
        if found is not None:
            docs = DocumentRepository(session)
            shown = set((docs.get("search") or {}).get("snapshotIds", []))
            document = payload(self.dual, found[1], len(found[1].scores), shown)
        DocumentRepository(session).put(DOCUMENT, document)
        return parsed

    SearchService.prepare, SearchService._text_candidates, SearchService.execute = _prepare, _text_candidates, _execute
    SearchService._rerank_image_candidates = _rerank_image_candidates


def payload(search: PairSearch, answer: Answer, limit: int, shown: set[str] | None = None) -> dict[str, Any]:
    r = answer.relation
    results = search.describe(answer, limit)
    return {
        "relation": {"type": r.relation, "subject": _slots(r.subject), "anchor": _slots(r.anchor)},
        "noAnchor": answer.no_anchor, "total": len(answer.scores), "latencyMs": answer.milliseconds, "notes": answer.notes,
        "results": results if shown is None else [x for x in results if x["subject"]["trackId"] in shown],
    }


def _slots(s: Any) -> dict[str, Any]:
    return {"text": s.text, "vehicleType": list(s.types), "color": list(s.colours), "plate": s.plate, "motion": s.motion,
            "activity": s.activity, "direction": s.direction, "turn": s.turn}


# ------------------------------------------------------------------------------------------------------------- results
def install_results() -> None:
    """The result cards show the pair: its moment, its picture and "… · cạnh ô tô màu xanh dương"."""
    from trafficlens.services.results import ResultMapper

    load, boxes = ResultMapper.load, ResultMapper.boxes

    @functools.wraps(boxes)
    def _boxes(self, session, track):
        # Existing dualbranch results already retain every box, including old runs.
        row = session.get(store.TrackBoxesRow, track.id)
        if row is None:
            return boxes(self, session, track)
        from .continuity import continued_boxes
        return continued_boxes(self.ctx, session, track, row)

    @functools.wraps(load)
    def _load(self, session, ids, scores):
        results = load(self, session, ids, scores)
        document = DocumentRepository(session).get(DOCUMENT)
        if not document or document["noAnchor"]:
            return results
        pairs = {p["subject"]["trackId"]: p for p in document["results"]}
        relation = document["relation"]["type"]
        for result in results:
            pair = pairs.get(result.id)
            if pair:
                title = pair["anchor"]["title"]
                result.title = f"{result.title} · {relation} {title[:1].lower()}{title[1:]}"
                result.offset = pair["subject"]["offsetMs"] / 1000
                result.time = pair["time"]
                result.thumbnail_url = pair["evidenceUrl"]
        return results

    ResultMapper.load = _load
    ResultMapper.boxes = _boxes


# ----------------------------------------------------------------------------------------------------------- container
def install_container(settings: DualSettings) -> None:
    from trafficlens.api.container import Container

    build = Container.build.__func__

    @functools.wraps(build)
    def _build(cls, s, **kwargs):
        container = build(cls, s, **kwargs)
        ctx = container.ctx
        store.attach(ctx.vectors, store.BranchIndex(store.connect(ctx.vectors, s.qdrant_url), settings.collections, s.vector_dim, settings.encoder_dim))
        container.search.dual = PairSearch(ctx, settings)
        container.search.route = RouteSearch(ctx, container.trace.linker)
        container.evidence = Evidence(ctx)
        return container

    Container.build = classmethod(_build)
