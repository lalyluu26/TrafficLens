"""Hybrid search (thesis section 2.6.3): attribute pre-filtering in PostgreSQL, semantic ranking in Qdrant.

Query plan for one ``search.execute``:
1. understand the question → ``ParsedQuery`` (intent + slots + open description);
2. pre-filter tracks by camera / object type / colour / plate / time window / motion state / activity
   (e.g. "xe buýt dừng trạm", "người đứng chờ xe buýt"), restricted to searchable
   runs (Streaming: indexed part; Offline: only once complete — same rule as the prototype);
3. if an open description remains, embed it with multilingual CLIP and rank the pre-filtered tracks in
   Qdrant (pre-filtering by track id payload); otherwise rank by attribute confidence;
4. apply the UI filters (camera, date, hour range), grouping and the snapshot.
"""

from __future__ import annotations

from ..core.performance import emit, timed

import base64
import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ..core.errors import DomainError, ServiceUnavailableError
from ..core.util import iso, parse_iso, uid, utcnow
from ..db.models import HistoryRow, RunRow, TrackRow
from ..domain import rules
from ..domain.rules import MSG
from ..domain.vocabulary import MOTION_QUERY, PERSON_MOTION_ACTIVITIES
from ..infra.vectors import VectorFilter
from ..nlq.parser import plate_distance
from ..nlq.understanding import QueryUnderstanding
from ..repositories.catalog import CameraRepository, SourceRepository
from ..repositories.library import DocumentRepository, HistoryRepository
from ..repositories.tracks import TrackQuery, TrackRepository
from ..schemas.state import ParsedQuery, SearchState, SearchStats
from .context import AppContext
from .results import default_score
from ..ai.appearance import detail_features, verified_detail_similarity

logger = logging.getLogger(__name__)


@dataclass
class PreparedQuery:
    """Slow, read-only query preparation (parsing and text/image embedding), computed WITHOUT the global
    state lock so that pipeline progress and other commands are not blocked while the AI service answers."""

    mode: str
    query: str
    started: float
    image_name: str = ""
    reference_id: str | None = None
    parsed: ParsedQuery | None = None
    vector: list[float] | None = None
    image_vehicle_type: str | None = None
    image_color: str | None = None
    image_description: dict[str, Any] = field(default_factory=dict)
    image_scores: dict[str, float] = field(default_factory=dict)
    image_scope: tuple[str, ...] = ()
    embed_failed: bool = False
    notes: list[str] = field(default_factory=list)


class SearchService:
    def __init__(self, ctx: AppContext, understanding: QueryUnderstanding) -> None:
        self.ctx = ctx
        self.understanding = understanding
        self.tz = ZoneInfo(ctx.settings.timezone)

    # ------------------------------------------------------------------ public API
    @timed("search", "prepare")
    def prepare(self, image_b64: str | None = None) -> PreparedQuery:
        """Run outside the lock: validate and embed the text description or uploaded image."""
        started = time.perf_counter()
        with self.ctx.db.session() as session:
            q = SearchState.model_validate(DocumentRepository(session).get("search") or {})
            names = CameraRepository(session).names()
        self._validate(q)
        prepared = PreparedQuery(
            mode=q.mode, query=q.query, started=started,
            image_name=q.image_name, reference_id=q.reference_id,
        )
        if q.mode != "text":
            return self.prepare_image(q, image_b64, started)
        prepared.parsed = self.understanding.parse(q.query, datetime.now(self.tz), names)
        if prepared.parsed.semantic_text:
            try:
                prepared.vector = self.ctx.ai.embed_text([prepared.parsed.semantic_text])[0]
            except ServiceUnavailableError as exc:
                prepared.embed_failed = True
                logger.warning("%s", exc.message)
        return prepared

    def prepare_image(self, q: SearchState, image_b64: str | None, started: float | None = None) -> PreparedQuery:
        """Read-only image query, also used by the labelled offline evaluation tool.

        No search document, history, tracker or index is changed here. All slow work
        must run before execute() takes the global state lock.
        """
        self._validate(q)
        prepared = PreparedQuery(q.mode, q.query, started if started is not None else time.perf_counter(),
                                 image_name=q.image_name, reference_id=q.reference_id,
                                 image_scope=(q.camera, q.date, q.start, q.end))
        if not q.reference_id:
            if not image_b64:
                raise DomainError("Chọn lại ảnh từ máy để tìm kiếm.")
            try:
                description = self.ctx.ai.describe_image(image_b64)
                prepared.vector = description["vector"]
                prepared.image_vehicle_type = description["vehicleType"]
                prepared.image_color = description.get("color")
                prepared.image_description = description
            except ValueError as exc:
                raise DomainError(str(exc)) from exc
        with self.ctx.db.session() as session:
            candidates, scores = self._similar_candidates(session, q, self._searchable_runs(session), prepared)
            prepared.image_scores = self._rerank_image_candidates(session, q, candidates, scores, prepared)
        return prepared

    @timed("search", "execute")
    def execute(self, session: Session, add_history: bool, prepared: PreparedQuery | None = None) -> ParsedQuery | None:
        started = time.perf_counter()
        docs = DocumentRepository(session)
        q = SearchState.model_validate(docs.get("search") or {})
        self._validate(q)
        if prepared is not None and (prepared.mode, prepared.query, prepared.image_name, prepared.reference_id) != (
            q.mode, q.query, q.image_name, q.reference_id
        ):
            prepared = None  # the question changed in between: fall back to the in-lock path
        if prepared is not None and q.mode == "image" and prepared.image_scope != (q.camera, q.date, q.start, q.end):
            raise DomainError("Bộ lọc đã thay đổi trong lúc tìm ảnh. Bấm Tìm kiếm lại.")
        if prepared is not None:
            started = prepared.started

        searchable = self._searchable_runs(session)
        parsed: ParsedQuery | None = None
        scores: dict[str, float]
        if q.mode == "text":
            if prepared is not None and prepared.parsed is not None:
                parsed = prepared.parsed
            else:
                parsed = self.understanding.parse(q.query, datetime.now(self.tz), CameraRepository(session).names())
            candidates, scores = self._text_candidates(session, q, parsed, searchable, prepared)
            if parsed.relation is not None and candidates:
                candidates, scores = self._apply_relation(session, parsed, candidates, scores, searchable)
        else:
            candidates, scores = self._similar_candidates(session, q, searchable, prepared)
            if prepared is not None:
                scores = {t.id: prepared.image_scores.get(t.id, scores.get(t.id, 0.0)) for t in candidates}
            minimum = self.ctx.settings.image_min_score
            if minimum is not None:
                candidates = [t for t in candidates if scores.get(t.id, -1.0) >= minimum]

        candidates = self._apply_ui_filters(q, candidates)
        stats = self._stats(candidates)
        ranked = sorted(candidates, key=lambda t: (-scores.get(t.id, 0.0), -t.best_time.timestamp()))
        if q.group:
            ranked = self._group(ranked, by_identity=q.mode == "image")
        ranked = ranked[: (parsed.limit if parsed and parsed.intent == "search" else self.ctx.settings.search_limit)]

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        emit(component="search", operation="query_total", duration_ms=elapsed_ms, clock="perf_counter",
             input_count=1, unit="requests", status="ok",
             boundary="prepare/execute start through ranking; excludes state commit/HTTP response")
        self.ctx.metrics.record_search(elapsed_ms)
        now = utcnow()
        q.snapshot_ids = [t.id for t in ranked]
        q.executed = True
        q.page = 1
        q.last_searched = iso(now)
        q.parsed = parsed
        q.stats = stats
        q.has_new_results = False
        q.latency_ms = elapsed_ms
        docs.put("search", q.to_json_dict())
        docs.put(
            "search_internal",
            {
                "scores": {t.id: round(scores.get(t.id, 0.0), 4) for t in ranked},
                "executedAt": iso(now),
                "criteria": self._criteria(q, parsed),
            },
        )
        if add_history:
            HistoryRepository(session).add(
                HistoryRow(
                    id=uid("h"),
                    time=now,
                    payload={
                        "mode": q.mode,
                        "query": q.query,
                        "camera": q.camera,
                        "date": q.date,
                        "start": q.start,
                        "end": q.end,
                        "imageName": q.image_name,
                        "referenceId": q.reference_id,
                    },
                )
            )
        logger.info("Search '%s' → %s results in %s ms", q.query if q.mode == "text" else q.reference_id, len(ranked), elapsed_ms)
        return parsed

    def scores(self, session: Session) -> dict[str, float]:
        return dict((DocumentRepository(session).get("search_internal") or {}).get("scores", {}))

    def has_new_results(self, session: Session) -> bool:
        internal = DocumentRepository(session).get("search_internal")
        if not internal or not internal.get("executedAt"):
            return False
        criteria = internal.get("criteria") or {}
        query = TrackQuery(
            camera_ids=criteria.get("cameras", []),
            vehicle_types=criteria.get("types", []),
            colors=criteria.get("colors", []),
            motions=criteria.get("motions", []),
            activities=criteria.get("activities", []),
            created_after=parse_iso(internal["executedAt"]),
            run_ids=self._searchable_runs(session),
            limit=1,
        )
        return bool(TrackRepository(session).query(query))

    def forget_run(self, session: Session, run_id: str) -> None:
        """Reset of a run: drop its results from the snapshot (``stream.reset`` in the prototype)."""
        docs = DocumentRepository(session)
        q = SearchState.model_validate(docs.get("search") or {})
        prefix = rules.result_prefix(run_id)
        q.snapshot_ids = [i for i in q.snapshot_ids if not i.startswith(prefix)]
        if q.reference_id and q.reference_id.startswith(prefix):
            q.reference_id = None
            q.image_name = ""
            q.executed = False
        docs.put("search", q.to_json_dict())

    # ------------------------------------------------------------------ planning
    @staticmethod
    def _validate(q: SearchState) -> None:
        if q.mode == "text" and not q.query.strip():
            raise DomainError(MSG["query_required"])
        if q.mode == "image" and not q.image_name and not q.reference_id:
            raise DomainError(MSG["image_required"])
        if q.start and q.end and q.start > q.end:
            raise DomainError(MSG["time_order"])

    @staticmethod
    def _searchable_runs(session: Session) -> list[str]:
        out: list[str] = []
        durations = SourceRepository(session).durations()
        for run in session.query(RunRow).all():
            if run.status == "waiting" or run.indexed < 1:
                continue
            if run.mode == "offline" and not rules.is_complete(run, durations.get(run.source_id)):
                continue
            out.append(run.id)
        return out

    def _text_candidates(
        self,
        session: Session,
        q: SearchState,
        parsed: ParsedQuery,
        searchable: list[str],
        prepared: PreparedQuery | None = None,
    ) -> tuple[list[TrackRow], dict[str, float]]:
        f = parsed.filters
        cameras = list(f.cameras)
        if q.camera != "all":
            if cameras and q.camera not in cameras:
                parsed.notes.append(f"Bộ lọc camera {q.camera} không khớp vị trí trong câu hỏi.")
                return [], {}
            cameras = [q.camera]
        plate_like = None
        if f.plate and ("*" in f.plate or len(f.plate) < 7):
            plate_like = "%" + f.plate.replace("*", "%").strip("%") + "%"
        time_from = time_to = None
        if f.time_range:
            time_from, time_to = (parse_iso(v) for v in f.time_range)
        motions, activities = _motion_filters(f.vehicle_type, f.motion, f.activity)
        query = TrackQuery(
            camera_ids=cameras,
            vehicle_types=f.vehicle_type,
            colors=f.color,
            motions=motions,
            activities=activities,
            plate_like=plate_like,
            time_from=time_from,
            time_to=time_to,
            run_ids=searchable,
            limit=5000,
        )
        repository = TrackRepository(session)
        tracks = repository.query(query)
        if not tracks and f.activity == "waiting_bus":
            # Nobody stood still while a bus was stopped: show the people standing still instead.
            query.activities = list(PERSON_MOTION_ACTIVITIES["stopped"])
            tracks = repository.query(query)
            if tracks:
                parsed.notes.append(
                    "Chưa thấy người đứng đúng lúc có xe buýt dừng; hiển thị những người đang đứng."
                )
        if f.direction:
            tracks = [t for t in tracks if t.direction == f.direction]
        scores = {t.id: default_score(t) for t in tracks}
        if f.plate and plate_like is None:
            # Exact plate first, then one-character OCR confusions ("tìm gần đúng").
            distance = {t.id: plate_distance(t.plate, f.plate) for t in tracks if t.plate}
            tracks = [t for t in tracks if distance.get(t.id, 9) <= 1]
            scores = {t.id: (1.0 - 0.2 * distance[t.id]) * max(t.plate_conf, 0.5) for t in tracks}
        if parsed.semantic_text and tracks:
            if self.ctx.settings.embedding_backend == "reid":
                # In Re-ID mode the vector collection stores fine-tuned vehicle appearance vectors
                # (OSNet/MobileNetV2), not CLIP text vectors; attribute filters still apply.
                parsed.notes.append(
                    "Đang dùng vector Re-ID (OSNet/MobileNetV2) nên phần mô tả mở không xếp hạng ngữ nghĩa; hiển thị theo thuộc tính."
                )
                return tracks, scores
            unavailable = "AI service chưa sẵn sàng; chỉ lọc theo thuộc tính, chưa xếp hạng ngữ nghĩa."
            if prepared is not None and prepared.vector is not None:
                vector = prepared.vector
            elif prepared is not None and prepared.embed_failed:
                parsed.notes.append(unavailable)
                return tracks, scores
            else:
                try:
                    vector = self.ctx.ai.embed_text([parsed.semantic_text])[0]
                except ServiceUnavailableError as exc:
                    parsed.notes.append(unavailable)
                    logger.warning("%s", exc.message)
                    return tracks, scores
            hits = self.ctx.vectors.search(
                vector, VectorFilter(track_ids=[t.id for t in tracks]), limit=min(len(tracks), 1000)
            )
            min_score = self.ctx.settings.semantic_min_score
            semantic = {h.track_id: h.score for h in hits if h.score >= min_score}
            if not semantic:
                parsed.notes.append("Không có kết quả đủ giống phần mô tả; hiển thị theo thuộc tính.")
                return tracks, scores
            tracks = [t for t in tracks if t.id in semantic]
            scores = semantic
        return tracks, scores

    @staticmethod
    def _relation_points(path: Any) -> list[tuple[int, float, float, float | None, float | None]]:
        points: list[tuple[int, float, float, float | None, float | None]] = []
        if not isinstance(path, list):
            return points
        for item in path:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                try:
                    t, x, y = int(item[0]), float(item[1]), float(item[2])
                    if len(item) >= 5 and float(item[3]) > 0 and float(item[4]) > 0:
                        points.append((t, x, y, float(item[3]), float(item[4])))
                    else:
                        points.append((t, x, y, None, None))
                except (TypeError, ValueError):
                    continue
        points.sort(key=lambda p: p[0])
        return points

    def _points_next_to(self, a, b) -> bool:
        """Box-aware proximity for one timestamp pair; falls back to center distance for old paths."""
        _, ax, ay, aw, ah = a
        _, bx, by, bw, bh = b
        if aw is not None and ah is not None and bw is not None and bh is not None:
            gap_x = max(0.0, abs(ax - bx) - (aw + bw) / 2.0)
            gap_y = max(0.0, abs(ay - by) - (ah + bh) / 2.0)
            if math.hypot(gap_x, gap_y) > float(self.ctx.settings.relation_max_gap):
                return False
            overlap_y = max(0.0, min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
            ratio = overlap_y / max(min(ah, bh), 1e-6)
            return ratio >= float(self.ctx.settings.relation_min_vertical_overlap)
        return math.hypot(ax - bx, ay - by) <= float(self.ctx.settings.relation_max_distance)

    def _paths_next_to(self, pa, pb) -> bool:
        """True if two path sequences are consistently close at overlapping timestamps."""
        if not pa or not pb:
            return False
        tol = int(self.ctx.settings.relation_time_tolerance_ms)
        need = max(1, int(self.ctx.settings.relation_min_matches))
        min_ratio = float(self.ctx.settings.relation_min_overlap_ratio)
        i = j = matches = overlap = 0
        while i < len(pa) and j < len(pb):
            ta = pa[i][0]
            tb = pb[j][0]
            if ta < tb - tol:
                i += 1
                continue
            if tb < ta - tol:
                j += 1
                continue
            overlap += 1
            if self._points_next_to(pa[i], pb[j]):
                matches += 1
            if ta <= tb:
                i += 1
            else:
                j += 1
        if matches < need or overlap == 0:
            return False
        return (matches / overlap) >= min_ratio - 1e-9

    def _apply_relation(
        self,
        session: Session,
        parsed: ParsedQuery,
        tracks: list[TrackRow],
        scores: dict[str, float],
        searchable: list[str],
    ) -> tuple[list[TrackRow], dict[str, float]]:
        """Keep anchor tracks that have a target track in the same run/camera close beside them."""
        relation = parsed.relation
        assert relation is not None
        tf = relation.target
        plate_like = None
        if tf.plate and ("*" in tf.plate or len(tf.plate) < 7):
            plate_like = "%" + tf.plate.replace("*", "%").strip("%") + "%"
        time_from = time_to = None
        if tf.time_range:
            time_from, time_to = (parse_iso(v) for v in tf.time_range)
        motions, activities = _motion_filters(tf.vehicle_type, tf.motion, tf.activity)
        target_query = TrackQuery(
            camera_ids=list(tf.cameras),
            vehicle_types=list(tf.vehicle_type),
            colors=list(tf.color),
            motions=motions,
            activities=activities,
            plate_like=plate_like,
            time_from=time_from,
            time_to=time_to,
            run_ids=searchable,
            limit=5000,
        )
        targets = TrackRepository(session).query(target_query)
        if tf.direction:
            targets = [t for t in targets if t.direction == tf.direction]
        if tf.plate and plate_like is None:
            targets = [t for t in targets if t.plate and plate_distance(t.plate, tf.plate) <= 1]
        # Precompute path points once (avoids reparsing geometry for every candidate pair).
        by_run: dict[str, list[tuple[TrackRow, list[tuple[int, float, float, float | None, float | None]]]]] = defaultdict(list)
        for track in targets:
            points = self._relation_points(track.path)
            if points:
                by_run[track.run_id].append((track, points))

        kept: list[TrackRow] = []
        pairs = 0
        for anchor in tracks:
            anchor_points = self._relation_points(anchor.path)
            if not anchor_points:
                continue
            matched = False
            for target, target_points in by_run.get(anchor.run_id, []):
                if target.id == anchor.id:
                    continue
                if self._paths_next_to(anchor_points, target_points):
                    matched = True
                    pairs += 1
                    break
            if matched:
                kept.append(anchor)
        if kept:
            parsed.notes.append(
                f"Đã lọc theo quan hệ bên cạnh: {len(kept)} đối tượng chính có đối tượng đi kèm gần bên."
            )
        else:
            parsed.notes.append("Không tìm thấy cặp đối tượng nào thỏa quan hệ bên cạnh.")
        return kept, {t.id: scores.get(t.id, 0.0) for t in kept}

    def _similar_candidates(
        self, session: Session, q: SearchState, searchable: list[str], prepared: PreparedQuery | None = None
    ) -> tuple[list[TrackRow], dict[str, float]]:
        reference = TrackRepository(session).get(q.reference_id or "")
        vector = self.ctx.vectors.vector_of(q.reference_id or "") if reference else None
        vehicle_type = reference.vehicle_type if reference else None
        color = reference.color if reference else None
        if not q.reference_id:
            vector = prepared.vector if prepared else None
            if vector is None:
                raise DomainError("Chọn lại ảnh từ máy để tìm kiếm.")
            vehicle_type, color = prepared.image_vehicle_type, prepared.image_color
            if not vehicle_type:
                raise DomainError("Chưa xác định rõ loại đối tượng. Chọn ảnh cận cảnh một đối tượng.")
        elif reference is None or vector is None:
            raise DomainError("Khung hình tham chiếu không còn trong chỉ mục.")
        if not searchable:
            return [], {}
        # SQL is authoritative for type/camera/time, including when vector payloads
        # are stale. Unknown/wrong colour must not delete the correct identity.
        eligible = TrackRepository(session).query(TrackQuery(
            run_ids=searchable, camera_ids=[q.camera] if q.camera != "all" else [],
            vehicle_types=[vehicle_type] if vehicle_type else [], limit=None,
        ))
        eligible = [t for t in self._apply_ui_filters(q, eligible) if reference is None or t.id != reference.id]
        if not eligible:
            return [], {}
        flt = VectorFilter(track_ids=[t.id for t in eligible])
        limit = min(len(eligible), max(self.ctx.settings.search_limit, self.ctx.settings.image_candidate_limit))
        hits = self.ctx.vectors.search(vector, flt, limit=limit)
        tracks = {t.id: t for t in eligible}
        kept = [tracks[h.track_id] for h in hits if h.track_id in tracks]
        ids = {t.id for t in kept}
        return kept, {h.track_id: h.score for h in hits if h.track_id in ids}

    def _rerank_image_candidates(self, session, q, tracks, scores, prepared) -> dict[str, float]:
        """Weak colour evidence and verified local detail; unavailable evidence is neutral.

        Overlays can replace the incoming appearance scores with compatible per-shot
        or trained Re-ID scores before calling this method. No raw images enter state/history.
        """
        description = prepared.image_description
        reference = TrackRepository(session).get(q.reference_id or "")
        color = reference.color if reference else prepared.image_color
        color_conf = reference.color_conf if reference else description.get("colorConf", 0.0)
        query_image = None
        if description.get("cropB64"):
            query_image = cv2.imdecode(np.frombuffer(base64.b64decode(description["cropB64"]), np.uint8), cv2.IMREAD_COLOR)
        elif reference and reference.thumbnail_key:
            query_image = self._thumbnail(reference)
        query_features = detail_features(query_image) if query_image is not None else None
        ranked = dict(scores)
        for track in tracks:
            score = ranked.get(track.id, 0.0)
            if color and track.color and color_conf >= 0.4 and track.color_conf >= 0.4:
                weight = self.ctx.settings.image_color_weight * min(color_conf, track.color_conf)
                score += weight if color == track.color else -weight
            if query_features is not None and track.thumbnail_key and self.ctx.settings.image_detail_weight:
                candidate = self._thumbnail(track)
                detail = verified_detail_similarity(query_features, detail_features(candidate)) if candidate is not None else None
                if detail is not None:
                    weight = self.ctx.settings.image_detail_weight
                    score = (1.0 - weight) * score + weight * max(score, detail)
            ranked[track.id] = min(1.0, max(-1.0, float(score)))
        return ranked

    def _thumbnail(self, track):
        try:
            data = self.ctx.store.read_bytes(track.thumbnail_key)
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error):
            logger.warning("Image reranking: thumbnail unavailable for %s", track.id)
            return None

    def _apply_ui_filters(self, q: SearchState, tracks: list[TrackRow]) -> list[TrackRow]:
        """Date / hour filters of the search form, applied on the event time in Asia/Ho_Chi_Minh."""

        def local(t: TrackRow) -> datetime:
            return t.best_time.astimezone(self.tz)

        out = tracks
        if q.date:
            out = [t for t in out if local(t).strftime("%Y-%m-%d") == q.date]
        if q.start:
            out = [t for t in out if local(t).strftime("%H:%M") >= q.start]
        if q.end:
            out = [t for t in out if local(t).strftime("%H:%M") <= q.end]
        return out

    @staticmethod
    def _group(tracks: list[TrackRow], by_identity: bool = False) -> list[TrackRow]:
        """"Gộp các khung hình gần nhau": one result per vehicle look-alike within 24 s of the same run."""
        seen: set[tuple[Any, ...]] = set()
        out: list[TrackRow] = []
        for t in tracks:
            key = ((t.camera_id, t.source_id, t.global_id or t.id, t.best_offset_ms // 24000) if by_identity else
                   (t.run_id, t.vehicle_type, t.color, t.plate, t.motion, t.best_offset_ms // 24000))
            if key in seen:
                continue
            seen.add(key)
            out.append(t)
        return out

    @staticmethod
    def _stats(tracks: list[TrackRow]) -> SearchStats:
        stats = SearchStats(total=len(tracks))
        for t in tracks:
            stats.by_camera[t.camera_id] = stats.by_camera.get(t.camera_id, 0) + 1
            stats.by_vehicle_type[t.vehicle_type] = stats.by_vehicle_type.get(t.vehicle_type, 0) + 1
            if t.color:
                stats.by_color[t.color] = stats.by_color.get(t.color, 0) + 1
        return stats

    @staticmethod
    def _criteria(q: SearchState, parsed: ParsedQuery | None) -> dict[str, Any]:
        cameras = [q.camera] if q.camera != "all" else (parsed.filters.cameras if parsed else [])
        f = parsed.filters if parsed else None
        motions, activities = _motion_filters(f.vehicle_type, f.motion, f.activity) if f else ([], [])
        return {
            "cameras": cameras,
            "types": f.vehicle_type if f else [],
            "colors": f.color if f else [],
            "motions": motions,
            "activities": activities,
        }


def _motion_filters(types: list[str], motion: str | None, activity: str | None) -> tuple[list[str], list[str]]:
    """Stored motions / activities that answer the question. Vehicles: a stop-and-go track satisfies both
    "đang chạy" and "đang dừng". People only: their activity (walking / standing / waiting for a bus)."""
    if activity:
        return [], [activity]
    if motion and types == ["person"]:
        return [], list(PERSON_MOTION_ACTIVITIES[motion])
    return list(MOTION_QUERY.get(motion or "", ())), []

