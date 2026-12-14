"""One full-frame search path for UI commands, history and saved evidence."""
from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.performance import timed
from ..core.errors import ConflictError, DomainError
from ..core.util import iso, parse_iso, uid, utcnow
from ..db.models import HistoryRow, KeyframeRow
from ..domain import rules
from ..domain.rules import MSG
from ..repositories.library import DocumentRepository, HistoryRepository
from ..retrieval.indexing import searchable_runs
from ..retrieval.search import Filters, FrameSearch, TextQuery
from ..schemas.state import ParsedQuery, SearchState, SearchStats
from .context import AppContext


def criteria(q):
    return (q.mode, q.query, q.image_name, q.reference_id, q.camera, q.date, q.start, q.end, q.group, q.options)


@dataclass
class PreparedQuery:
    query: SearchState
    started: float
    hits: list[dict]
    parsed: ParsedQuery | None = None


class SearchService:
    def __init__(self, ctx: AppContext):
        self.ctx = ctx
        self.frames = FrameSearch(ctx)

    @timed("search", "prepare")
    def prepare(self, image_b64=None, media=None):
        started = time.perf_counter()
        with self.ctx.db.session() as session:
            q = SearchState.model_validate(DocumentRepository(session).get("search") or {})
        self._validate(q)
        opts = q.options
        filters = Filters(videos=[opts.video_id] if opts.video_id else [])
        if q.mode != "text":
            if q.reference_id and q.mode == "image":
                hits = self.frames.visual([], opts.top_k, ui=q, reference=q.reference_id, filters=filters)
            else:
                try:
                    data = media if media is not None else base64.b64decode(image_b64 or "", validate=True)
                except ValueError as exc:
                    raise DomainError("Không đọc được tệp truy vấn.") from exc
                hits, _ = self.frames.media_search(data, q.mode, opts.top_k, ui=q, filters=filters,
                                                  verify=q.mode == "video" and opts.verify,
                                                  pixel=q.mode == "video" and opts.pixel)
            return PreparedQuery(q, started, hits)

        value = re.sub(r"^\s*(?:cảnh|canh|scene)\s*:\s*", "", q.query, flags=re.I)
        parts = re.split(r"\s*(?:=>|→)\s*", value)
        if opts.next_query.strip():
            parts.append(opts.next_query)
        if len(parts) > 2 or not all(p.strip() for p in parts):
            raise DomainError("Chọn tối đa hai cảnh, mỗi cảnh cần có mô tả.")
        second = parts[1] if len(parts) == 2 else ""
        try:
            query = TextQuery(
                query=parts[0], next_query=second, top_k=opts.top_k, mode="temporal" if second else "text",
                temporal={"min_gap_seconds": opts.min_gap, "max_gap_seconds": opts.max_gap,
                          "neighborhood_seconds": opts.radius, "neighborhood_weight": opts.weight} if second else None,
                filters=Filters(videos=filters.videos, ocr=opts.ocr or None, asr=opts.asr or None,
                                objects=opts.objects or None),
                translate_vi=opts.translate_vi, expand=opts.expand, models=opts.models,
                weights=opts.weights, collections=opts.collections,
            )
        except ValidationError as exc:
            raise DomainError("Kiểm tra mô tả, bộ lọc, trọng số và khoảng thời gian của hai cảnh.") from exc
        hits, info = self.frames.text_search(query, ui=q)
        parsed = ParsedQuery(semantic_text=" → ".join(scene["encoded_text"] for scene in info["scenes"]),
                             limit=opts.top_k, parser="dfn5b")
        for scene in info["scenes"]:
            if scene["fallback"]:
                parsed.notes.append("Không mở rộng được truy vấn. Đã dùng mô tả ban đầu.")
            if scene.get("filters", {}).get("unprocessed_candidates"):
                parsed.notes.append("Một số khung hình thiếu metadata nên đã được loại khỏi kết quả.")
        if second and hits:
            parsed.notes.append(f"Cặp tốt nhất ở giây {hits[0]['entity']['time']:g} và "
                                f"{hits[0]['temporal']['next']['entity']['time']:g}.")
        return PreparedQuery(q, started, hits, parsed)

    @timed("search", "execute")
    def execute(self, session: Session, add_history: bool, prepared: PreparedQuery):
        docs = DocumentRepository(session)
        q = SearchState.model_validate(docs.get("search") or {})
        if criteria(prepared.query) != criteria(q):
            raise ConflictError("Điều kiện tìm kiếm vừa thay đổi. Vui lòng tìm lại.")
        valid = set(session.scalars(select(KeyframeRow.id).where(
            KeyframeRow.id.in_([h["id"] for h in prepared.hits]),
            KeyframeRow.run_id.in_([run.id for run in searchable_runs(session)])
        )))
        stats = SearchStats(total=0)
        seen, scores, details = set(), {}, {}
        for hit in prepared.hits:
            if hit["id"] not in valid:
                continue
            entity = hit["entity"]
            camera = entity["camera_id"]
            stats.total += 1
            stats.by_camera[camera] = stats.by_camera.get(camera, 0) + 1
            group = (entity["run_id"], entity["timestamp_ms"] // 24000)
            if q.group and group in seen:
                continue
            seen.add(group)
            scores[hit["id"]] = hit["score"]
            alignment = hit.get("alignment", {})
            details[hit["id"]] = {
                "next_offset": hit["temporal"]["next"]["entity"]["time"] if "temporal" in hit else None,
                "video_score": hit.get("video_score"), "pixel_mse": hit.get("pixel_mse"),
                "alignment_start": alignment.get("start_seconds"),
                "alignment_error": alignment.get("mean_pixel_squared_error"),
            }
        q.latency_ms = int((time.perf_counter() - prepared.started) * 1000)
        self.ctx.metrics.record_search(q.latency_ms)
        now = utcnow()
        q.snapshot_ids = list(scores)
        q.executed = True
        q.page = 1
        q.last_searched = iso(now)
        q.parsed = prepared.parsed
        q.stats = stats
        q.has_new_results = False
        docs.put("search", q.to_json_dict())
        docs.put("search_internal", {"scores": scores, "details": details,
                                    "executedAt": q.last_searched, "camera": q.camera, "video": q.options.video_id})
        if add_history:
            payload = q.model_dump(include={"mode", "query", "camera", "date", "start", "end",
                                            "image_name", "reference_id", "options"}, mode="json", by_alias=True)
            HistoryRepository(session).add(HistoryRow(id=uid("h"), time=now, payload=payload))
        return prepared.parsed

    def scores(self, session: Session) -> dict[str, float]:
        return dict((DocumentRepository(session).get("search_internal") or {}).get("scores", {}))

    def has_new_results(self, session: Session) -> bool:
        info = DocumentRepository(session).get("search_internal") or {}
        if not info.get("executedAt"):
            return False
        ids = [run.id for run in searchable_runs(session) if info.get("camera") in (None, "all", run.camera_id)
               and (not info.get("video") or info["video"] == run.source_id)]
        return bool(session.scalar(select(KeyframeRow.id).where(
            KeyframeRow.run_id.in_(ids), KeyframeRow.created_at > parse_iso(info["executedAt"])).limit(1)))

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
        if q.mode != "text" and not q.image_name and not q.reference_id:
            raise DomainError(MSG["image_required"])
        if q.start and q.end and q.start > q.end:
            raise DomainError(MSG["time_order"])

