"""Frame-level search used by the TrafficLens command API and the retrieval REST endpoints."""
from __future__ import annotations

import asyncio
import re
import math
from datetime import datetime
from typing import Annotated, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select

from ..core.errors import DomainError, ServiceUnavailableError
from ..core.util import iso
from ..db.models import KeyframeRow, RunRow, SourceRow
from ..infra.vectors import VectorFilter
from .catalog import filter_catalog
from .routes import sources
from .source_search import QueryExpander
from .encoders import FrameModel, validate_vector
from .indexing import FrameIndexer, searchable_runs
from .ranking import TemporalWindow, fuse, fuse_clip_hits, temporal_join

Needle = Annotated[str, Field(min_length=1, max_length=1000, pattern=r"\S")]
Weight = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cameras: list[str] = Field(default_factory=list, max_length=128)
    videos: list[str] = Field(default_factory=list, max_length=512)
    time_from: datetime | None = None
    time_to: datetime | None = None
    ocr: Needle | None = None
    asr: Needle | None = None
    objects: dict[Needle, Annotated[int, Field(strict=True, ge=1)]] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def valid_time(self):
        if any(t and not t.tzinfo for t in (self.time_from, self.time_to)):
            raise ValueError("Timestamps require a UTC offset")
        if self.time_from and self.time_to and self.time_from > self.time_to:
            raise ValueError("Invalid time range")
        return self


class TextQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(validation_alias=AliasChoices("query", "First_query"), pattern=r"\S", max_length=4096)
    next_query: str = Field(default="", validation_alias=AliasChoices("next_query", "Next_query"), max_length=4096)
    top_k: int = Field(default=30, ge=1, le=100, strict=True, validation_alias=AliasChoices("top_k", "topk"))
    mode: Literal["text", "temporal"] = "text"
    temporal: TemporalWindow | None = None
    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)
    models: list[str] | None = Field(default=None, min_length=1, max_length=4)
    collections: list[str] | None = Field(default=None, min_length=1, max_length=8)
    translate_vi: bool = Field(default=False, strict=True)
    weights: dict[str, Weight] | None = None
    expand: bool = Field(default=False, strict=True)
    filters: Filters = Field(default_factory=Filters)
    ocr: Needle | None = None
    asr: Needle | None = None

    @model_validator(mode="after")
    def valid_options(self):
        if self.mode == "temporal" and not self.next_query.strip():
            raise ValueError("Temporal search requires two scenes")
        if self.mode != "temporal" and (self.next_query or self.temporal):
            raise ValueError("Use temporal mode for a second scene")
        if self.models and len(set(self.models)) != len(self.models):
            raise ValueError("Duplicate model")
        if self.collections and (len(set(self.collections)) != len(self.collections)
                                 or (self.models or ["clip"]) != ["clip"]):
            raise ValueError("Collections require one CLIP query and unique routes")
        if self.weights is not None and (set(self.weights) != set(self.models or ["clip"])
                                         or not math.isfinite(sum(self.weights.values()))):
            raise ValueError("Provide one positive finite weight per model")
        for key in ("ocr", "asr"):
            if getattr(self, key):
                if getattr(self.filters, key):
                    raise ValueError("Duplicate filter")
                setattr(self.filters, key, getattr(self, key))
        return self


class FrameSearch(FrameIndexer):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.routes = sources(ctx)

    def require_enabled(self):
        if not self.ctx.settings.retrieval_enabled:
            raise ServiceUnavailableError("Tìm kiếm toàn cảnh đang tắt.")

    def model(self, name: str = "clip") -> FrameModel:
        self.require_enabled()
        if name == "clip":
            name = "dfn5b"
        if name not in self.models:
            raise ServiceUnavailableError("Mô hình tìm kiếm chưa được cấu hình.")
        return self.models[name]

    def _filter(self, filters: Filters, ui=None, exclude=None) -> VectorFilter | None:
        with self.ctx.db.session() as session:
            runs = [r.id for r in searchable_runs(session)
                    if (not filters.cameras or r.camera_id in filters.cameras)
                    and (not filters.videos or r.source_id in filters.videos)
                    and (not ui or ui.camera == "all" or r.camera_id == ui.camera)]
            if not runs:
                return None
            ids = None
            if ui and (ui.date or ui.start or ui.end):
                tz = ZoneInfo(self.ctx.settings.timezone)
                ids = []
                for key, ts in session.execute(select(KeyframeRow.id, KeyframeRow.event_time)
                                               .where(KeyframeRow.run_id.in_(runs))):
                    local = ts.astimezone(tz)
                    hour = local.strftime("%H:%M")
                    if ((not ui.date or local.date().isoformat() == ui.date)
                            and (not ui.start or hour >= ui.start) and (not ui.end or hour <= ui.end)):
                        ids.append(key)
                if not ids:
                    return None
        return VectorFilter(run_ids=runs, track_ids=ids, exclude_track_ids=[exclude] if exclude else None,
                            first_ts_min=filters.time_from.timestamp() if filters.time_from else None,
                            first_ts_max=filters.time_to.timestamp() if filters.time_to else None)

    def entity(self, frame, run, source):
        return {
            "video_id": source.id, "video": source.id, "filename": source.name, "run_id": run.id,
            "camera_id": run.camera_id, "frame_id": frame.frame_no, "timestamp_ms": frame.offset_ms,
            "time": frame.offset_ms / 1000, "timestamp": frame.offset_ms / 1000, "event_time": iso(frame.event_time),
            "time_source": {"verified": True, "kind": "pts", "source": "PyAV", "pts": frame.pts},
            "image_url": self.ctx.thumbnail_url(frame.id), "video_url": self.ctx.video_url(source.id),
        }

    def _nearest(self, model: FrameModel, vector: list, flt: VectorFilter | None, limit: int) -> list:
        if flt is None:
            return []
        vector = validate_vector(vector, model.dim)
        try:
            raw = model.index.search(vector, flt, limit)
        except Exception as exc:
            raise ServiceUnavailableError("Không truy vấn được chỉ mục khung hình.") from exc
        # SQL is authoritative if a run was reset or a vector was written before a crash.
        with self.ctx.db.session() as session:
            rows = session.execute(
                select(KeyframeRow, RunRow, SourceRow)
                .join(RunRow, RunRow.id == KeyframeRow.run_id).join(SourceRow, SourceRow.id == RunRow.source_id)
                .where(KeyframeRow.id.in_([h.track_id for h in raw]))
            )
            metadata = {}
            for frame, run, source in rows:
                metadata[frame.id] = self.entity(frame, run, source)
        hits = []
        for hit in raw:
            if not -1.001 <= hit.score <= 1.001:
                raise ServiceUnavailableError("Điểm cosine không hợp lệ.")
            if hit.track_id in metadata and hit.payload.get("run_id") == metadata[hit.track_id]["run_id"]:
                score = max(-1.0, min(1.0, hit.score))
                hits.append({"id": hit.track_id, "score": score, "distance": score, "entity": metadata[hit.track_id]})
        return hits

    def _translate(self, value: str) -> str:
        if not re.search(r"[À-ỹĐđ]", value):
            return value
        if not self.ctx.settings.retrieval_translation:
            raise ServiceUnavailableError("Chưa bật dịch truy vấn ngoài hệ thống.")
        try:
            reply = httpx.get("https://translate.googleapis.com/translate_a/single", timeout=5,
                              params={"client": "gtx", "sl": "vi", "tl": "en", "dt": "t", "q": value})
            translated = "".join(x[0] for x in reply.raise_for_status().json()[0] if x and x[0]).strip()
            if not translated:
                raise ValueError("Missing translation")
            return translated
        except Exception as exc:
            raise ServiceUnavailableError("Không dịch được câu hỏi. Thử lại hoặc nhập tiếng Anh.") from exc

    def _expand(self, text: str):
        s = self.ctx.settings
        config = {"enabled": s.retrieval_expand, "allow_external": s.retrieval_expand,
                  "endpoint": s.llm_base_url.rstrip("/") + "/chat/completions" if s.llm_base_url else None,
                  "api_key_env": "TL_LLM_API_KEY", "model": s.llm_model, "max_variants": 2,
                  "timeout_seconds": min(30, s.llm_timeout_seconds)}

        async def request():
            async with httpx.AsyncClient(trust_env=False) as client:
                return await QueryExpander(config, client).expand(text)
        return asyncio.run(request())

    def _routes(self, vector, flt, limit, names):
        merged = {}
        for name in names:
            if name == "baseline":
                model = self.model()
            else:
                model = self.routes["collections"].get(name)
                if not model:
                    raise ServiceUnavailableError("Chưa cấu hình collection yêu cầu.")
                model.validate()
            for hit in self._nearest(model, vector, flt, limit):
                if hit["id"] not in merged or hit["score"] > merged[hit["id"]]["score"]:
                    merged[hit["id"]] = {**hit, "collection_source": name, "result_key": name + ":" + hit["id"]}
        return sorted(merged.values(), key=lambda h: (-h["score"], h["entity"]["video_id"],
                                                      h["entity"]["frame_id"]))[:limit]

    def text_search(self, q: TextQuery, ui=None) -> tuple[list, dict]:
        self.require_enabled()
        models = {name: self.routes["models"].get(name) or self.model(name) for name in q.models or ["clip"]}
        if len(set(models.values())) != len(models):
            raise DomainError("Mô hình tìm kiếm bị lặp.")
        weights = q.weights or {k: getattr(m, "cfg", {}).get("weight", 1.0) for k, m in models.items()}
        flt = self._filter(q.filters, ui)
        filters = q.filters.model_dump(include={"objects", "ocr", "asr"}, exclude_none=True)
        limit = max(q.top_k, 500) if filters else q.top_k
        info = {"models": {key: model.name for key, model in models.items()}, "scenes": []}

        def scene(text):
            if q.translate_vi:
                text = self._translate(text)
            variants, expansion = self._expand(text) if q.expand else ([], {"reason": "not_requested", "used": False})
            def retrieve(value):
                return {k: self._routes(m.text(value), flt, limit, q.collections) if q.collections
                        else self._nearest(m, m.text(value), flt, limit) for k, m in models.items()}
            original = retrieve(text)
            try:
                extra = [retrieve(v) for v in variants]
            except ServiceUnavailableError:
                extra = []
                expansion = {"reason": "variant_search_unavailable", "used": False}
            sources = {}
            for name in models:
                lists = {str(i): result[name] for i, result in enumerate([original, *extra])}
                sources[name] = fuse(lists, dict.fromkeys(lists, 1.0), limit)
            hits = fuse(sources, weights, limit)
            metadata = {**expansion, "encoded_text": text, "variant_count": len(extra), "fallback": q.expand and not extra}
            if filters:
                hits, metadata["filters"] = filter_catalog(self.ctx.settings.retrieval_catalog, hits, filters)
            info["scenes"].append(metadata)
            return hits

        first = scene(q.query)
        if q.mode == "temporal":
            first = temporal_join(first, scene(q.next_query), q.temporal or TemporalWindow(), q.top_k)
        return first[:q.top_k], info

    def visual(self, images: list[str], limit: int, name="clip", ui=None, reference=None, vector=None, filters=None):
        model = self.model(name)
        flt = self._filter(filters or Filters(), ui, reference)
        if reference:
            vector = model.index.vector_of(reference)
            if not vector:
                raise DomainError("Khung hình tham chiếu không còn trong chỉ mục.")
        if vector is not None:
            return self._nearest(model, vector, flt, limit)
        if len(images) == 1:
            return self._nearest(model, model.image(images[0]), flt, limit)
        lists = [self._nearest(model, model.image(value), flt, max(100, limit)) for value in images]
        return fuse_clip_hits(lists, limit)


    def media_search(self, data, kind, limit, *, ui=None, filters=None, verify=False, pixel=False):
        from .alignment import align, pixel_search
        from .media import prepare_media
        images, duration = prepare_media(data, kind)
        if (verify or pixel) and not duration:
            raise DomainError("Chọn clip để đối chiếu chuỗi hình ảnh.")
        n = max(limit, 75) if verify else limit
        if pixel:
            hits = pixel_search(self, images, self._filter(filters or Filters(), ui), n)
        else:
            hits = self.visual(images, n, ui=ui, filters=filters)
        if verify and hits:
            hits = align(self.ctx, data, duration, hits)
        return hits[:limit], {"kind": kind, "frames": len(images), "duration_seconds": duration,
                              "model": "rgb_mse" if pixel else "dfn5b", "verify": verify}
