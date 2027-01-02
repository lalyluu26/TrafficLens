"""Ranks the attribute matches of a text question with the CLIP collection when the main vectors are Re-ID.

The original ``_text_candidates`` returns early in Re-ID mode with a note that the free description is not used.
The rules below are those it applies in CLIP mode: keep hits above TL_SEMANTIC_MIN_SCORE, and when nothing is
similar enough show the attribute matches."""

from __future__ import annotations

import functools
import logging

from trafficlens.core.errors import ServiceUnavailableError
from trafficlens.infra.vectors import VectorFilter
from trafficlens.services.search_service import SearchService

from .textindex import TextSideIndex
from .trained import question_map

logger = logging.getLogger(__name__)
REID_NOTE = "Đang dùng vector Re-ID"
LIMIT = 1000


def install_text_ranking(trained: bool = False) -> None:
    original, move = SearchService._text_candidates, question_map(trained)
    if getattr(original, "_nlsearch", False):
        return

    @functools.wraps(original)
    def _text_candidates(self, session, q, parsed, searchable, prepared=None):
        tracks, scores = original(self, session, q, parsed, searchable, prepared)
        index = self.ctx.vectors
        if (self.ctx.settings.embedding_backend != "reid" or not parsed.semantic_text or not tracks
                or not isinstance(index, TextSideIndex)):
            return tracks, scores
        parsed.notes = [n for n in parsed.notes if not n.startswith(REID_NOTE)]
        vector = prepared.vector if prepared is not None else None
        try:
            if vector is None:
                if prepared is not None and prepared.embed_failed:
                    raise ServiceUnavailableError("text embedding failed in prepare()")
                vector = self.ctx.ai.embed_text([parsed.semantic_text])[0]
            vector = move(vector) if move else vector
            hits = index.text.search(vector, VectorFilter(track_ids=[t.id for t in tracks]), limit=min(len(tracks), LIMIT))
        except Exception as exc:  # noqa: BLE001 - the attribute matches are still a valid answer
            logger.warning("Text ranking skipped: %s", exc)
            parsed.notes.append("Chưa xếp hạng được theo mô tả; chỉ lọc theo thuộc tính.")
            return tracks, scores
        if not hits:
            parsed.notes.append("Các video này được xử lý trước khi có chỉ mục mô tả. Bấm Xử lý lại để tìm theo mô tả.")
            return tracks, scores
        if len(tracks) <= LIMIT and len(hits) < len(tracks):
            parsed.notes.append(f"{len(tracks) - len(hits)} đối tượng chưa có chỉ mục mô tả nên không hiển thị.")
        semantic = {h.track_id: h.score for h in hits if h.score >= self.ctx.settings.semantic_min_score}
        if not semantic:
            parsed.notes.append("Không có kết quả đủ giống phần mô tả; hiển thị theo thuộc tính.")
            return tracks, scores
        return [t for t in tracks if t.id in semantic], semantic

    _text_candidates._nlsearch = True
    SearchService._text_candidates = _text_candidates
