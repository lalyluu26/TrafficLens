"""Fallback (ii) of Việc 3: CLIP stays the index; ViCLIP-OT only re-ranks the top-N semantic hits.

* AI worker: :class:`SideIndexedVectors` wraps the worker's original VectorIndex. Every ``upsert`` (one per
  finished track, after its best-shot thumbnail was stored) also writes a ViCLIP-OT vector of that thumbnail to a
  side collection (768-D). A failure there is logged and never stops the pipeline.
* API: :class:`RerankVectorIndex` wraps the API's VectorIndex; :class:`TextMemo` wraps the AI client and remembers
  which text produced which CLIP query vector. In the semantic step of SearchService (``search(vector,
  VectorFilter(track_ids=...))``) the hits above TL_SEMANTIC_MIN_SCORE are re-ranked: top-N by CLIP and the same
  N by ViCLIP-OT (text vector from the AI worker, image vectors from the side collection) are fused by reciprocal
  rank fusion, RRF(d) = Σ 1/(k + rank_i(d)), k = 60. The set of results does not change, only the order; the
  returned scores keep the order and stay above TL_SEMANTIC_MIN_SCORE, so SearchService keeps every hit.
Every other call (similar-vehicle search, trace, Reset/Delete, health) goes to the original index unchanged.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from trafficlens.core.performance import measure
from trafficlens.infra.vectors import VectorFilter, VectorHit

logger = logging.getLogger(__name__)


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion of ranked id lists (rank 1 = first)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


def fuse_hits(
    clip_hits: list[VectorHit], viclip_ranking: list[str], *, top_n: int, k: int, floor: float
) -> list[VectorHit]:
    """``clip_hits`` sorted by CLIP score, all ≥ ``floor``. The first ``top_n`` are re-ordered by RRF of the CLIP
    and ViCLIP-OT rankings (a track without a ViCLIP-OT vector only gets its CLIP term); the rest keep the CLIP
    order behind them. Scores are rewritten to decrease strictly along the new order and to stay > ``floor``."""
    if not clip_hits:
        return []
    head, tail = clip_hits[:top_n], clip_hits[top_n:]
    head_ids = [h.track_id for h in head]
    allowed = set(head_ids)
    fused = rrf([head_ids, [t for t in viclip_ranking if t in allowed]], k)
    clip_rank = {t: i for i, t in enumerate(head_ids)}
    order = sorted(head, key=lambda h: (-fused[h.track_id], clip_rank[h.track_id]))
    best = 2.0 / (k + 1)  # first in both rankings
    out: list[VectorHit] = []
    previous = 1.0 + 1e-6
    for h in order:
        score = min(floor + (1.0 - floor) * fused[h.track_id] / best, previous - 1e-6)
        out.append(VectorHit(h.track_id, max(score, floor + 1e-6), h.payload))
        previous = out[-1].score
    for h in tail:
        score = max(min(h.score, previous - 1e-6), floor + 1e-6)
        out.append(VectorHit(h.track_id, score, h.payload))
        previous = score
    return out


def vector_key(vector: Sequence[float]) -> str:
    return hashlib.sha1(np.asarray(vector, dtype=np.float32).tobytes()).hexdigest()


class TextMemo:
    """Wraps the API's AI client: remembers the text of the last query vectors it returned (LRU)."""

    def __init__(self, ai: Any, size: int = 256) -> None:
        self._ai = ai
        self._texts: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._size = size

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        vectors = self._ai.embed_text(texts)
        with self._lock:
            for text, vector in zip(texts, vectors, strict=False):
                self._texts[vector_key(vector)] = text
                self._texts.move_to_end(vector_key(vector))
            while len(self._texts) > self._size:
                self._texts.popitem(last=False)
        return vectors

    def text_of(self, vector: Sequence[float]) -> str | None:
        with self._lock:
            return self._texts.get(vector_key(vector))

    def __getattr__(self, name: str) -> Any:  # embed_image, release_run, health ... unchanged
        return getattr(self._ai, name)


class RerankVectorIndex:
    """Wraps the API's VectorIndex; only the semantic step of the text search is re-ranked."""

    def __init__(
        self,
        inner: Any,
        side: Any,
        memo: TextMemo,
        embed_query: Callable[[str], list[float]],
        *,
        min_score: float,
        top_n: int = 50,
        k: int = 60,
    ) -> None:
        self._inner = inner
        self._side = side
        self._memo = memo
        self._embed_query = embed_query
        self.min_score = min_score
        self.top_n = top_n
        self.k = k
        self.last: dict[str, Any] = {}

    def search(self, vector: list[float], flt: VectorFilter | None, limit: int) -> list[VectorHit]:
        hits = self._inner.search(vector, flt, limit)
        text = self._memo.text_of(vector) if flt is not None and flt.track_ids else None
        if not text:
            return hits
        passing = [h for h in hits if h.score >= self.min_score]
        if len(passing) < 2:
            return hits
        started = time.perf_counter()
        try:
            with measure("vector_database", "viclip_rerank", implementation="RRF", input_count=min(len(passing), self.top_n), unit="tracks"):
                query = self._embed_query(text)
                head = [h.track_id for h in passing[: self.top_n]]
                side_hits = self._side.search(query, VectorFilter(track_ids=head), limit=len(head))
                fused = fuse_hits(passing, [h.track_id for h in side_hits], top_n=self.top_n, k=self.k, floor=self.min_score)
        except Exception as exc:  # noqa: BLE001 - re-ranking is optional: CLIP order on any failure
            logger.warning("ViCLIP-OT re-ranking skipped: %s", exc)
            self.last = {"text": text, "error": str(exc)}
            return hits
        self.last = {"text": text, "reranked": min(len(passing), self.top_n), "side_hits": len(side_hits),
                     "ms": round(1000 * (time.perf_counter() - started), 1)}
        return fused + [h for h in hits if h.score < self.min_score]

    def delete_run(self, run_id: str) -> None:
        self._inner.delete_run(run_id)
        try:
            self._side.delete_run(run_id)
        except Exception as exc:  # noqa: BLE001 - the side index is optional
            logger.warning("ViCLIP-OT side index: delete_run(%s) failed: %s", run_id, exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SideIndexedVectors:
    """Wraps the AI worker's VectorIndex: ``upsert`` also indexes a ViCLIP-OT vector of the stored thumbnail."""

    def __init__(self, inner: Any, side: Any, store: Any, embed_image: Callable[[np.ndarray], list[float]]) -> None:
        self._inner = inner
        self._side = side
        self._store = store
        self._embed_image = embed_image

    def upsert(self, track_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        self._inner.upsert(track_id, vector, payload)
        run_id = payload.get("run_id")
        key = f"thumbnails/{run_id}/{track_id}.jpg"  # written by TrackSink just before upsert
        try:
            import cv2

            data = np.frombuffer(self._store.read_bytes(key), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot decode {key}")
            with measure("image_embedding", "viclip_side_index", implementation="ViclipImageEmbedder", input_count=1, unit="tracks"):
                side_vector = self._embed_image(image)
            self._side.upsert(track_id, side_vector, {"run_id": run_id, "camera_id": payload.get("camera_id")})
        except Exception as exc:  # noqa: BLE001 - never stop the pipeline for the optional side index
            logger.warning("ViCLIP-OT side index: %s skipped: %s", track_id, exc)

    def delete_run(self, run_id: str) -> None:
        self._inner.delete_run(run_id)
        try:
            self._side.delete_run(run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ViCLIP-OT side index: delete_run(%s) failed: %s", run_id, exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
