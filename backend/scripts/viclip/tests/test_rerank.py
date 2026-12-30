"""Reciprocal rank fusion and the two index wrappers of fallback (ii)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from viclip_overlay.rerank import RerankVectorIndex, SideIndexedVectors, TextMemo, fuse_hits, rrf

from trafficlens.infra.storage import LocalObjectStore
from trafficlens.infra.vectors import VectorFilter, VectorHit, VectorIndex


def hits(*pairs):
    return [VectorHit(t, s, {"track_id": t}) for t, s in pairs]


def test_rrf_matches_the_formula():
    fused = rrf([["a", "b", "c"], ["c", "a"]], k=60)
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_fuse_keeps_the_set_reorders_the_head_and_keeps_scores_above_floor():
    clip = hits(("a", 0.40), ("b", 0.35), ("c", 0.30), ("d", 0.25), ("e", 0.20))
    out = fuse_hits(clip, ["c", "b", "a"], top_n=3, k=60, floor=0.18)
    # a: 1/61+1/63 = c: 1/63+1/61 > b: 2/62; the a/c tie keeps the CLIP order; d, e stay behind in CLIP order
    assert [h.track_id for h in out] == ["a", "c", "b", "d", "e"]
    assert {h.track_id for h in out} == {h.track_id for h in clip}
    scores = [h.score for h in out]
    assert all(s > 0.18 for s in scores)
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == len(scores)


def test_fuse_track_without_side_vector_only_gets_its_clip_term():
    clip = hits(("a", 0.5), ("b", 0.4))
    out = fuse_hits(clip, ["b"], top_n=2, k=60, floor=0.18)
    assert [h.track_id for h in out] == ["b", "a"]  # 1/62 + 1/61 > 1/61


class FakeAi:
    def __init__(self):
        self.calls = 0

    def embed_text(self, texts):
        self.calls += 1
        return [[float(len(t)), 1.0, 0.0, 0.0] for t in texts]

    def health(self):
        return True


def test_text_memo_remembers_the_text_of_a_vector_and_delegates_the_rest():
    memo = TextMemo(FakeAi(), size=2)
    v = memo.embed_text(["xe buýt màu vàng"])[0]
    assert memo.text_of(v) == "xe buýt màu vàng"
    assert memo.text_of([9.0, 9.0, 9.0, 9.0]) is None
    memo.embed_text(["a"]), memo.embed_text(["bb"])
    assert memo.text_of(v) is None  # evicted (LRU of 2)
    assert memo.health() is True


def index(name: str, dim: int) -> VectorIndex:
    return VectorIndex.connect(":memory:", name, dim)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / np.linalg.norm(v)).tolist()


def test_rerank_index_reorders_only_text_searches_and_falls_back_on_errors():
    inner, side = index("clip", 4), index("side", 3)
    for tid, vec, svec in (("t1", [1, 0.1, 0, 0], [0, 0, 1]), ("t2", [1, 0.3, 0, 0], [0, 1, 0]), ("t3", [1, 0.6, 0, 0], [1, 0, 0])):
        inner.upsert(tid, unit(vec), {"run_id": "r1"})
        side.upsert(tid, unit(svec), {"run_id": "r1"})
    memo = TextMemo(FakeAi())
    query_vec = [1.0, 0.0, 0.0, 0.0]
    wrapped = RerankVectorIndex(inner, side, memo, lambda text: unit([1, 0, 0]), min_score=0.18, top_n=50, k=60)

    plain = wrapped.search(query_vec, VectorFilter(track_ids=["t1", "t2", "t3"]), limit=10)
    assert [h.track_id for h in plain] == ["t1", "t2", "t3"]  # no remembered text: CLIP order untouched

    from viclip_overlay.rerank import vector_key

    memo._texts[vector_key(query_vec)] = "xe màu đỏ"
    fused = wrapped.search(query_vec, VectorFilter(track_ids=["t1", "t2", "t3"]), limit=10)
    assert {h.track_id for h in fused} == {"t1", "t2", "t3"}
    # CLIP t1 > t2 > t3; ViCLIP-OT puts t3 first → RRF t1, t3, t2 (whatever order Qdrant gives the t1/t2 tie)
    assert [h.track_id for h in fused] == ["t1", "t3", "t2"] and wrapped.last["reranked"] == 3

    similar = wrapped.search(query_vec, VectorFilter(run_ids=["r1"]), limit=10)  # similar-vehicle search
    assert [h.score for h in similar] == [h.score for h in plain]

    broken = RerankVectorIndex(inner, side, memo, lambda text: (_ for _ in ()).throw(RuntimeError("AI down")), min_score=0.18)
    out = broken.search(query_vec, VectorFilter(track_ids=["t1", "t2", "t3"]), limit=10)
    assert [h.track_id for h in out] == ["t1", "t2", "t3"] and "AI down" in broken.last["error"]

    wrapped.delete_run("r1")
    assert inner.count() == 0 and side.count() == 0


def test_side_indexed_vectors_embed_the_stored_thumbnail(tmp_path):
    store = LocalObjectStore(tmp_path)
    inner, side = index("clip_w", 4), index("side_w", 3)
    image = np.full((40, 60, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", image)
    store.put_bytes("thumbnails/r1/t1.jpg", buf.tobytes(), "image/jpeg")
    seen = []

    def embed(img):
        seen.append(img.shape)
        return unit([1, 2, 3])

    wrapped = SideIndexedVectors(inner, side, store, embed)
    wrapped.upsert("t1", unit([1, 0, 0, 0]), {"run_id": "r1", "camera_id": "CAM-01"})
    wrapped.upsert("t2", unit([0, 1, 0, 0]), {"run_id": "r1", "camera_id": "CAM-01"})  # no thumbnail: skipped
    assert inner.count() == 2 and side.count() == 1 and seen == [(40, 60, 3)]
    assert wrapped.vector_of("t2") is not None  # delegated to the original index
