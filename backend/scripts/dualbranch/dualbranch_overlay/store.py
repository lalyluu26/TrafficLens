"""What the overlay stores besides the original tables and vectors:

* PostgreSQL ``dual_track_boxes``: every box of a track (the pair reranker needs them) and its turn. The row goes away
  with its track (ON DELETE CASCADE).
* PostgreSQL ``dual_track_camera``: how the camera moved meanwhile, when it did.
* Qdrant ``car_vecs`` / ``moto_vecs``: one point per embedded crop, with up to three named vectors
    clip   CLIP image vector of the crop; motorbikes: of "xe + người lái". Always there; Vietnamese text searches it.
    joint  car_encoder.pt, scene and crop merged: the space of its text encoder
    reid   identity vector: moto_encoder.pt, or the crop head of car_encoder.pt
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from sqlalchemy import Float, ForeignKey, Integer, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column

from trafficlens.db.models import Base

logger = logging.getLogger(__name__)

CLIP, JOINT, REID = "clip", "joint", "reid"
MAX_CROPS = 6  # InferenceEngine.max_embeddings
_NAMESPACE = uuid.UUID("0e6f3a52-7f0c-4a63-9f39-2f0f5f0f8c11")
_BOX = np.dtype([("t", "<i4"), ("box", "<u2", 4)])  # 12 bytes per observation


class TrackBoxesRow(Base):
    __tablename__ = "dual_track_boxes"

    track_id: Mapped[str] = mapped_column(ForeignKey("tracks.id", ondelete="CASCADE"), primary_key=True)
    frame_w: Mapped[int] = mapped_column(Integer)
    frame_h: Mapped[int] = mapped_column(Integer)
    turn: Mapped[str | None] = mapped_column(String(16), nullable=True)  # straight / left / right / stop, None = unknown
    turn_angle: Mapped[float | None] = mapped_column(Float, nullable=True)
    boxes: Mapped[bytes] = mapped_column(LargeBinary)


class TrackCameraRow(Base):
    """Only for tracks that were seen while the camera itself moved: its position (camera.py) at every box."""

    __tablename__ = "dual_track_camera"

    track_id: Mapped[str] = mapped_column(ForeignKey("tracks.id", ondelete="CASCADE"), primary_key=True)
    positions: Mapped[bytes] = mapped_column(LargeBinary)  # float32 (n, 5)


def unpack_positions(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<f4").reshape(-1, 5).astype(float)


def pack_boxes(t: Sequence[int], boxes: Sequence[Sequence[float]], width: int, height: int) -> bytes:
    out = np.zeros(len(t), dtype=_BOX)
    out["t"] = t
    scaled = np.asarray(boxes, dtype=float).reshape(-1, 4) / [width, height, width, height]
    out["box"] = np.round(np.clip(scaled, 0.0, 1.0) * 65535)
    return out.tobytes()


def unpack_boxes(data: bytes, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """(ms since the start of the run, boxes in pixels of the analysed frame)."""
    raw = np.frombuffer(data, dtype=_BOX)
    return raw["t"].astype(np.int64), raw["box"].astype(float) / 65535 * [width, height, width, height]


@dataclass
class Shot:
    """One embedded crop. Vectors that were not computed are None."""

    offset_ms: int
    quality: float
    rider: bool
    vectors: dict[str, np.ndarray] = field(default_factory=dict)
    encoder: str | None = None  # id of the checkpoint behind "joint" and "reid"
    tau: float | None = None  # its voting threshold; travels with the vectors because the API loads no checkpoint


def _any(field_name: str, values: Sequence[str]) -> models.FieldCondition:
    return models.FieldCondition(key=field_name, match=models.MatchAny(any=list(values)))


class BranchIndex:
    def __init__(self, client: QdrantClient, collections: dict[str, str], clip_dim: int, encoder_dim: int) -> None:
        self.client, self.collections = client, collections
        self.dims = {CLIP: clip_dim, JOINT: encoder_dim, REID: encoder_dim}
        # Crops of the track that is being written: the linker votes with them before they are in Qdrant.
        self.pending: dict[str, list[Shot]] = {}

    def ensure(self, retries: int = 5) -> None:
        """The API and the workers start together: whoever loses the race to create a collection looks again."""
        for attempt in range(1, retries + 1):
            try:
                return self._ensure()
            except (UnexpectedResponse, ValueError):  # server / in-memory client: "already exists"
                if attempt == retries:
                    raise
                time.sleep(1)

    def _ensure(self) -> None:
        for name in self.collections.values():
            if not self.client.collection_exists(name):
                self.client.create_collection(
                    name, vectors_config={k: models.VectorParams(size=d, distance=models.Distance.COSINE) for k, d in self.dims.items()})
                for key in ("track_id", "run_id", "camera_id", "vehicle_type", "color", "encoder"):
                    self.client.create_payload_index(name, key, models.PayloadSchemaType.KEYWORD)
                for key in ("first_ts", "last_ts"):
                    self.client.create_payload_index(name, key, models.PayloadSchemaType.FLOAT)
                continue
            found = {k: p.size for k, p in self.client.get_collection(name).config.params.vectors.items()}
            if found != self.dims:
                raise RuntimeError(f"Qdrant collection {name} holds vectors {found}, this configuration needs {self.dims}. "
                                   f"Choose another name with TL_DUAL_CAR_COLLECTION / TL_DUAL_MOTO_COLLECTION.")

    # ------------------------------------------------------------------------------------------------------- write
    def upsert(self, branch: str, track_id: str, shots: Sequence[Shot], payload: dict[str, Any]) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_NAMESPACE, f"{track_id}#{k}")),
                vector={name: v.tolist() for name, v in shot.vectors.items()},
                payload={**payload, "track_id": track_id, "offset_ms": shot.offset_ms, "quality": shot.quality,
                         "rider": shot.rider, "encoder": shot.encoder, "tau": shot.tau},
            )
            for k, shot in enumerate(shots)
        ]
        self.client.upsert(self.collections[branch], points=points, wait=True)

    def delete_run(self, run_id: str) -> None:
        selector = models.FilterSelector(filter=models.Filter(must=[_any("run_id", [run_id])]))
        for name in self.collections.values():
            self.client.delete(name, points_selector=selector, wait=True)

    # -------------------------------------------------------------------------------------------------------- read
    def similarities(self, branch: str, vector_name: str, queries: Sequence[Sequence[float]], track_ids: Sequence[str],
                     max_points: int = 6000, encoder: str | None = None) -> dict[str, np.ndarray]:
        """Track id → cosine similarities, shape (queries, crops of the track). A crop that is not among the ``max_points``
        best of a query gets the lowest similarity of that query's list, which is an upper bound."""
        if not track_ids or not len(queries):
            return {}
        must = [_any("track_id", track_ids)] + ([_any("encoder", [encoder])] if encoder else [])
        limit = min(max_points, len(track_ids) * MAX_CROPS)
        answers = self.client.query_batch_points(self.collections[branch], requests=[
            models.QueryRequest(query=list(map(float, q)), using=vector_name, filter=models.Filter(must=must), limit=limit,
                                with_payload=["track_id"], params=models.SearchParams(exact=True))
            for q in queries
        ])
        scores = [{p.id: float(p.score) for p in answer.points} for answer in answers]
        floors = [answer.points[-1].score if len(answer.points) == limit else 0.0 for answer in answers]
        crops: dict[str, set] = defaultdict(set)
        for answer in answers:
            for p in answer.points:
                crops[str(p.payload["track_id"])].add(p.id)
        return {track: np.array([[row.get(p, floor) for p in points] for row, floor in zip(scores, floors, strict=True)])
                for track, points in crops.items()}

    def reid_features(self, branch: str, track_id: str, vector_name: str = REID) -> tuple[np.ndarray, str | None, float | None]:
        """Identity vectors of a track in time order, the id of their encoder and its τ; an empty array when there are none."""
        shots = self.pending.get(track_id)
        if shots is not None:
            kept = [(s.offset_ms, s.vectors[vector_name], s.encoder, s.tau) for s in shots if vector_name in s.vectors]
        else:
            points, _ = self.client.scroll(self.collections[branch], scroll_filter=models.Filter(must=[_any("track_id", [track_id])]),
                                           limit=4 * MAX_CROPS, with_vectors=[vector_name], with_payload=["offset_ms", "encoder", "tau"])
            kept = [(p.payload["offset_ms"], np.asarray(p.vector[vector_name], dtype=np.float32), p.payload.get("encoder"), p.payload.get("tau"))
                    for p in points if isinstance(p.vector, dict) and p.vector.get(vector_name)]
        if not kept:
            return np.empty((0, self.dims[vector_name]), dtype=np.float32), None, None
        kept.sort(key=lambda item: item[0])
        _, _, encoder, tau = kept[-1]
        return np.stack([v for _, v, e, _ in kept if e == encoder]), encoder, tau

    def rankings(self, branch: str, features: np.ndarray, flt: models.Filter, top_k: int) -> list[list[tuple[str, float]]]:
        """Per feature, the ``top_k`` tracks with the most similar crop, best first."""
        answers = self.client.query_batch_points(self.collections[branch], requests=[
            models.QueryRequest(query=f.astype(float).tolist(), using=REID, filter=flt, limit=top_k * MAX_CROPS, with_payload=["track_id"])
            for f in features
        ])
        out = []
        for answer in answers:
            best: dict[str, float] = {}
            for p in answer.points:
                best.setdefault(str(p.payload["track_id"]), float(p.score))  # points come best first
            out.append(list(best.items())[:top_k])
        return out


def attach(vectors: Any, index: BranchIndex) -> None:
    """Hang the branch collections on the original vector index: whoever deletes a run there deletes it here too."""
    index.ensure()
    delete_run = vectors.delete_run

    def delete_everywhere(run_id: str) -> None:
        delete_run(run_id)
        index.delete_run(run_id)

    vectors.delete_run = delete_everywhere
    vectors.dual = index


def connect(vectors: Any, qdrant_url: str) -> QdrantClient:
    """The client of the original index, or a new one when another vector database is in use (Milvus overlay)."""
    client = getattr(vectors, "client", None)
    return client if isinstance(client, QdrantClient) else QdrantClient(url=qdrant_url, timeout=30)
