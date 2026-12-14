"""Qdrant full-frame index. track_id remains the stable payload key for existing clients."""

from __future__ import annotations

from trafficlens.core.performance import timed

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("6b1c2b7e-4f0e-4d9a-9a37-3f3f1c1e7a10")


@dataclass(frozen=True)
class VectorHit:
    track_id: str
    score: float
    payload: dict[str, Any]


@dataclass
class VectorFilter:
    camera_ids: list[str] | None = None
    vehicle_types: list[str] | None = None
    colors: list[str] | None = None
    run_ids: list[str] | None = None
    track_ids: list[str] | None = None
    exclude_track_ids: list[str] | None = None
    first_ts_min: float | None = None
    first_ts_max: float | None = None
    last_ts_min: float | None = None
    last_ts_max: float | None = None

    def to_qdrant(self) -> models.Filter | None:
        must: list[models.Condition] = []

        def any_of(field: str, values: list[str] | None) -> None:
            if values:
                must.append(models.FieldCondition(key=field, match=models.MatchAny(any=values)))

        any_of("camera_id", self.camera_ids)
        any_of("vehicle_type", self.vehicle_types)
        any_of("color", self.colors)
        any_of("run_id", self.run_ids)
        any_of("track_id", self.track_ids)
        for field, lo, hi in (
            ("first_ts", self.first_ts_min, self.first_ts_max),
            ("last_ts", self.last_ts_min, self.last_ts_max),
        ):
            if lo is not None or hi is not None:
                must.append(models.FieldCondition(key=field, range=models.Range(gte=lo, lte=hi)))
        must_not: list[models.Condition] = []
        if self.exclude_track_ids:
            must_not.append(
                models.FieldCondition(key="track_id", match=models.MatchAny(any=self.exclude_track_ids))
            )
        if not must and not must_not:
            return None
        return models.Filter(must=must or None, must_not=must_not or None)


def point_id(track_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, track_id))


class VectorIndex:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    @classmethod
    def connect(cls, url: str, collection: str, dim: int) -> "VectorIndex":
        client = QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url, timeout=30)
        index = cls(client, collection, dim)
        index.ensure()
        return index

    def ensure(self, retries: int = 30, delay: float = 2.0) -> None:
        for attempt in range(1, retries + 1):
            try:
                if not self.client.collection_exists(self.collection):
                    self.client.create_collection(
                        self.collection,
                        vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
                        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
                    )
                    for field, schema in (
                        ("camera_id", models.PayloadSchemaType.KEYWORD),
                        ("run_id", models.PayloadSchemaType.KEYWORD),
                        ("track_id", models.PayloadSchemaType.KEYWORD),
                        ("vehicle_type", models.PayloadSchemaType.KEYWORD),
                        ("color", models.PayloadSchemaType.KEYWORD),
                        ("first_ts", models.PayloadSchemaType.FLOAT),
                        ("last_ts", models.PayloadSchemaType.FLOAT),
                    ):
                        self.client.create_payload_index(self.collection, field, schema)
                config = self.client.get_collection(self.collection).config.params.vectors
                if not isinstance(config, models.VectorParams) or (config.size, config.distance) != (self.dim, models.Distance.COSINE):
                    raise ValueError("Incompatible collection. Use an empty DFN5B namespace and replay sources.")
                return
            except ValueError:
                raise
            except Exception as exc:  # qdrant not up yet in docker-compose
                if attempt == retries:
                    raise
                logger.warning("Qdrant not ready (%s/%s): %s", attempt, retries, exc)
                time.sleep(delay)

    def frame_index(self, suffix: str, dim: int) -> "VectorIndex":
        frames = VectorIndex(self.client, f"{self.collection}_frames_{suffix}", dim)
        frames.ensure(retries=1)
        config = self.client.get_collection(frames.collection).config.params.vectors
        if not isinstance(config, models.VectorParams) or config.size != dim or config.distance != models.Distance.COSINE:
            raise ValueError("Incompatible frame collection")
        return frames

    @timed("vector_database", "index")
    def upsert(self, track_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        self.client.upsert(
            self.collection,
            points=[models.PointStruct(id=point_id(track_id), vector=vector, payload={**payload, "track_id": track_id})],
            wait=True,
        )

    @timed("vector_database", "update_payload")
    def set_payload(self, track_id: str, payload: dict[str, Any]) -> None:
        self.client.set_payload(self.collection, payload=payload, points=[point_id(track_id)], wait=True)

    @timed("vector_database", "search")
    def search(self, vector: list[float], flt: VectorFilter | None, limit: int) -> list[VectorHit]:
        response = self.client.query_points(
            self.collection,
            query=vector,
            query_filter=flt.to_qdrant() if flt else None,
            limit=limit,
            with_payload=True,
            search_params=models.SearchParams(hnsw_ef=max(128, limit)),
        )
        return [VectorHit(str(p.payload["track_id"]), float(p.score), dict(p.payload)) for p in response.points]

    @timed("vector_database", "read_vector")
    def vector_of(self, track_id: str) -> list[float] | None:
        points = self.client.retrieve(self.collection, ids=[point_id(track_id)], with_vectors=True)
        if not points:
            return None
        vector = points[0].vector
        return list(vector) if isinstance(vector, list) else None

    def delete_run(self, run_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="run_id", match=models.MatchValue(value=run_id))])
            ),
            wait=True,
        )

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def ping(self) -> bool:
        try:
            self.client.collection_exists(self.collection)
            return True
        except Exception:
            return False
