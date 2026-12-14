"""Milvus vector index of traffic events, a drop-in for trafficlens.infra.vectors.VectorIndex (Qdrant).

One entity = one traffic event: a track, i.e. one vehicle (or person) seen by one camera during one run, with its
CLIP appearance embedding and the event attributes. The same index serves the three lookups of the system:

* text search  "xe tải màu trắng ở ngã tư Hàng Xanh"  → CLIP text vector, ranked among the PostgreSQL pre-filter;
* image search "tìm xe giống khung hình này"           → vector of the reference track, filtered by run / camera;
* trace        "... rồi đi đâu?" and online MTMC linking → Re-ID among the tracks of the next / previous camera
                                                         inside the travel-time window of the camera graph.

Every lookup is a hybrid query: ANN on ``embedding`` + a boolean filter on typed scalar fields.

Collection schema (created on first start, then loaded):

  track_id      VARCHAR(256)  primary key, the TrackRow id ("r_{run}_{sec}_{no}")
  embedding     FLOAT_VECTOR(TL_VECTOR_DIM)  HNSW, metric COSINE
  camera_id     VARCHAR  partition key: a filter by camera only searches that camera's partition
  run_id        VARCHAR  INVERTED   (Reset / Delete of a run = delete by run_id)
  vehicle_type  VARCHAR  INVERTED, nullable
  color         VARCHAR  INVERTED, nullable
  global_id     VARCHAR  INVERTED, nullable (one identity across cameras)
  first_ts      DOUBLE   STL_SORT   (epoch seconds; travel-time windows)
  last_ts       DOUBLE   STL_SORT
  + dynamic fields: motion, activity, plate, plate_conf, best_ts and any key added by set_payload

Behaviour kept identical to the Qdrant index, so services and thresholds need no change:
* score = cosine similarity (Milvus COSINE returns the similarity, larger is closer), like Qdrant's COSINE score;
* payload = every stored key plus "track_id", without the vector;
* writes are visible to the next read (consistency level Strong by default, Qdrant used wait=True);
* set_payload merges keys into the stored payload, the vector is kept.
"""

from __future__ import annotations

from trafficlens.core.performance import timed

import dataclasses
import logging
import time
from typing import Any

from pymilvus import DataType, MilvusClient

from trafficlens.infra.vectors import VectorFilter, VectorHit

from .config import MilvusSettings

logger = logging.getLogger(__name__)

PRIMARY_FIELD = "track_id"
VECTOR_FIELD = "embedding"
PARTITION_KEY = "camera_id"
METRIC = "COSINE"
MAX_TOP_K = 16384  # Milvus limit of one search (limit + offset)
_MAX_VARCHAR = 256

# Typed scalar fields: (name, nullable). camera_id and run_id are always present in the pipeline payload.
_STRING_FIELDS: tuple[tuple[str, bool], ...] = (
    (PARTITION_KEY, False),
    ("run_id", False),
    ("vehicle_type", True),
    ("color", True),
    ("global_id", True),
)
_TIME_FIELDS: tuple[str, ...] = ("first_ts", "last_ts")
_NULLABLE = tuple(name for name, nullable in _STRING_FIELDS if nullable)

# VectorFilter fields translated by milvus_filter(); a field added to the original dataclass later fails loudly
# instead of being ignored (a silently dropped filter would return wrong events).
_HANDLED_FILTER_FIELDS = frozenset(
    {
        "camera_ids", "vehicle_types", "colors", "run_ids", "track_ids", "exclude_track_ids",
        "first_ts_min", "first_ts_max", "last_ts_min", "last_ts_max",
    }
)


class MilvusSchemaError(RuntimeError):
    """The existing collection cannot hold the vectors of this deployment (wrong dimension or primary key)."""


def milvus_filter(flt: VectorFilter | None) -> tuple[str, dict[str, Any]]:
    """``VectorFilter`` → Milvus boolean expression + filter-templating parameters.

    Values are passed as ``filter_params`` ({name} placeholders), never formatted into the expression, so camera
    ids, plates or track ids containing quotes cannot change the query. Semantics follow ``VectorFilter.to_qdrant``:
    every given condition must hold (AND), an empty list means "no condition", ranges are inclusive, an event
    whose field is null never matches an ``in`` condition on that field.
    """
    if flt is None:
        return "", {}
    unknown = {
        f.name for f in dataclasses.fields(flt)
        if f.name not in _HANDLED_FILTER_FIELDS and getattr(flt, f.name) not in (None, [], ())
    }
    if unknown:
        raise NotImplementedError(f"VectorFilter fields not translated to Milvus: {sorted(unknown)}")

    clauses: list[str] = []
    params: dict[str, Any] = {}

    def any_of(field: str, values: list[str] | None, param: str) -> None:
        if values:
            clauses.append(f"{field} in {{{param}}}")
            params[param] = [str(v) for v in values]

    any_of(PARTITION_KEY, flt.camera_ids, "camera_ids")
    any_of("vehicle_type", flt.vehicle_types, "vehicle_types")
    any_of("color", flt.colors, "colors")
    any_of("run_id", flt.run_ids, "run_ids")
    any_of(PRIMARY_FIELD, flt.track_ids, "track_ids")
    for field, lo, hi in (
        ("first_ts", flt.first_ts_min, flt.first_ts_max),
        ("last_ts", flt.last_ts_min, flt.last_ts_max),
    ):
        if lo is not None:
            clauses.append(f"{field} >= {{{field}_min}}")
            params[f"{field}_min"] = float(lo)
        if hi is not None:
            clauses.append(f"{field} <= {{{field}_max}}")
            params[f"{field}_max"] = float(hi)
    if flt.exclude_track_ids:
        clauses.append(f"{PRIMARY_FIELD} not in {{exclude_track_ids}}")
        params["exclude_track_ids"] = [str(v) for v in flt.exclude_track_ids]
    return " and ".join(clauses), params


class MilvusVectorIndex:
    """Track appearance embeddings in Milvus; the public methods are those of ``VectorIndex``."""

    def __init__(
        self,
        client: MilvusClient,
        collection: str,
        dim: int,
        *,
        consistency_level: str = "Strong",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 128,
        search_ef: int = 128,
        num_partitions: int = 16,
        timeout: float = 30.0,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        self.consistency_level = consistency_level
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.search_ef = search_ef
        self.num_partitions = num_partitions
        self.timeout = timeout

    # ------------------------------------------------------------------ connection and schema
    @classmethod
    def connect(cls, settings: MilvusSettings, dim: int) -> "MilvusVectorIndex":
        """Connect, create the collection if needed and load it. Retries while Milvus is starting."""
        retries = max(1, settings.connect_retries)
        for attempt in range(1, retries + 1):
            try:
                client = MilvusClient(uri=settings.uri, token=settings.token, timeout=settings.timeout_seconds)
                if settings.db_name and settings.db_name != "default":
                    if settings.db_name not in client.list_databases():
                        client.create_database(settings.db_name)
                    client.using_database(settings.db_name)
                index = cls(
                    client,
                    settings.collection,
                    dim,
                    consistency_level=settings.consistency_level,
                    hnsw_m=settings.hnsw_m,
                    hnsw_ef_construction=settings.hnsw_ef_construction,
                    search_ef=settings.search_ef,
                    num_partitions=settings.num_partitions,
                    timeout=settings.timeout_seconds,
                )
                index.ensure()
                logger.info("Milvus %s: collection %r ready (%s entities)", settings.uri, settings.collection,
                            index.count())
                return index
            except MilvusSchemaError:
                raise
            except Exception as exc:  # Milvus not up yet in docker-compose
                if attempt == retries:
                    raise
                logger.warning("Milvus not ready (%s/%s): %s", attempt, retries, exc)
                time.sleep(settings.connect_delay_seconds)
        raise AssertionError("unreachable")

    def frame_index(self, suffix: str, dim: int) -> "MilvusVectorIndex":
        frames = MilvusVectorIndex(
            self.client, f"{self.collection}_frames_{suffix}", dim,
            consistency_level=self.consistency_level, hnsw_m=16, hnsw_ef_construction=200,
            search_ef=self.search_ef, num_partitions=self.num_partitions, timeout=self.timeout,
        )
        frames.ensure()
        return frames

    def ensure(self) -> None:
        if self.client.has_collection(self.collection, timeout=self.timeout):
            self._check_schema()
        else:
            self._create()
        self.client.load_collection(self.collection, timeout=self.timeout)

    def _create(self) -> None:
        schema = MilvusClient.create_schema(
            auto_id=False,
            enable_dynamic_field=True,
            description="TrafficLens traffic events: one track (vehicle or person at one camera) per entity",
        )
        schema.add_field(PRIMARY_FIELD, DataType.VARCHAR, max_length=_MAX_VARCHAR, is_primary=True)
        schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=self.dim)
        for name, nullable in _STRING_FIELDS:
            extra: dict[str, Any] = {"is_partition_key": True} if name == PARTITION_KEY else {}
            if nullable:
                extra["nullable"] = True
            schema.add_field(name, DataType.VARCHAR, max_length=_MAX_VARCHAR, **extra)
        for name in _TIME_FIELDS:
            schema.add_field(name, DataType.DOUBLE)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name=VECTOR_FIELD,
            index_type="HNSW",
            metric_type=METRIC,
            params={"M": self.hnsw_m, "efConstruction": self.hnsw_ef_construction},
        )
        for name, _ in _STRING_FIELDS:
            index_params.add_index(field_name=name, index_type="INVERTED")
        for name in _TIME_FIELDS:
            index_params.add_index(field_name=name, index_type="STL_SORT")

        self.client.create_collection(
            self.collection,
            schema=schema,
            index_params=index_params,
            consistency_level=self.consistency_level,
            num_partitions=self.num_partitions,
            timeout=self.timeout,
        )
        logger.info("Milvus collection %r created (dim %s, HNSW/%s)", self.collection, self.dim, METRIC)

    def _check_schema(self) -> None:
        info = self.client.describe_collection(self.collection, timeout=self.timeout)
        fields = {f["name"]: f for f in info.get("fields", [])}
        primary = next((name for name, f in fields.items() if f.get("is_primary")), None)
        vector = fields.get(VECTOR_FIELD)
        dim = int((vector or {}).get("params", {}).get("dim", -1))
        if primary != PRIMARY_FIELD or dim != self.dim:
            raise MilvusSchemaError(
                f"Milvus collection {self.collection!r} has primary key {primary!r} and {VECTOR_FIELD!r} dim {dim}, "
                f"this deployment needs {PRIMARY_FIELD!r} and dim {self.dim} (TL_VECTOR_DIM). "
                "Use another TL_MILVUS_COLLECTION, or drop the collection and re-process the videos."
            )

    # ------------------------------------------------------------------ VectorIndex interface
    @timed("vector_database", "index")
    def upsert(self, track_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        self.client.upsert(self.collection, data=[self._entity(track_id, vector, payload)], timeout=self.timeout)

    @timed("vector_database", "update_payload")
    def set_payload(self, track_id: str, payload: dict[str, Any]) -> None:
        """Merge ``payload`` into the stored event (Qdrant set_payload): read the entity, update, upsert it back.

        Read-modify-write is safe here because one process writes events: the Spark driver (BatchProcessor).
        """
        rows = self.client.get(
            self.collection,
            ids=[track_id],
            output_fields=["*", VECTOR_FIELD],
            consistency_level=self.consistency_level,
            timeout=self.timeout,
        )
        if not rows:
            logger.warning("set_payload: event %s is not in Milvus collection %r", track_id, self.collection)
            return
        row = dict(rows[0])
        vector = row.pop(VECTOR_FIELD)
        row.update(payload)
        self.upsert(track_id, vector, row)

    @timed("vector_database", "search")
    def search(self, vector: list[float], flt: VectorFilter | None, limit: int) -> list[VectorHit]:
        limit = min(int(limit), MAX_TOP_K)
        if limit < 1:
            return []
        expr, params = milvus_filter(flt)
        result = self.client.search(
            self.collection,
            data=[[float(x) for x in vector]],
            anns_field=VECTOR_FIELD,
            filter=expr,
            filter_params=params,
            limit=limit,
            output_fields=["*"],
            search_params={"metric_type": METRIC, "params": {"ef": max(self.search_ef, limit)}},
            consistency_level=self.consistency_level,
            timeout=self.timeout,
        )
        hits: list[VectorHit] = []
        for hit in result[0] if result else []:
            # pymilvus 2.5 keys a hit by the primary-field name; older clients used "id".
            pk = hit.get(PRIMARY_FIELD)
            track_id = str(pk if pk is not None else hit.get("id"))
            payload = dict(hit.get("entity") or {})
            payload.pop(VECTOR_FIELD, None)
            payload[PRIMARY_FIELD] = track_id
            hits.append(VectorHit(track_id, float(hit["distance"]), payload))
        return hits

    @timed("vector_database", "read_vector")
    def vector_of(self, track_id: str) -> list[float] | None:
        rows = self.client.get(
            self.collection,
            ids=[track_id],
            output_fields=[VECTOR_FIELD],
            consistency_level=self.consistency_level,
            timeout=self.timeout,
        )
        if not rows:
            return None
        return [float(x) for x in rows[0][VECTOR_FIELD]]

    def delete_run(self, run_id: str) -> None:
        self.client.delete(
            self.collection, filter="run_id == {run_id}", filter_params={"run_id": run_id}, timeout=self.timeout
        )

    def count(self) -> int:
        rows = self.client.query(
            self.collection,
            filter="",
            output_fields=["count(*)"],
            consistency_level=self.consistency_level,
            timeout=self.timeout,
        )
        return int(rows[0]["count(*)"]) if rows else 0

    def ping(self) -> bool:
        try:
            self.client.has_collection(self.collection, timeout=5)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ helpers
    def _entity(self, track_id: str, vector: list[float], payload: dict[str, Any]) -> dict[str, Any]:
        row = {k: v for k, v in payload.items() if k not in (PRIMARY_FIELD, VECTOR_FIELD)}
        for name in _NULLABLE:  # a nullable scalar missing from the payload is stored as null
            row.setdefault(name, None)
        row[PRIMARY_FIELD] = track_id
        row[VECTOR_FIELD] = [float(x) for x in vector]
        return row
