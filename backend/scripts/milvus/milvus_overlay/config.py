"""Settings of the Milvus overlay: environment variables ``TL_MILVUS_*``.

The ``TL_*`` settings of trafficlens.core.config are read as they are (vector_dim, search_limit, thresholds...);
TL_QDRANT_URL / TL_QDRANT_COLLECTION are simply not used by the overlay processes.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class MilvusSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TL_MILVUS_", env_file=".env", extra="ignore")

    uri: str = "http://localhost:19530"
    token: str = ""  # "user:password" when Milvus authorization is on, or a Zilliz Cloud API key
    db_name: str = ""  # "" = database "default"; another name is created on first start
    collection: str = "traffic_events"
    # Strong = read-your-writes, like Qdrant's upsert(wait=True): a track written by the Spark driver is linked
    # to the next camera's tracks a few seconds later, and Reset/Delete must be visible at once in the API.
    consistency_level: str = "Strong"
    hnsw_m: int = 16  # same graph as the Qdrant collection (m=16, ef_construct=128, hnsw_ef=128)
    hnsw_ef_construction: int = 128
    search_ef: int = 128  # raised to the requested limit when larger (Milvus requires ef >= limit)
    num_partitions: int = 16  # partitions of the partition key camera_id
    timeout_seconds: float = 30.0
    connect_retries: int = 30  # Milvus standalone needs ~30-90 s on first start in docker-compose
    connect_delay_seconds: float = 3.0
