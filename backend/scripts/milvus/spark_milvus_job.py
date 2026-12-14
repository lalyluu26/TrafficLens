"""Spark job of the Milvus overlay: the original spark/stream_job.py, traffic events indexed in Milvus.

Submitted by docker-compose.milvus.yml (service spark-stream)::

    spark-submit --master spark://spark-master:7077 ... /opt/overlay/spark_milvus_job.py

The original module runs unchanged: Kafka source with checkpointed offsets, micro-batches, heartbeat and
BatchProcessor (AI → tracks → PostgreSQL + vector index + thumbnails, online cross-camera linking). Its main()
connects the vector index through the module-level name ``VectorIndex``
(``VectorIndex.connect(settings.qdrant_url, settings.qdrant_collection, settings.vector_dim)``); this entry point
binds that name to ``MilvusInPlaceOfQdrant`` before calling main(), so the same call returns a MilvusVectorIndex.
spark/stream_job.py itself is not edited, and nothing else in it is replaced.

Lives outside the milvus_overlay package on purpose: spark-submit puts the script's folder first on sys.path.
"""

from __future__ import annotations

import logging

from spark import stream_job  # /app/spark/stream_job.py (PYTHONPATH=/app in the Spark image)

from milvus_overlay.config import MilvusSettings
from milvus_overlay.vectors import MilvusVectorIndex

logger = logging.getLogger("trafficlens.spark.milvus")


class MilvusInPlaceOfQdrant:
    """Stands for ``VectorIndex`` inside stream_job.main(): same connect() call, a Milvus index behind it."""

    @staticmethod
    def connect(_qdrant_url: str, _qdrant_collection: str, dim: int) -> MilvusVectorIndex:
        milvus = MilvusSettings()
        logger.info("Milvus overlay: Spark driver indexes traffic events in %s, collection %r",
                    milvus.uri, milvus.collection)
        return MilvusVectorIndex.connect(milvus, dim)


def main() -> None:
    stream_job.VectorIndex = MilvusInPlaceOfQdrant  # type: ignore[assignment,misc]
    stream_job.main()


if __name__ == "__main__":
    main()
