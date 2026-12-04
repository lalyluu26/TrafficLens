"""Spark Structured Streaming job: ``tl.frames`` (Kafka) → AI → tracks (PostgreSQL + Qdrant + MinIO).

Submitted by docker-compose::

    spark-submit --master spark://spark-master:7077 \
      --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3 /app/spark/stream_job.py

Spark provides the Kafka source with checkpointed offsets (replay after failure, Kappa architecture),
micro-batching with a bounded batch size (back-pressure towards the AI service) and JSON parsing on the
executors. Each micro-batch is handed to ``BatchProcessor`` on the driver, which keeps the per-run
trajectory state between batches.
"""

from __future__ import annotations

import logging
import threading

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from trafficlens.core.config import get_settings
from trafficlens.core.logging import configure_logging
from trafficlens.db.session import Database
from trafficlens.infra.ai_client import HttpAiClient
from trafficlens.infra.bus import build_bus
from trafficlens.infra.storage import build_store
from trafficlens.infra.vectors import VectorIndex
from trafficlens.pipeline.messages import EventMessage
from trafficlens.pipeline.processor import BatchProcessor

logger = logging.getLogger("trafficlens.spark")

FRAME_SCHEMA = T.StructType(
    [
        T.StructField("run_id", T.StringType()),
        T.StructField("camera_id", T.StringType()),
        T.StructField("source_id", T.StringType()),
        T.StructField("mode", T.StringType()),
        T.StructField("frame_no", T.LongType()),
        T.StructField("offset_ms", T.LongType()),
        T.StructField("event_time", T.StringType()),
        T.StructField("produced_at", T.DoubleType()),
        T.StructField("width", T.IntegerType()),
        T.StructField("height", T.IntegerType()),
        T.StructField("jpeg_b64", T.StringType()),
        T.StructField("final", T.BooleanType()),
        T.StructField("duration", T.IntegerType()),
    ]
)


def parse_frames(raw: DataFrame) -> DataFrame:
    """Kafka records → typed frame columns (runs on the executors, JVM only: no Python UDF)."""
    return (
        raw.select(F.from_json(F.col("value").cast("string"), FRAME_SCHEMA).alias("f"))
        .select("f.*")
        .where(F.col("run_id").isNotNull())
    )


def batch_rows(batch: DataFrame) -> list[dict]:
    """Collect one micro-batch on the driver, ordered by run then frame (end-of-run marker last)."""
    rows = [row.asDict() for row in batch.orderBy("run_id", "final", "frame_no").collect()]
    for row in rows:
        row["final"] = bool(row.get("final"))
        row["jpeg_b64"] = row.get("jpeg_b64") or ""
        row["width"] = row.get("width") or 0
        row["height"] = row.get("height") or 0
        row["duration"] = row.get("duration") or 0
    return rows


def main() -> None:
    configure_logging()
    settings = get_settings()
    db = Database(settings.database_url)
    db.create_schema()
    bus = build_bus(settings.bus_backend, settings.kafka_bootstrap, "trafficlens-spark")
    processor = BatchProcessor.from_settings(
        settings,
        db,
        HttpAiClient(settings.ai_service_url, settings.ai_timeout_seconds),
        build_store(settings),
        VectorIndex.connect(settings.qdrant_url, settings.qdrant_collection, settings.vector_dim),
        bus,
    )

    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(5):
            bus.publish(settings.topic_events, "Spark",
                        EventMessage(component="Spark", message="heartbeat:spark.heartbeat").model_dump())

    threading.Thread(target=heartbeat, name="spark-heartbeat", daemon=True).start()

    spark = (
        SparkSession.builder.appName("TrafficLens-FramePipeline")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    frames = parse_frames(
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", settings.kafka_bootstrap)
        .option("subscribe", settings.topic_frames)
        .option("startingOffsets", "earliest")  # first start: replay what the cameras already sent
        .option("failOnDataLoss", "false")
        .option("maxOffsetsPerTrigger", settings.spark_max_offsets_per_trigger)
        .option("kafka.fetch.max.bytes", str(64 * 1024 * 1024))
        .option("kafka.max.partition.fetch.bytes", str(16 * 1024 * 1024))
        .load()
    )

    def handle(batch: DataFrame, batch_id: int) -> None:
        rows = batch_rows(batch)
        if rows:
            logger.info("Micro-batch %s: %s frames", batch_id, len(rows))
            processor.process(rows)

    query = (
        frames.writeStream.foreachBatch(handle)
        .option("checkpointLocation", settings.spark_checkpoint_dir)
        .trigger(processingTime=f"{settings.spark_trigger_seconds} seconds")
        .start()
    )
    try:
        query.awaitTermination()
    finally:
        stop.set()
        bus.close()


if __name__ == "__main__":
    main()
