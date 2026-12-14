"""Spark Structured Streaming job: ``tl.frames`` (Kafka) → AI → keyframes (PostgreSQL + Qdrant + MinIO).

Submitted by docker-compose::

    spark-submit --master spark://spark-master:7077 \
      --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3 /app/spark/stream_job.py

Spark provides the Kafka source with checkpointed offsets (replay after failure, Kappa architecture),
micro-batching with a bounded batch size (back-pressure towards the AI service) and JSON parsing on the
executors. Ordered run chunks are routed from executors to durable AI workers.
The driver only commits partition offset metadata after all workers acknowledge success.
"""

from __future__ import annotations

import logging
import threading
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from trafficlens.core.config import get_settings
from trafficlens.core.performance import context, identity, measure, wall_latency
from trafficlens.core.logging import configure_logging
from trafficlens.db.session import Database
from trafficlens.infra.bus import build_bus
from trafficlens.pipeline.messages import EventMessage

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
        T.StructField("performance_created_at", T.DoubleType()),
        T.StructField("width", T.IntegerType()),
        T.StructField("height", T.IntegerType()),
        T.StructField("webp_b64", T.StringType()),
        T.StructField("source_frame_no", T.LongType()),
        T.StructField("pts", T.LongType()),
        T.StructField("interval_ms", T.IntegerType()),
        T.StructField("final", T.BooleanType()),
        T.StructField("duration", T.IntegerType()),
    ]
)


def parse_frames(raw: DataFrame) -> DataFrame:
    """Kafka records → typed frame columns (runs on the executors, JVM only: no Python UDF)."""
    return (
        raw.select("partition", "offset", F.from_json(F.col("value").cast("string"), FRAME_SCHEMA, {"mode": "FAILFAST"}).alias("f"))
        .select("partition", "offset", "f.*")
    )


def send_partition(rows):
    """Executor-side bounded requests; shuffle affinity is by run, model affinity by stable hash."""
    import hashlib
    import httpx
    from itertools import groupby
    settings = get_settings()
    urls = settings.ai_worker_urls or [settings.ai_service_url]
    with httpx.Client(timeout=settings.ai_timeout_seconds) as client:
        for run_id, group in groupby(rows, key=lambda row: row.run_id):
            if not run_id:
                raise ValueError("Malformed Kafka frame: missing run_id")
            url = urls[int.from_bytes(hashlib.sha256(run_id.encode()).digest()[:8], "big") % len(urls)]
            chunk = []
            for row in group:
                data = row.asDict()
                data.pop("partition", None)
                data.pop("offset", None)
                chunk.append(data)
                if len(chunk) >= settings.ai_batch_size:
                    client.post(url.rstrip("/") + "/v1/pipeline", json={"frames": chunk}).raise_for_status()
                    chunk = []
            if chunk:
                client.post(url.rstrip("/") + "/v1/pipeline", json={"frames": chunk}).raise_for_status()


def run_partition_hash(key):
    """Use the same stable hash as worker routing; never coalesce independent worker buckets."""
    import hashlib
    if not key[0]:
        raise ValueError("Malformed Kafka frame: missing run_id")
    return int.from_bytes(hashlib.sha256(key[0].encode()).digest()[:8], "big")


def main() -> None:
    configure_logging()
    settings = get_settings()
    db = Database(settings.database_url)
    db.create_schema()
    from trafficlens.pipeline.checkpoint_offsets import restore_committed_offsets
    from trafficlens.pipeline.spark_progress import receive, stage_commit, acknowledge_commits
    restore_committed_offsets(settings, db)
    bus = build_bus(settings.bus_backend, settings.kafka_bootstrap, "trafficlens-spark")
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(5):
            bus.publish(settings.topic_events, "Spark",
                        EventMessage(component="Spark", message="heartbeat:spark.heartbeat").model_dump())


    spark = (
        SparkSession.builder.appName("TrafficLens-FramePipeline")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    frames = parse_frames(
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", settings.kafka_bootstrap)
        .option("subscribe", settings.topic_frames)
        .option("startingOffsets", "earliest")  # first start: replay what the cameras already sent
        .option("failOnDataLoss", "true")
        .option("maxOffsetsPerTrigger", settings.spark_max_offsets_per_trigger)
        .option("kafka.fetch.max.bytes", str(64 * 1024 * 1024))
        .option("kafka.max.partition.fetch.bytes", str(16 * 1024 * 1024))
        .load()
    )

    def handle(batch: DataFrame, batch_id: int) -> None:
        with context(batch_id=str(batch_id)):
            with measure("spark", "micro_batch", input_count=0, unit="frames") as sample:
                batch.persist()
                try:
                    def records():
                        for row in batch.select('partition', 'offset', 'run_id', 'camera_id', 'source_id',
                                                'mode', 'frame_no', 'final', 'duration', 'offset_ms',
                                                'produced_at').toLocalIterator():
                            record = row.asDict()
                            if not record['final']:
                                sample['input_count'] += 1
                                wall_latency(record['produced_at'], time.time(), operation='produced_to_spark_dispatch',
                                             **identity(record), input_count=1, unit='frames',
                                             boundary='post-WebP to driver metadata receipt; Kafka/Spark wait combined')
                            yield record
                    received = receive(db, bus, settings, records())
                    ordered = (
                        batch.withColumn("batch_id", F.lit(str(batch_id))).rdd.map(lambda row: ((row.run_id, row.frame_no, bool(row.final)), row))
                        .repartitionAndSortWithinPartitions(numPartitions=settings.spark_run_partitions,
                                                            partitionFunc=run_partition_hash)
                        .values()
                    )
                    ordered.foreachPartition(send_partition)
                    stage_commit(db, batch_id, received)
                    logger.warning("retrieval batch=%s frames=%s runs=%s sink=ack",
                                   batch_id, sample["input_count"], list(received))
                finally:
                    batch.unpersist()

    query = (
        frames.writeStream.foreachBatch(handle)
        .option("checkpointLocation", settings.spark_checkpoint_dir)
        .trigger(processingTime=f"{settings.spark_trigger_seconds} seconds")
        .start()
    )
    threading.Thread(target=heartbeat, name="spark-heartbeat", daemon=True).start()
    def commits():
        while not stop.is_set():
            try:
                acknowledge_commits(settings, db, bus)
            except Exception:
                logger.exception("Spark commit acknowledgement will be retried")
            stop.wait(1)
    threading.Thread(target=commits, name="spark-commit-relay", daemon=True).start()
    try:
        query.awaitTermination()
    finally:
        stop.set()
        bus.close()


if __name__ == "__main__":
    main()
