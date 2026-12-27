"""Chạy TrafficLens trong MỘT process, không cần Docker/Kafka/Spark/PostgreSQL.

Thay hạ tầng bằng các thành phần in-process (giống bộ test của backend):
  - SQLite in-memory                    thay PostgreSQL
  - Qdrant ``:memory:``                 thay Qdrant server
  - ``InMemoryBus``                     thay Kafka
  - ``LocalObjectStore``                thay MinIO/S3
  - Simulator + BatchProcessor chạy     thay Spark (cùng process, qua bus)
  - AI: mặc định dùng YOLOv8 + CLIP thật nếu đã cài ``requirements/ai.txt``;
        dùng ``--fake-ai`` để test nhanh không cần tải model.

Cách dùng (PowerShell/CMD):
    cd backend
    .venv\\Scripts\\python scripts\\run_local.py --fake-ai
    .venv\\Scripts\\python scripts\\run_local.py            # AI thật

Sau đó chạy frontend ở chế độ API (xem README hoặc .env.local):
    VITE_SERVICE_MODE=api
    VITE_API_BASE_URL=http://localhost:8000/api
    npm run dev
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from trafficlens.api.container import Container  # noqa: E402
from trafficlens.api.main import create_app  # noqa: E402
from trafficlens.core.config import Settings  # noqa: E402
from trafficlens.core.logging import configure_logging  # noqa: E402
from trafficlens.infra.bus import InMemoryBus, build_bus  # noqa: E402
from trafficlens.pipeline.messages import EventMessage, ProgressMessage  # noqa: E402
from trafficlens.pipeline.processor import BatchProcessor  # noqa: E402
from trafficlens.simulator.main import SimulatorService  # noqa: E402
from trafficlens.simulator.player import VideoCache  # noqa: E402

logger = logging.getLogger("trafficlens.local")


class LocalAiAdapter:
    """``AiBackend`` gọi InferenceEngine ngay trong process thay vì HTTP tới service ``ai``."""

    def __init__(self, engine) -> None:
        self.engine = engine

    def detect(self, frames):
        return self.engine.detect(frames)

    def embed_text(self, texts):
        return self.engine.embed_text(texts)

    def embed_image(self, image_b64):
        return self.engine.embed_image(image_b64)

    def release_run(self, run_id):
        self.engine.release(run_id)

    def health(self) -> bool:
        return True


def build_real_ai(settings: Settings) -> LocalAiAdapter:
    from trafficlens.ai.engine import InferenceEngine, TrackerFactory
    from trafficlens.ai.models import ClipImageEmbedder, MultilingualTextEmbedder, PaddlePlateReader, YoloDetector

    logger.info(
        "Đang nạp model AI thật trên %s: %s, %s, %s",
        settings.device,
        settings.detector_weights,
        settings.image_embed_model,
        settings.text_embed_model,
    )
    plate_reader = PaddlePlateReader() if settings.enable_ocr else None
    engine = InferenceEngine(
        detector=YoloDetector(settings.detector_weights, settings.detector_confidence, settings.device),
        image_embedder=ClipImageEmbedder(settings.image_embed_model, settings.device),
        text_embedder=MultilingualTextEmbedder(settings.text_embed_model, settings.device),
        tracker_factory=TrackerFactory(settings.sample_fps, settings.track_timeout_seconds),
        plate_reader=plate_reader,
    )
    return LocalAiAdapter(engine)


def build_fake_ai(settings: Settings) -> LocalAiAdapter:
    sys.path.insert(0, str(BACKEND / "tests"))
    from fakes import EngineAi, make_engine  # type: ignore

    logger.info("Dùng AI giả lập (khối sáng thay YOLO/CLIP) — nhanh, không cần tải model.")
    return EngineAi(make_engine(settings.sample_fps))  # type: ignore[return-value]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrafficLens local single-process runner (no Docker)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--fake-ai", action="store_true", help="Dùng AI giả lập (không cần torch/YOLO/CLIP)")
    parser.add_argument("--fps", type=int, default=1, help="Số frame mẫu mỗi giây (mặc định 1 cho máy yếu)")
    parser.add_argument("--batch-size", type=int, default=4, help="Số frame mỗi lần gọi AI (mặc định 4)")
    parser.add_argument("--data-dir", type=Path, default=BACKEND / "data" / "local", help="Nơi lưu video/ảnh/cache")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    data_dir: Path = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    db_file = data_dir / "local.db"
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(db_file) + suffix).unlink(missing_ok=True)

    settings = Settings(
        database_url=f"sqlite:///{db_file.as_posix()}",  # file DB dùng chung giữa các thành phần trong process
        storage_backend="local",
        local_storage_dir=data_dir / "objects",
        cache_dir=data_dir / "cache",
        qdrant_url=":memory:",
        bus_backend="memory",
        airflow_enabled=False,
        dataset_config=BACKEND / "config" / "dataset.yaml",
        public_api_url=f"http://localhost:{args.port}/api",
        sample_fps=max(1, args.fps),
        offline_speed=0,  # Offline giải mã không chờ (nhanh nhất)
        ai_batch_size=max(1, args.batch_size),
        ai_retries=1,
        ai_retry_backoff_seconds=0.0,
    )

    try:
        ai = build_fake_ai(settings) if args.fake_ai else build_real_ai(settings)
    except Exception as exc:
        if not args.fake_ai:
            logger.error(
                "Không nạp được AI thật (%s: %s).\n"
                "Cài thêm: pip install -r requirements/ai.txt (và torch CPU trước, xem Dockerfile.ai),\n"
                "hoặc chạy tạm với --fake-ai.",
                exc.__class__.__name__,
                exc,
            )
            raise SystemExit(2) from exc
        raise

    bus = build_bus("memory", "", "trafficlens-local")
    assert isinstance(bus, InMemoryBus)
    container = Container.build(settings, bus=bus, ai=ai)

    simulator = SimulatorService(settings, bus, VideoCache(container.ctx.store, Path(settings.cache_dir)))
    processor = BatchProcessor.from_settings(
        settings, container.ctx.db, container.ctx.ai, container.ctx.store, container.ctx.vectors, bus
    )

    stop = threading.Event()

    def pump_loop() -> None:
        """Thay Spark + worker AI: lấy frame từ bus, chạy BatchProcessor, phát progress."""
        group_sim = f"{settings.consumer_group_prefix}-simulator"
        group_pipeline = "local-spark"
        group_api = f"{settings.consumer_group_prefix}-api"
        while not stop.is_set():
            try:
                bus.drain([settings.topic_control], group_sim, simulator.handle)
                frames: list[dict] = []
                bus.drain([settings.topic_frames], group_pipeline, lambda _t, p: frames.append(p))
                size = max(1, settings.ai_batch_size)
                for i in range(0, len(frames), size):
                    chunk = frames[i : i + size]
                    try:
                        processor.process(chunk)
                    except Exception as exc:  # báo lỗi lên UI thay vì chết im lặng
                        logger.exception("Pipeline xử lý chunk thất bại")
                        frame = chunk[-1]
                        bus.publish(
                            settings.topic_events,
                            "Local Pipeline",
                            EventMessage(component="Local Pipeline", level="error", message=str(exc)).model_dump(),
                        )
                        bus.publish(
                            settings.topic_progress,
                            frame["camera_id"],
                            ProgressMessage(
                                run_id=frame["run_id"], camera_id=frame["camera_id"], stage="ai",
                                value=0, error=str(exc),
                            ).model_dump(),
                        )
                        continue
                    for frame in chunk:
                        bus.publish(
                            settings.topic_progress,
                            frame["camera_id"],
                            ProgressMessage(
                                run_id=frame["run_id"],
                                camera_id=frame["camera_id"],
                                stage="committed",
                                value=frame["duration"] if frame.get("final") else frame["offset_ms"] // 1000,
                                total_frames=frame["frame_no"] if frame.get("final") else frame["frame_no"] + 1,
                                finished=bool(frame.get("final")),
                            ).model_dump(),
                        )
                bus.drain([settings.topic_progress, settings.topic_events], group_api, container.handle_message)
            except Exception:
                logger.exception("Lỗi vòng lặp pipeline local")
            stop.wait(0.05)

    pump = threading.Thread(target=pump_loop, name="local-pipeline", daemon=True)
    pump.start()

    app = create_app(settings, container_factory=lambda _s: container, start_workers=False)
    import uvicorn

    logger.info("TrafficLens local API: http://localhost:%s/api  (AI: %s)", args.port, "fake" if args.fake_ai else "real")
    logger.info("Frontend: đặt VITE_SERVICE_MODE=api và VITE_API_BASE_URL=http://localhost:%s/api rồi chạy npm run dev", args.port)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning"))
    try:
        server.run()
    finally:
        stop.set()
        pump.join(timeout=5)
        simulator.stop.set()
        for run_id in list(simulator.players):
            simulator._stop_run(run_id)


if __name__ == "__main__":
    main()
