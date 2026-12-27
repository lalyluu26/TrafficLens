from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import EngineAi, make_engine  # noqa: E402

from trafficlens.api.container import Container  # noqa: E402
from trafficlens.api.main import create_app  # noqa: E402
from trafficlens.core.config import Settings  # noqa: E402
from trafficlens.db.session import Database  # noqa: E402
from trafficlens.infra.bus import InMemoryBus  # noqa: E402
from trafficlens.infra.storage import LocalObjectStore  # noqa: E402
from trafficlens.infra.vectors import VectorIndex  # noqa: E402

DATASET = """
cameras:
  - id: CAM-01
    name: Giao lộ A
    location: Giao lộ A · Vị trí mô phỏng
    aliases: [Hàng Xanh, ngã tư Hàng Xanh]
  - id: CAM-02
    name: Đại lộ B
    location: Đại lộ B · Vị trí mô phỏng
  - id: CAM-03
    name: Đường C
    location: Đường C · Vị trí mô phỏng
edges:
  - {from: CAM-01, to: CAM-02, min_seconds: 1, max_seconds: 120}
  - {from: CAM-02, to: CAM-03, min_seconds: 1, max_seconds: 120}
videos:
  - {file: cam1.mp4, recorded_at: "2026-11-30T07:00:00+07:00"}
  - {file: cam2.mp4, recorded_at: "2026-11-30T07:00:10+07:00"}
  - {file: cam3.mp4, recorded_at: "2026-11-30T07:00:20+07:00"}
"""


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(DATASET, encoding="utf-8")
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'tl.db'}",
        storage_backend="local",
        local_storage_dir=tmp_path / "objects",
        cache_dir=tmp_path / "cache",
        qdrant_url=":memory:",
        bus_backend="memory",
        offline_backend="spark",  # Existing tests exercise the simulator/Spark harness.
        dataset_config=dataset,
        sample_fps=2,
        offline_speed=0,
        track_timeout_seconds=3.0,
        public_api_url="http://testserver/api",
    )


@pytest.fixture
def bus() -> InMemoryBus:
    bus = InMemoryBus()
    bus.register(["tl.control"], "trafficlens-simulator")
    bus.register(["tl.frames"], "spark")
    bus.register(["tl.progress", "tl.events"], "trafficlens-api")
    return bus


@pytest.fixture
def ai() -> EngineAi:
    return EngineAi(make_engine())


@pytest.fixture
def container(settings: Settings, bus: InMemoryBus, ai: EngineAi) -> Container:
    return Container.build(
        settings,
        db=Database(settings.database_url),
        store=LocalObjectStore(settings.local_storage_dir),
        vectors=VectorIndex.connect(":memory:", settings.qdrant_collection, settings.vector_dim),
        bus=bus,
        ai=ai,
    )


@pytest.fixture
def client(settings: Settings, container: Container) -> TestClient:
    app = create_app(settings, container_factory=lambda _s: container, start_workers=False)
    with TestClient(app) as test_client:
        yield test_client
