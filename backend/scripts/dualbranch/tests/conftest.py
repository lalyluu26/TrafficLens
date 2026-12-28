"""The original fixtures of backend/tests/conftest.py (settings, bus, container), loaded under another name. The
overlay is installed for one test at a time and every original function is put back afterwards."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

# As docker-compose.aifix.yml: the overlay is written for CLIP vectors and ByteTrack, not for the Re-ID default.
os.environ.setdefault("TL_EMBEDDING_BACKEND", "clip")
os.environ.setdefault("TL_TRACKER_BACKEND", "bytetrack")

BACKEND = Path(__file__).resolve().parents[3]
for _path in (BACKEND / "scripts" / "dualbranch", BACKEND / "tests", BACKEND):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_spec = importlib.util.spec_from_file_location("trafficlens_tests_conftest", BACKEND / "tests" / "conftest.py")
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
settings, bus, container = (getattr(_original, name) for name in ("settings", "bus", "container"))

from fakes import EngineAi  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import scene  # noqa: E402
from dualbranch_overlay import ingest, journey, linking, routes, services  # noqa: E402
from dualbranch_overlay.config import DualSettings  # noqa: E402


def hooked_attributes():
    from trafficlens.ai import engine
    from trafficlens.api.container import Container
    from trafficlens.nlq.understanding import QueryUnderstanding
    from trafficlens.pipeline import aggregation, processor
    from trafficlens.pipeline.linking import CrossCameraLinker
    from trafficlens.services.results import ResultMapper
    from trafficlens.services.search_service import SearchService
    from trafficlens.services.trace_service import TraceService

    return [
        (engine, "without_riders"), (engine, "update_tracker"), (engine, "crop_box"), (engine, "decode"),
        (processor.BatchProcessor, "_observe"), (processor.TrackSink, "_write_one"), (aggregation.TrackAggregator, "_build"),
        (CrossCameraLinker, "_best"), (QueryUnderstanding, "parse"), (SearchService, "prepare"),
        (SearchService, "_text_candidates"), (SearchService, "execute"), (SearchService, "_rerank_image_candidates"),
        (ResultMapper, "load"), (ResultMapper, "boxes"), (Container, "build"),
    ]


@pytest.fixture
def dual(tmp_path) -> DualSettings:
    return DualSettings(encoder_dir=tmp_path / "encoders", _env_file=None)


@pytest.fixture
def overlay(dual, monkeypatch) -> DualSettings:
    for owner, name in hooked_attributes():
        monkeypatch.setattr(owner, name, getattr(owner, name))  # remembers the original for the end of the test
    ingest.install_engine_hooks(dual)
    ingest.install_pipeline_hooks(dual)
    linking.install_voting(dual)
    services.install_understanding()
    services.install_search()
    services.install_results()
    services.install_container(dual)
    journey.install()
    return dual


@pytest.fixture
def ai(overlay) -> EngineAi:
    """Requested by ``container``: the hooks are therefore in place before the container is built."""
    return EngineAi(scene.make_engine(overlay))


@pytest.fixture
def client(settings, container):
    from trafficlens.api.main import create_app

    app = create_app(settings, container_factory=lambda _s: container, start_workers=False)
    app.include_router(routes.router, prefix=settings.api_prefix)  # as app.py does
    with TestClient(app) as test_client:
        yield test_client
