"""Fixtures of the Milvus overlay tests. Run from backend/:

    pytest scripts/milvus/tests
        → filter translation and wiring only; every test that needs a Milvus server is skipped
    TL_MILVUS_TEST_URI=http://localhost:19530 pytest scripts/milvus/tests
        → also Milvus ≡ Qdrant parity, and the original API / pipeline tests re-run on Milvus

A Milvus server for the tests: docker compose -f docker-compose.yml -f docker-compose.milvus.yml up -d milvus
(TL_MILVUS_TEST_TOKEN if authorization is on). Each test works in its own collection "tl_test_<random>", dropped
afterwards; nothing else on the server is touched.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[3]
for _path in (BACKEND / "scripts" / "milvus", BACKEND / "tests", BACKEND):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from milvus_overlay.config import MilvusSettings  # noqa: E402
from milvus_overlay.vectors import MilvusVectorIndex  # noqa: E402

from trafficlens.api.container import Container  # noqa: E402
from trafficlens.core.config import Settings  # noqa: E402
from trafficlens.db.session import Database  # noqa: E402
from trafficlens.infra.bus import InMemoryBus  # noqa: E402
from trafficlens.infra.storage import LocalObjectStore  # noqa: E402

# The original fixtures of backend/tests/conftest.py (settings, bus, ai, client), loaded under another module name
# and re-exported as they are. Only ``container`` is redefined below: the original one, with a Milvus index.
_spec = importlib.util.spec_from_file_location("trafficlens_tests_conftest", BACKEND / "tests" / "conftest.py")
assert _spec is not None and _spec.loader is not None
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
settings, bus, ai, client = _original.settings, _original.bus, _original.ai, _original.client

MILVUS_URI = os.environ.get("TL_MILVUS_TEST_URI", "")
MILVUS_TOKEN = os.environ.get("TL_MILVUS_TEST_TOKEN", "")


def milvus_test_settings(collection: str) -> MilvusSettings:
    return MilvusSettings(uri=MILVUS_URI, token=MILVUS_TOKEN, db_name="", collection=collection, connect_retries=1)


@pytest.fixture
def milvus_factory() -> Iterator[Callable[..., MilvusVectorIndex]]:
    """``make(dim, collection=None)`` → a MilvusVectorIndex in a fresh (or the named) test collection."""
    if not MILVUS_URI:
        pytest.skip("TL_MILVUS_TEST_URI is not set: no Milvus server for this test")
    created: list[MilvusVectorIndex] = []

    def make(dim: int, collection: str | None = None) -> MilvusVectorIndex:
        index = MilvusVectorIndex.connect(milvus_test_settings(collection or f"tl_test_{uuid.uuid4().hex[:12]}"), dim)
        created.append(index)
        return index

    yield make
    for name in {index.collection for index in created}:
        try:
            created[0].client.drop_collection(name)
        except Exception:  # noqa: BLE001 - cleanup only
            pass


@pytest.fixture
def container(
    settings: Settings, bus: InMemoryBus, ai, milvus_factory: Callable[..., MilvusVectorIndex]
) -> Container:
    """backend/tests/conftest.py::container, with the traffic events indexed in Milvus instead of Qdrant."""
    return Container.build(
        settings,
        db=Database(settings.database_url),
        store=LocalObjectStore(settings.local_storage_dir),
        vectors=milvus_factory(settings.vector_dim),
        bus=bus,
        ai=ai,
    )
