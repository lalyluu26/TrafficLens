"""The original backend tests that go through the vector index, re-run unchanged on Milvus.

The test functions are imported from backend/tests and collected here, so their fixtures come from this folder's
conftest.py: the original ``settings``, ``bus``, ``ai`` and ``client``, and the original ``container`` except that
``container.ctx.vectors`` is a MilvusVectorIndex in a fresh collection. Covered end to end on Milvus: upload →
virtual camera → Spark batch processor → AI → index, natural-language search, cross-camera linking and trace,
Reset / re-process purging the index, health check and the HTTP contract of the frontend.
Needs TL_MILVUS_TEST_URI (see conftest.py); skipped otherwise.
"""

from __future__ import annotations

import test_api
import test_pipeline_e2e
import test_resilience

_imported: list[str] = []
for _module in (test_api, test_pipeline_e2e, test_resilience):
    for _name, _test in vars(_module).items():
        if _name.startswith("test_") and callable(_test):
            assert _name not in globals(), f"duplicate test name {_name}"
            globals()[_name] = _test
            _imported.append(_name)


def test_the_original_suite_was_imported():
    assert len(_imported) >= 14, _imported
