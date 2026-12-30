"""Tests of the nlsearch overlay, on the default configuration (Re-ID vectors). From backend/:

    .venv/Scripts/pytest.exe scripts/nlsearch/tests -q

No model is loaded; Qdrant runs in memory and SQLite replaces PostgreSQL (fixtures of backend/tests/conftest.py)."""

import importlib.util
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[3]
for _path in (BACKEND / "scripts" / "aifix", BACKEND / "scripts" / "nlsearch", BACKEND / "tests", BACKEND):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_spec = importlib.util.spec_from_file_location("trafficlens_tests_conftest", BACKEND / "tests" / "conftest.py")
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
settings, bus, ai = (getattr(_original, name) for name in ("settings", "bus", "ai"))
