"""The original fixtures of backend/tests/conftest.py (settings, bus, ai, container, client), loaded under another name."""

import importlib.util
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[3]
for _path in (BACKEND / "scripts" / "aifix", BACKEND / "tests", BACKEND):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_spec = importlib.util.spec_from_file_location("trafficlens_tests_conftest", BACKEND / "tests" / "conftest.py")
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
settings, bus, ai, container, client = (getattr(_original, name) for name in ("settings", "bus", "ai", "container", "client"))
