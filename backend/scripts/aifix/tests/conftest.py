"""The original fixtures of backend/tests/conftest.py (settings, bus, ai, container, client), loaded under another name."""

import importlib.util
import os
import sys
from pathlib import Path

# As docker-compose.aifix.yml: the overlay is written for CLIP vectors and ByteTrack, not for the Re-ID default.
os.environ.setdefault("TL_EMBEDDING_BACKEND", "clip")
os.environ.setdefault("TL_TRACKER_BACKEND", "bytetrack")

BACKEND = Path(__file__).resolve().parents[3]
for _path in (BACKEND / "scripts" / "aifix", BACKEND / "tests", BACKEND):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_spec = importlib.util.spec_from_file_location("trafficlens_tests_conftest", BACKEND / "tests" / "conftest.py")
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
settings, bus, ai, container, client = (getattr(_original, name) for name in ("settings", "bus", "ai", "container", "client"))
