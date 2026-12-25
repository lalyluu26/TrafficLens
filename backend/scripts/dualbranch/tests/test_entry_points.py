"""The entry points patch the original modules at import: checked in a subprocess, on top of the aifix overlay."""

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[3]

CHECK = """
import importlib, sys
sys.path[:0] = sys.argv[1:]
from trafficlens.api.container import Container
from trafficlens.ai import engine, main as ai_main
from trafficlens.pipeline import aggregation, linking, processor
ai = importlib.import_module("dualbranch_overlay.ai")
assert ai.app is ai_main.app and ai_main.build_engine is ai.build_engine
assert "/v1/dual/embed/text" in ai.app.openapi()["paths"]
assert aggregation.TrackAggregator.__name__ == "ClassConsistentAggregator"  # aifix stays installed underneath
for f in (engine.without_riders, engine.crop_box, processor.BatchProcessor._observe, processor.TrackSink._write_one, linking.CrossCameraLinker._best):
    assert f.__code__.co_filename.replace("\\\\", "/").split("/")[-2] == "dualbranch_overlay", f
app = importlib.import_module("dualbranch_overlay.app")
paths = set(app.app.openapi()["paths"])
assert {"/api/state", "/api/dual/search", "/api/dual/pairs", "/api/dual/evidence/{subject_id}/{anchor_id}"} <= paths, paths
assert Container.build.__func__.__code__.co_filename.endswith("services.py")
print("ok")
"""


def test_entry_points_on_top_of_aifix():
    paths = [str(p) for p in (BACKEND / "scripts" / "dualbranch", BACKEND / "scripts" / "aifix", BACKEND)]
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", CHECK, *paths], cwd=BACKEND, env=dict(os.environ),
                            capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-3000:]
