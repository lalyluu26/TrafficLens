"""The entry points patch the original modules at import: checked in a subprocess, so this test session keeps the
original objects."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[3]

CHECK = """
import importlib, sys
from trafficlens.ai import main as ai_main
from trafficlens.pipeline import aggregation, linking, processor
from trafficlens.nlq import parser
ai = importlib.import_module("aifix_overlay.ai")
assert aggregation.TrackAggregator.__name__ == "ClassConsistentAggregator", aggregation.TrackAggregator
assert processor.TrackAggregator is aggregation.TrackAggregator
assert linking.link_score.__name__ == "strict_link_score"
assert ai_main.build_engine is ai.build_engine and ai.app is ai_main.app
paths = {r.path for r in ai.app.routes}
assert ("/v1/viclip/embed/text" in paths) == (sys.argv[1] == "viclip"), paths
app = importlib.import_module("aifix_overlay.app")
assert "con" in parser.STOPWORDS and app.app.title == "TrafficLens API"
print("ok")
"""


def run(base: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (BACKEND / "scripts" / "aifix", BACKEND / "scripts" / "viclip", BACKEND))
    if base == "viclip":
        env["TL_AIFIX_AI_BASE"], env["TL_AIFIX_API_BASE"] = "viclip_overlay.ai", "viclip_overlay.app"
    return subprocess.run([sys.executable, "-c", CHECK, base], cwd=BACKEND, env=env, capture_output=True, text=True, timeout=120)


def test_entry_points_on_the_original_apps():
    result = run("original")
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-2000:]


def test_entry_points_on_top_of_viclip_overlay():
    result = run("viclip")
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-2000:]
