"""The original AI service, whose engine gets the TL_EVAL_* overrides of overrides.py after the ORIGINAL
build_engine() has built it (same pattern as scripts/milvus/milvus_overlay/ai.py and detrac_overlay):

  uvicorn reid_overlay.ai:app --host 0.0.0.0 --port 8100 --workers 1     (PYTHONPATH=/opt/overlay, cwd /app)

With no TL_EVAL_* variable set the engine is exactly the original one.
"""
from trafficlens.ai import main as original

from . import overrides

_original_build_engine = original.build_engine


def build_engine():
    settings = overrides.eval_settings()
    engine = overrides.apply(_original_build_engine(), settings)
    overrides.record(settings)
    return engine


original.build_engine = build_engine  # the lifespan looks the name up in the module at startup
app = original.app
