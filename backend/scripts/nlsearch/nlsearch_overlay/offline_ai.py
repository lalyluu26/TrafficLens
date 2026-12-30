"""AI worker of npm run dev:offline with vehicle types checked by CLIP:

    uvicorn nlsearch_overlay.offline_ai:app --host 0.0.0.0 --port 8100 --workers 1

The base application (TL_NLSEARCH_AI_BASE, default dualbranch_overlay.ai, which itself starts from aifix_overlay.ai)
installs its patches first; this module only wraps the finished engine. Nothing else of nlsearch is active here."""

from __future__ import annotations

import importlib
import logging

from trafficlens.ai import main as original

from . import sure_types
from .config import NlsearchSettings

logger = logging.getLogger(__name__)
settings = NlsearchSettings()
base = importlib.import_module(settings.ai_base)
_build_engine = original.build_engine


def build_engine():
    engine = _build_engine()
    if settings.clip_types:
        sure_types.install(engine, settings.type_min_score)
        if settings.same_box_iou < 1:
            sure_types.install_one_box(engine, settings.same_box_iou)
    logger.warning("nlsearch_overlay (dev:offline AI) active: base=%s clip_types=%s type_min_score=%s same_box_iou=%s",
                   settings.ai_base, settings.clip_types, settings.type_min_score, settings.same_box_iou)
    return engine


original.build_engine = build_engine  # looked up by the lifespan
app = base.app
