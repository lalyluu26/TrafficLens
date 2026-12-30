"""AI worker with the AI fixes:  uvicorn aifix_overlay.ai:app --host 0.0.0.0 --port 8100 --workers 1

The base application (TL_AIFIX_AI_BASE: trafficlens.ai.main, or viclip_overlay.ai) is imported first, so its own
rebinding of build_engine is in place; this module then wraps whatever build_engine the lifespan will call.
"""

from __future__ import annotations

import importlib
import json
import logging

from trafficlens.ai import main as original

from . import patches
from .config import AifixSettings

logger = logging.getLogger(__name__)

settings = AifixSettings()
base = importlib.import_module(settings.ai_base)
_base_build_engine = original.build_engine


def build_engine():
    engine = _base_build_engine()
    # The core applies this before voting as well as when describing a query.
    engine.color_min_conf = settings.color_min_conf if settings.color_fix else 0.0
    if settings.color_fix:
        patches.install_colour_fix(engine, settings.color_margin, settings.color_min_conf, settings.color_class_prompts)
    if settings.tracker_fix:
        patches.install_tracker_fix(engine, settings.tracker_iou_buffer, settings.tracker_high_conf, settings.tracker_activation,
                                    settings.tracker_split)
    if settings.rider_fix:
        patches.install_rider_fix(engine)
    patches.install_detector_imgsz(engine, settings.detector_imgsz)
    if settings.other_vehicle:
        patches.install_other_vehicle(engine, settings.other_min_conf)
    record()
    return engine


def record() -> None:
    active = settings.model_dump()
    logger.warning("aifix_overlay (AI) active: %s", active)
    try:
        from trafficlens.core.performance import recorder

        target = recorder()
        if target:
            path = target.directory / f"{target.instance}.aifix-overlay.json"
            path.write_text(json.dumps({"instance": target.instance, "overlay": "aifix_overlay", "settings": active}, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001 - provenance only
        logger.exception("aifix_overlay: could not write the provenance file")


if settings.class_consistent:
    patches.install_class_consistent_aggregator()
elif settings.other_vehicle:
    patches.install_other_vehicle_aggregator()
if settings.strict_class_link:
    patches.install_strict_class_link()
patches.install_link_margin(settings.link_margin)  # online links of the pipeline (processor.py)
original.build_engine = build_engine
app = base.app
