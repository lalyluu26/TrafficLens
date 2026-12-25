"""Evaluation-only knobs of the Re-ID pipeline that core/config.py does not expose (Việc 2, E4 and E6).

Read from TL_EVAL_* environment variables; when a variable is unset or empty the original object is returned
untouched, so the overlay with no variable set behaves exactly like ``trafficlens.ai.main`` (default values in the
original code are never changed):

  TL_EVAL_DETECTOR_IMGSZ   detection stage: inference size passed to the ORIGINAL YoloDetector's
                           ``model.predict(..., imgsz=…)`` (ultralytics default 640) — E4: 960 / 1280
  TL_EVAL_TRACK_HIGH_CONF  tracking stage (local IDs): ``high_conf_det_threshold`` of the ByteTrackTracker built by the
                           ORIGINAL TrackerFactory.create() (original 0.5: a new local ID is only born from a
                           detection at least that confident) — E6: 0.35

Shared by reid_overlay.ai (the running AI worker) and diagnose_classes.py (same overrides, same objects).
"""

from __future__ import annotations

import functools
import json
import logging
import os
from typing import Any, Mapping

logger = logging.getLogger("reid_overlay")

ENV_IMGSZ = "TL_EVAL_DETECTOR_IMGSZ"
ENV_HIGH_CONF = "TL_EVAL_TRACK_HIGH_CONF"


def eval_settings(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    env = os.environ if env is None else env
    imgsz = (env.get(ENV_IMGSZ) or "").strip()
    high = (env.get(ENV_HIGH_CONF) or "").strip()
    settings = {"detector_imgsz": int(imgsz) if imgsz else None,
                "track_high_conf": float(high) if high else None}
    if settings["detector_imgsz"] is not None and (settings["detector_imgsz"] < 32 or settings["detector_imgsz"] % 32):
        raise ValueError(f"{ENV_IMGSZ} must be a positive multiple of 32 (YOLOv8 stride), got {imgsz}")
    if settings["track_high_conf"] is not None and not 0.0 < settings["track_high_conf"] <= 1.0:
        raise ValueError(f"{ENV_HIGH_CONF} must be in (0, 1], got {high}")
    return settings


def apply_detector_imgsz(detector, imgsz: int | None):
    """Bind imgsz on the detector's ultralytics model: YoloDetector.detect itself is not touched."""
    if imgsz is None:
        return detector
    model = detector.model
    model.predict = functools.partial(model.predict, imgsz=imgsz)  # instance attribute, shadows the method
    return detector


class HighConfTrackerFactory:
    """Wraps the original TrackerFactory: create() builds the original ByteTrackTracker, then sets the attribute
    that ByteTrackTracker.__init__ stores (trackers 2.7.x: self.high_conf_det_threshold)."""

    def __init__(self, original, high_conf: float) -> None:
        self.original = original
        self.high_conf = high_conf
        self.fps = getattr(original, "fps", None)
        self.lost_seconds = getattr(original, "lost_seconds", None)

    def create(self):
        tracker = self.original.create()
        if not hasattr(tracker, "high_conf_det_threshold"):
            raise RuntimeError(f"{type(tracker).__name__} has no high_conf_det_threshold: trackers version changed")
        tracker.high_conf_det_threshold = self.high_conf
        return tracker


def apply_tracker_high_conf(factory, high_conf: float | None):
    return factory if high_conf is None else HighConfTrackerFactory(factory, high_conf)


def apply(engine, settings: dict[str, Any] | None = None):
    """Apply the TL_EVAL_* overrides to an InferenceEngine built by the original build_engine()."""
    settings = eval_settings() if settings is None else settings
    apply_detector_imgsz(engine.detector, settings["detector_imgsz"])
    engine.tracker_factory = apply_tracker_high_conf(engine.tracker_factory, settings["track_high_conf"])
    return engine


def record(settings: dict[str, Any]) -> None:
    """Log the active overrides and write <instance>.eval-overlay.json next to the perf runtime snapshot
    (runtime.json keeps an allowlist of core settings only), so check_perf_logs.py can verify them."""
    logger.warning("reid_overlay active: %s", settings)
    try:
        from trafficlens.core.performance import recorder

        target = recorder()
        if target:
            path = target.directory / f"{target.instance}.eval-overlay.json"
            path.write_text(json.dumps({"instance": target.instance, "service": target.service,
                                        "overlay": "reid_overlay", "settings": settings}, indent=2), encoding="utf-8")
    except Exception:  # never break the worker for a provenance file
        logger.exception("reid_overlay: could not write the eval-overlay snapshot")
