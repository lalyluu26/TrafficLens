"""API with the AI fixes:  uvicorn aifix_overlay.app:app --host 0.0.0.0 --port 8000 --workers 1

Base application: TL_AIFIX_API_BASE (trafficlens.api.main; detrac_overlay.app on the UA-DETRAC stack;
viclip_overlay.app with ViCLIP-OT). The patches are module-level rebinding done before the first request.
"""

from __future__ import annotations

import importlib
import logging

from . import others, patches, questions
from .config import AifixSettings

settings = AifixSettings()
if settings.strict_class_link:
    patches.install_strict_class_link()
patches.install_link_margin(settings.link_margin)  # trace (services/trace_service.py)
added = patches.install_stopwords(settings.stopwords)
if settings.semantic_full_question:
    patches.install_full_question()
if settings.other_vehicle:  # before the people words: they build their patterns from the phrase list
    others.install_other_vehicle_words()
if settings.people_words:
    questions.install_people_words()
if settings.similar_same_class or settings.similar_min_score > 0 or settings.similar_scene_seconds > 0:
    patches.install_similar_search_fix(settings.similar_same_class, settings.similar_min_score,
                                       settings.similar_scene_seconds, settings.similar_scene_penalty)
logging.getLogger(__name__).warning(
    "aifix_overlay (API) active: strict_class_link=%s link_margin=%s stopwords+=%s full_question=%s people_words=%s other_vehicle=%s similar(same_class=%s min=%s "
    "scene=%ss x%s) base=%s", settings.strict_class_link, settings.link_margin, added, settings.semantic_full_question, settings.people_words, settings.other_vehicle, settings.similar_same_class,
    settings.similar_min_score, settings.similar_scene_seconds, settings.similar_scene_penalty, settings.api_base)
app = importlib.import_module(settings.api_base).app
