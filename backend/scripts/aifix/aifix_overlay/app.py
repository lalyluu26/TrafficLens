"""API with the AI fixes:  uvicorn aifix_overlay.app:app --host 0.0.0.0 --port 8000 --workers 1

Base application: TL_AIFIX_API_BASE (trafficlens.api.main; detrac_overlay.app on the UA-DETRAC stack;
viclip_overlay.app with ViCLIP-OT). The patches are module-level rebinding done before the first request.
"""

from __future__ import annotations

import importlib
import logging

from . import patches
from .config import AifixSettings

settings = AifixSettings()
if settings.strict_class_link:
    patches.install_strict_class_link()
added = patches.install_stopwords(settings.stopwords)
logging.getLogger(__name__).warning("aifix_overlay (API) active: strict_class_link=%s stopwords+=%s base=%s",
                                    settings.strict_class_link, added, settings.api_base)
app = importlib.import_module(settings.api_base).app
