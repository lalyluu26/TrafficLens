"""API:  uvicorn nlsearch_overlay.app:app --host 0.0.0.0 --port 8000 --workers 1"""

from __future__ import annotations

import logging

from aifix_overlay.patches import install_full_question  # mounted next to this package by docker-compose.nlsearch.yml

from trafficlens.api.container import Container
from trafficlens.api.main import create_app
from trafficlens.core.config import Settings, get_settings
from trafficlens.infra.vectors import VectorIndex

from .config import NlsearchSettings
from .ranking import install_text_ranking
from .textindex import TextSideIndex
from .words import install_truck_words

settings = NlsearchSettings()
if settings.truck_words:
    install_truck_words()
if settings.text_index:
    install_text_ranking(settings.trained_text)
    install_full_question()  # last, so that the ranking above also gets the vector of the whole question


def build_container(s: Settings) -> Container:
    if not settings.text_index or s.embedding_backend != "reid":
        return Container.build(s)
    return Container.build(s, vectors=TextSideIndex(
        VectorIndex.connect(s.qdrant_url, s.qdrant_collection, s.vector_dim),
        VectorIndex.connect(s.qdrant_url, settings.text_collection, settings.text_dim),
    ))


logging.getLogger(__name__).warning("nlsearch_overlay (API) active: %s", settings.model_dump())
app = create_app(get_settings(), container_factory=build_container)
