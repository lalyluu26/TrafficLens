"""API with the pair search:  uvicorn dualbranch_overlay.app:app --host 0.0.0.0 --port 8000 --workers 1

The base application (TL_DUAL_API_BASE, default aifix_overlay.app) is imported first and installs its own patches; this
module wraps whatever is installed then. The container is only built when the server starts.
"""

from __future__ import annotations

import importlib
import logging

from trafficlens.core.config import get_settings

from . import journey, linking, routes, services
from .config import DualSettings

settings = DualSettings()
base = importlib.import_module(settings.api_base)
services.install_understanding()
services.install_search()
services.install_results()
services.install_container(settings)
journey.install()
if settings.vote:
    linking.install_voting(settings)  # trace (services/trace_service.py)
app = base.app
app.include_router(routes.router, prefix=get_settings().api_prefix)
logging.getLogger(__name__).warning("dualbranch_overlay (API) active: %s", settings.model_dump(mode="json"))
