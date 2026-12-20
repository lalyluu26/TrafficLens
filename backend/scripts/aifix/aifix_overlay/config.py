"""Settings of the AI-fix overlay: environment variables ``TL_AIFIX_*``."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class AifixSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TL_AIFIX_", env_file=".env", extra="ignore")

    ai_base: str = "trafficlens.ai.main"
    api_base: str = "trafficlens.api.main"
    # lỗi 1
    color_fix: bool = True
    color_margin: float = 0.15  # share of the crop trimmed on each side before the colour is classified
    color_min_conf: float = 0.5  # below: no colour ("không rõ màu")
    # lỗi 2
    class_consistent: bool = True
    # lỗi 6
    strict_class_link: bool = True
    # lỗi 5
    stopwords: str = "con"
