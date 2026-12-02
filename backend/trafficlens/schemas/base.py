"""Pydantic base model producing the camelCase JSON used by ``src/types/index.ts``."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


def _is_none(value: Any) -> bool:
    return value is None


def optional(default: Any = None, **kwargs: Any) -> Any:
    """A TypeScript ``field?: T``: omitted from JSON when ``None`` (``T | null`` fields stay explicit)."""
    return Field(default=default, exclude_if=_is_none, **kwargs)


class ApiModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        serialize_by_alias=True,
        extra="ignore",
    )

    def to_json_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)
