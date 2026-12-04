"""Small helpers shared by services. Mirrors ``src/utils/format.ts`` where the frontend relies on it."""

from __future__ import annotations

import random
import string
import time
import unicodedata
from datetime import datetime, timezone


def uid(prefix: str) -> str:
    """Same shape as the frontend ``uid``: ``prefix_<base36 ms>_<5 chars>``."""
    millis = int(time.time() * 1000)
    digits = string.digits + string.ascii_lowercase
    encoded = ""
    while millis:
        millis, rem = divmod(millis, 36)
        encoded = digits[rem] + encoded
    suffix = "".join(random.choices(digits, k=5))
    return f"{prefix}_{encoded}_{suffix}"


def norm(value: str) -> str:
    """Lower-case and strip Vietnamese diacritics (``đ`` → ``d``), like the frontend ``norm``."""
    decomposed = unicodedata.normalize("NFD", value)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D").lower().strip()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
