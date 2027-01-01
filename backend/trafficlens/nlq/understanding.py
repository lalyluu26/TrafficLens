"""Query understanding facade: LLM first when configured, rule-based parser as guaranteed fallback."""

from __future__ import annotations

from datetime import datetime

from ..domain.topology import Topology
from ..schemas.state import ParsedQuery
from ..core.util import norm
from .llm import LlmQueryParser
from .parser import RuleBasedParser


class QueryUnderstanding:
    def __init__(self, topology: Topology, llm: LlmQueryParser | None = None) -> None:
        self.topology = topology
        self.llm = llm

    def parse(self, text: str, now: datetime, cameras: dict[str, str]) -> ParsedQuery:
        aliases = self.topology.aliases()
        for cid, name in cameras.items():  # cameras created in the UI are part of the gazetteer too
            aliases.setdefault(norm(name), cid)
        rules = RuleBasedParser(aliases, list(cameras)).parse(text, now)
        if rules.filters.riders or rules.filters.rider_count is not None:
            return rules  # the legacy LLM schema has no per-person bindings
        if self.llm is not None:
            parsed = self.llm.parse(text, now, cameras)
            if parsed is not None:
                return parsed
            rules.notes.append("Mô hình ngôn ngữ không phản hồi hợp lệ; đã dùng bộ phân tích theo luật.")
        return rules
