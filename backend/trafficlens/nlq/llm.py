"""Optional LLM semantic parser (thesis section 2.5.4) using any OpenAI-compatible chat endpoint.

Enabled only when ``TL_LLM_BASE_URL`` and ``TL_LLM_MODEL`` are set. Hallucination controls:
temperature 0, JSON-schema output, validation against the real camera catalogue and vocabulary,
and the rule-based parser as fallback whenever the call fails or returns something invalid.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import httpx
from pydantic import ValidationError

from ..domain.vocabulary import COLORS, VEHICLE_LABELS_VI
from ..schemas.state import ParsedQuery
from .parser import normalise_plate

logger = logging.getLogger(__name__)

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["intent", "filters", "semantic_text"],
    "properties": {
        "intent": {"enum": ["search", "count", "trace"]},
        "filters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["vehicle_type", "color", "plate", "cameras", "time_range", "direction", "motion", "activity"],
            "properties": {
                "vehicle_type": {"type": "array", "items": {"enum": list(VEHICLE_LABELS_VI)}},
                "color": {"type": "array", "items": {"enum": list(COLORS)}},
                "plate": {"type": ["string", "null"]},
                "cameras": {"type": "array", "items": {"type": "string"}},
                "time_range": {
                    "anyOf": [
                        {"type": "null"},
                        {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
                    ]
                },
                "direction": {"enum": ["ltr", "rtl", "up", "down", None]},
                "motion": {"enum": ["moving", "stopped", None]},
                "activity": {"enum": ["waiting_bus", None]},
            },
        },
        "semantic_text": {"type": ["string", "null"]},
    },
}

EXAMPLES = """
Q: "Xe tải màu xanh đi qua ngã tư Hàng Xanh từ 7 giờ đến 8 giờ sáng nay rồi đi đâu?"
A: {"intent":"trace","filters":{"vehicle_type":["truck"],"color":["blue","green"],"plate":null,"cameras":["<id of Hàng Xanh>"],"time_range":["<today>T07:00:00+07:00","<today>T08:00:00+07:00"],"direction":null,"motion":null,"activity":null},"semantic_text":null}
Q: "how many motorbikes passed CAM-02 yesterday afternoon"
A: {"intent":"count","filters":{"vehicle_type":["motorcycle"],"color":[],"plate":null,"cameras":["CAM-02"],"time_range":["<yesterday>T12:00:00+07:00","<yesterday>T18:00:00+07:00"],"direction":null,"motion":null,"activity":null},"semantic_text":null}
Q: "o to do co thung phu bat"
A: {"intent":"search","filters":{"vehicle_type":["car"],"color":["red"],"plate":null,"cameras":[],"time_range":null,"direction":null,"motion":null,"activity":null},"semantic_text":"có thùng phủ bạt"}
Q: "xe buýt dừng trạm"
A: {"intent":"search","filters":{"vehicle_type":["bus"],"color":[],"plate":null,"cameras":[],"time_range":null,"direction":null,"motion":"stopped","activity":null},"semantic_text":null}
Q: "người đứng chờ xe buýt"
A: {"intent":"search","filters":{"vehicle_type":["person"],"color":[],"plate":null,"cameras":[],"time_range":null,"direction":null,"motion":"stopped","activity":"waiting_bus"},"semantic_text":null}
Q: "xe máy đang chuyển động"
A: {"intent":"search","filters":{"vehicle_type":["motorcycle"],"color":[],"plate":null,"cameras":[],"time_range":null,"direction":null,"motion":"moving","activity":null},"semantic_text":null}
Q: "xe máy lái bởi người mang áo đỏ"
A: {"intent":"search","filters":{"vehicle_type":["motorcycle"],"color":[],"plate":null,"cameras":[],"time_range":null,"direction":null,"motion":null,"activity":null},"semantic_text":"người mang áo đỏ"}
"""


DEFAULT_LOCAL_LLM = "Qwen/Qwen2.5-1.5B-Instruct"


def build_system_prompt(now: datetime, cameras: dict[str, str]) -> str:
    catalogue = "\n".join(f"- {cid}: {name}" for cid, name in cameras.items())
    return (
        "You convert traffic-camera questions (Vietnamese with or without diacritics, or English) into JSON. "
        "Only use camera ids from the catalogue. 'xanh' alone means both blue and green. Place names that "
        "contain colour words (e.g. 'Hàng Xanh') are locations, not colours. vehicle_type 'person' means "
        "pedestrians / people. motion: 'moving' (đang chạy, đang chuyển động, đi bộ) or 'stopped' (dừng, "
        "đứng, đỗ, chờ); activity 'waiting_bus' only for people waiting for a bus (a bus in that phrase is "
        "context, not a vehicle_type). Resolve relative time against "
        f"NOW={now.isoformat()} and output ISO-8601 with the same offset. Put descriptions that are not a "
        "type, colour, plate, place, time or direction into semantic_text. Rider/passenger clothing "
        "colours (e.g. 'người mang áo đỏ', 'mặc áo xanh') are NOT the vehicle colour: leave color empty "
        "and put the rider description in semantic_text; do not add 'person' as a second vehicle_type. "
        "Return ONLY one JSON object and "
        "no markdown fences. It must follow this JSON schema exactly:\n"
        f"{json.dumps(SCHEMA, ensure_ascii=False)}\n"
        f"Camera catalogue:\n{catalogue}\nExamples:{EXAMPLES}"
    )


def _extract_json(text: str) -> dict | None:
    """Small local models occasionally wrap JSON in prose/fences; grab the outer object."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class LlmQueryParser:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def parse(self, text: str, now: datetime, cameras: dict[str, str]) -> ParsedQuery | None:
        system = build_system_prompt(now, cameras)
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "traffic_query", "schema": SCHEMA, "strict": True}},
        }
        try:
            response = self.client.post("/chat/completions", json=body)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            data = json.loads(content)
        except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError) as exc:
            logger.warning("LLM parser unavailable, using rules: %s", exc)
            return None
        return self._validate(data, cameras, now)

    @staticmethod
    def _validate(data: dict, cameras: dict[str, str], now: datetime) -> ParsedQuery | None:
        try:
            filters = data["filters"]
            filters["cameras"] = [cid for cid in filters.get("cameras", []) if cid in cameras]
            if filters.get("plate"):
                filters["plate"] = normalise_plate(filters["plate"])
            if filters.get("time_range"):
                start, end = (datetime.fromisoformat(v) for v in filters["time_range"])
                if start.tzinfo is None or end.tzinfo is None or end < start:
                    filters["time_range"] = None
                else:
                    filters["time_range"] = [start.isoformat(), end.isoformat()]
            parsed = ParsedQuery.model_validate(
                {
                    "intent": data["intent"],
                    "filters": {
                        "vehicle_type": filters.get("vehicle_type", []),
                        "color": filters.get("color", []),
                        "plate": filters.get("plate"),
                        "cameras": filters["cameras"],
                        "time_range": filters.get("time_range"),
                        "direction": filters.get("direction"),
                        "motion": filters.get("motion"),
                        "activity": filters.get("activity"),
                    },
                    "semantic_text": data.get("semantic_text") or None,
                    "parser": "llm",
                }
            )
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            logger.warning("LLM output rejected by schema validation: %s", exc)
            return None
        return parsed


class LocalLlmQueryParser:
    """Optional offline Hugging Face chat model used instead of an HTTP OpenAI-compatible endpoint.

    Enabled with ``TL_LLM_LOCAL=true`` and ``TL_LLM_MODEL`` (default Qwen2.5-1.5B-Instruct, which
    handles Vietnamese and strict JSON well). Weights are loaded lazily on first question; if the
    package/model is unavailable the rule-based parser remains the fallback.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_LOCAL_LLM,
        device: str = "cpu",
        timeout: float = 60.0,
        max_new_tokens: int = 256,
    ) -> None:
        self.model_name = model_name or DEFAULT_LOCAL_LLM
        self.device = device
        self.timeout = timeout
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        target = self.device if str(self.device).startswith("cuda") and torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if target.startswith("cuda") else torch.float32
        logger.info("Loading local Vietnamese query LLM %s on %s", self.model_name, target)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype)
        model = model.to(target).eval()
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.eos_token_id
        self._model, self._tokenizer, self._target = model, tokenizer, target

    def warmup(self) -> None:
        """Load model weights early (optional; parse() loads lazily on the first question)."""
        self._load()

    def _generate(self, system: str, user: str) -> str:
        import torch

        self._load()
        assert self._model is not None and self._tokenizer is not None
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._target)
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def parse(self, text: str, now: datetime, cameras: dict[str, str]) -> ParsedQuery | None:
        system = build_system_prompt(now, cameras)
        try:
            content = self._generate(system, text)
        except Exception as exc:
            logger.warning("Local LLM parser unavailable, using rules: %s", exc)
            return None
        data = _extract_json(content)
        if data is None:
            logger.warning("Local LLM returned non-JSON content; using rules")
            return None
        return LlmQueryParser._validate(data, cameras, now)
