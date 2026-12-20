"""The patches of the AI-fix overlay. Each one rebinds or wraps an original object at start-up; the original
modules are imported, never edited."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from trafficlens.core.performance import measure
from trafficlens.domain.vocabulary import COLORS, PERSON_COLOR_PROMPTS
from trafficlens.pipeline import aggregation, linking

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------- lỗi 1: colour
CLASS_NOUNS = {"car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle", "bicycle": "bicycle"}


def class_prompts() -> dict[str, list[str]]:
    """Per object class, one prompt per colour of COLORS (same order as the engine's colour names)."""
    out = {cls: [f"a photo of a {c} {noun}" for c in COLORS] for cls, noun in CLASS_NOUNS.items()}
    out["person"] = [PERSON_COLOR_PROMPTS[c] for c in COLORS]
    return out


def centre(crop: np.ndarray, margin: float) -> np.ndarray:
    """Trim ``margin`` of the width and height on each side (road, neighbours and shadows at the box border)."""
    h, w = crop.shape[:2]
    dy, dx = int(h * margin), int(w * margin)
    if margin <= 0 or h - 2 * dy < 8 or w - 2 * dx < 8:
        return crop
    return crop[dy : h - dy, dx : w - dx]


def classify(vectors: np.ndarray, matrix: np.ndarray, min_conf: float) -> list[tuple[str | None, float]]:
    sims = vectors @ matrix.T * 100.0  # CLIP logit scale, as InferenceEngine._describe
    probs = np.exp(sims - sims.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    out: list[tuple[str | None, float]] = []
    for p in probs:
        best = int(np.argmax(p))
        out.append((COLORS[best] if p[best] >= min_conf else None, round(float(p[best]), 4)))
    return out


def install_colour_fix(engine: Any, margin: float, min_conf: float) -> Any:
    """Wrap ``engine._describe`` (instance attribute): after the original description, the colour of every
    embedded crop is classified again on its centre, against the prompts of its class. Uses
    ``engine.image_embedder`` (CLIP in the original engine and with TL_VICLIP_COLOR=clip)."""
    embedder = engine.image_embedder
    prompts = class_prompts()
    matrices = {cls: np.asarray(embedder.embed_prompts(p), dtype=np.float32) for cls, p in prompts.items()}
    original = engine._describe

    def _describe(pending):
        original(pending)
        items = [(det, crop) for det, crop in pending if "crop" in det and det["cls"] in matrices]
        if not items:
            return
        dim = next(iter(matrices.values())).shape[1]
        reuse = margin <= 0 and all(len(det["crop"].get("embedding") or []) == dim for det, _ in items)
        if reuse:
            vectors = np.asarray([det["crop"]["embedding"] for det, _ in items], dtype=np.float32)
        else:
            with measure("image_embedding", "colour", implementation=type(embedder).__name__, input_count=len(items), unit="crops"):
                vectors = np.asarray(embedder.embed_images([centre(crop, margin) for _, crop in items]), dtype=np.float32)
        for (det, _), vector in zip(items, vectors, strict=True):
            color, conf = classify(vector[None, :], matrices[det["cls"]], min_conf)[0]
            det["crop"]["color"], det["crop"]["colorConf"] = color, conf

    engine._describe = _describe
    return engine


# --------------------------------------------------------------------- lỗi 2: label and thumbnail of one object
_OriginalAggregator = aggregation.TrackAggregator


class ClassConsistentAggregator(_OriginalAggregator):
    """Keeps the best-shot observation and the best embeddings per class; when the track ends, the thumbnail and
    the appearance vector come from the class that won the vote (fallback: the original choice)."""

    def observe(self, run_id, camera_id, source_id, track_no, obs) -> None:
        super().observe(run_id, camera_id, source_id, track_no, obs)
        state = self._tracks[run_id][track_no]
        best: dict = state.__dict__.setdefault("aifix_best", {})
        cls = obs.vehicle_type
        if obs.thumbnail_b64 and (cls not in best or obs.quality >= best[cls].quality):
            best[cls] = obs
        if obs.embedding:
            per: dict = state.__dict__.setdefault("aifix_embeddings", {})
            items = per.setdefault(cls, [])
            items.append((obs.quality, obs.embedding))
            items.sort(key=lambda item: -item[0])
            del items[self.max_embeddings :]

    def _build(self, st):
        if st.type_votes:
            winner = st.type_votes.most_common(1)[0][0]
            best = st.__dict__.get("aifix_best", {}).get(winner)
            if best is not None:
                st.best = best
            embeddings = st.__dict__.get("aifix_embeddings", {}).get(winner)
            if embeddings:
                st.embeddings = list(embeddings)
        return super()._build(st)


def install_class_consistent_aggregator() -> None:
    from trafficlens.pipeline import processor

    aggregation.TrackAggregator = ClassConsistentAggregator  # worker.py imports it from the module at run start
    processor.TrackAggregator = ClassConsistentAggregator  # processor.py bound the name at import


# ------------------------------------------------------------------- lỗi 6: no link between different classes
_original_link_score = linking.link_score


def strict_link_score(appearance, dt, edge, a, b, w) -> float:
    if a.vehicle_type and b.vehicle_type and a.vehicle_type != b.vehicle_type:
        same_plate = (
            a.plate and b.plate and min(a.plate_conf, b.plate_conf) >= w.plate_confidence
            and linking.plate_distance(a.plate, b.plate) == 0
        )
        if not same_plate:
            return 0.0
    return _original_link_score(appearance, dt, edge, a, b, w)


def install_strict_class_link() -> None:
    linking.link_score = strict_link_score  # CrossCameraLinker._best looks the name up in the module


# ------------------------------------------------------------------------------- lỗi 5: semantic stopwords
def install_stopwords(words: str) -> list[str]:
    from trafficlens.nlq import parser

    added = [w.strip().lower() for w in words.split(",") if w.strip()]
    parser.STOPWORDS.update(added)  # normalised (no diacritics) tokens, like the original set
    return added
