"""Replay current single-object search on frozen predictions, without live services."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from trafficlens.core.config import Settings
from trafficlens.db.models import TrackRow
from trafficlens.db.session import Database
from trafficlens.domain.topology import Topology
from trafficlens.infra.vectors import VectorHit
from trafficlens.nlq.understanding import QueryUnderstanding
from trafficlens.repositories.riders import columns, replace_people
from trafficlens.schemas.state import SearchState
from trafficlens.services.search_service import PreparedQuery, SearchService


class FrozenVectors:
    """Exact cosine over the frozen CLIP vectors; no Qdrant/ANN performance claim."""
    def __init__(self, tracks):
        self.vectors = {t["id"]: np.asarray(t["embedding"], dtype=float) for t in tracks}

    def search(self, vector, filters, limit):
        query = np.asarray(vector, dtype=float)
        hits = []
        for tid in filters.track_ids:
            item = self.vectors[tid]
            denominator = np.linalg.norm(item) * np.linalg.norm(query)
            if denominator == 0:
                raise ValueError("Zero embedding")
            hits.append(VectorHit(tid, float(np.dot(item, query) / denominator), {}))
        return sorted(hits, key=lambda hit: (-hit.score, hit.track_id))[:limit]


def rank_current(tracks, queries, texts, config):
    """Reuse deployed filtering, semantic threshold/fallback and ranking code.

    The test fixes one result per track (UI grouping off), no camera/hour filters,
    rules parser and full-question CLIP when an open description remains.
    """
    from aifix_overlay import others, patches, questions
    if config.get("other_vehicle", True):
        others.install_other_vehicle_words()
    if config.get("people_words", True):
        questions.install_people_words()
    patches.install_stopwords(config.get("stopwords", "con"))
    settings = Settings(timezone=config.get("timezone", "Asia/Ho_Chi_Minh"),
                        semantic_min_score=config.get("semantic_min_score", .18),
                        search_limit=config.get("search_limit", 120))
    ctx = SimpleNamespace(settings=settings, vectors=FrozenVectors(tracks))
    understanding = QueryUnderstanding(Topology())
    service = SearchService(ctx, understanding)
    db = Database("sqlite://")
    db.create_schema()
    now = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rankings, parsed_queries = {}, {}
    try:
        with db.session() as session:
            for i, track in enumerate(tracks):
                attrs = track.get("attributes")
                best = track.get("bestOffsetMs", 0)
                session.add(TrackRow(id=track["id"], track_no=i, run_id=track["video"],
                                    source_id=track["video"], camera_id=track["video"],
                                    vehicle_type=track["vehicleType"], color=track.get("color"),
                                    vehicle_conf=track["confidence"], quality=track["quality"],
                                    color_conf=track.get("colorConf", 0), motion=track.get("motion"),
                                    direction=track.get("direction"), first_offset_ms=track.get("firstOffsetMs", 0),
                                    last_offset_ms=track.get("lastOffsetMs", best), best_offset_ms=best,
                                    first_time=now, last_time=now+timedelta(milliseconds=track.get("lastOffsetMs", best)),
                                    best_time=now+timedelta(milliseconds=best), created_at=now, **columns(attrs)))
                replace_people(session, track["id"], attrs)
            runs = sorted({t["video"] for t in tracks})
            for query in queries:
                parsed = understanding.parse(query["text"], now, {})
                f = parsed.filters
                if f.cameras or f.time_range or f.plate or f.activity or parsed.intent != "search":
                    raise ValueError("This labelled corpus covers single-object attribute searches only")
                vector = None
                if parsed.semantic_text:
                    if not config.get("semantic_full_question", True):
                        raise ValueError("Frozen text cache requires full-question semantic encoding")
                    vector = texts[query["text"]]
                prepared = PreparedQuery("text", query["text"], 0., parsed=parsed, vector=vector)
                state = SearchState(query=query["text"], group=False)
                candidates, scores = service._text_candidates(session, state, parsed, runs, prepared)
                ranked = sorted(candidates, key=lambda t: (-scores.get(t.id, 0.), -t.best_time.timestamp()))
                rankings[query["id"]] = [t.id for t in ranked[:parsed.limit]]
                parsed_queries[query["id"]] = parsed.model_dump(mode="json")
    finally:
        db.engine.dispose()
    return rankings, parsed_queries
