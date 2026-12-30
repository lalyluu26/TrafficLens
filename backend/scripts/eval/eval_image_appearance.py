"""Evaluate labelled image queries without changing UI search state or history.

Run from backend with storage/database/AI environment pointing at the evaluated stack:
  python scripts/eval/eval_image_appearance.py --cases cases.json --dual --output report.json

Case: {"id": "scooter", "image": "scooter.png", "relevant_ids": ["r_..."],
       "expected_color": "white", "camera": "CAM-01"}
An existing "reference_id" can replace "image". Image paths are relative to cases.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def metrics(rows: list[dict]) -> dict:
    positives = [r for r in rows if r["relevant_count"]]
    negatives = [r for r in rows if not r["relevant_count"]]
    labelled = [r for r in rows if r.get("expected_color")]
    identified = [r for r in labelled if r.get("color")]
    return {
        "queries": len(rows),
        "positive_queries": len(positives),
        "negative_queries": len(negatives),
        "hit_at_1": sum(r["first_relevant"] == 1 for r in positives) / len(positives) if positives else None,
        "hit_at_5": sum(r["first_relevant"] is not None and r["first_relevant"] <= 5 for r in positives) / len(positives) if positives else None,
        "mAP": sum(r["ap"] for r in positives) / len(positives) if positives else None,
        "false_accept_rate": sum(bool(r["ranked_ids"]) for r in negatives) / len(negatives) if negatives else None,
        "color_labelled": len(labelled),
        "color_coverage": len(identified) / len(labelled) if labelled else None,
        "color_accuracy_when_labelled": sum(r["color"] == r["expected_color"] for r in identified) / len(identified) if identified else None,
        "mean_query_ms": sum(r["latency_ms"] for r in rows) / len(rows) if rows else None,
    }


def evaluate(service, cases: list[dict], directory: Path) -> dict:
    from trafficlens.schemas.state import SearchState
    from trafficlens.repositories.tracks import TrackRepository
    from trafficlens.core.errors import DomainError, ServiceUnavailableError

    rows = []
    for case in cases:
        relevant = set(case["relevant_ids"])
        encoded = base64.b64encode((directory / case["image"]).read_bytes()).decode() if case.get("image") else None
        q = SearchState(mode="image", image_name=case.get("image", "reference"), reference_id=case.get("reference_id"),
                        camera=case.get("camera", "all"), date=case.get("date", ""),
                        start=case.get("start", ""), end=case.get("end", ""), group=case.get("group", True))
        started = time.perf_counter()
        try:
            prepared = service.prepare_image(q, encoded)
            scores = prepared.image_scores
            minimum = service.ctx.settings.image_min_score
            with service.ctx.db.session() as session:
                tracks = TrackRepository(session).get_many(scores)
                ranked = sorted((t for t in tracks.values() if minimum is None or scores[t.id] >= minimum),
                                key=lambda t: (-scores[t.id], -t.best_time.timestamp()))
                if q.group:
                    ranked = service._group(ranked, by_identity=True)
                ids = [t.id for t in ranked[:service.ctx.settings.search_limit]]
                reference = TrackRepository(session).get(q.reference_id or "")
                color = reference.color if reference else prepared.image_color
            error = None
        except (ValueError, DomainError, ServiceUnavailableError) as exc:
            ids, color, error = [], None, str(exc)
        hit_ranks = [rank for rank, track_id in enumerate(ids, 1) if track_id in relevant]
        rows.append({"id": case["id"], "ranked_ids": ids, "relevant_count": len(relevant), "first_relevant": min(hit_ranks, default=None),
                     "ap": sum(hit / rank for hit, rank in enumerate(hit_ranks, 1)) / len(relevant) if relevant else None,
                     "expected_color": case.get("expected_color"), "color": color, "error": error,
                     "latency_ms": round((time.perf_counter() - started) * 1000, 1)})
    return {"metrics": metrics(rows), "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dual", action="store_true", help="Use existing dualbranch collections")
    args = parser.parse_args()
    from trafficlens.core.config import get_settings
    from trafficlens.db.session import Database
    from trafficlens.domain.topology import Topology
    from trafficlens.infra.ai_client import HttpAiClient
    from trafficlens.infra.bus import InMemoryBus
    from trafficlens.infra.storage import build_store
    from trafficlens.infra.vectors import VectorIndex
    from trafficlens.services.context import AppContext
    from trafficlens.services.search_service import SearchService

    settings = get_settings()
    topology = Topology.load(settings.dataset_config, settings.default_min_travel_seconds, settings.default_max_travel_seconds)
    ctx = AppContext(settings, Database(settings.database_url), build_store(settings),
                     VectorIndex.connect(settings.qdrant_url, settings.qdrant_collection, settings.vector_dim),
                     InMemoryBus(), HttpAiClient(settings.ai_service_url, settings.ai_timeout_seconds), topology)
    if args.dual:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dualbranch"))
        from dualbranch_overlay.config import DualSettings
        from dualbranch_overlay.services import install_search
        from dualbranch_overlay.store import BranchIndex, connect
        dual = DualSettings()
        ctx.vectors.dual = BranchIndex(connect(ctx.vectors, settings.qdrant_url), dual.collections, settings.vector_dim, dual.encoder_dim)
        install_search()
    service = SearchService(ctx, None)  # image-only evaluation never parses natural language
    report = evaluate(service, json.loads(args.cases.read_text(encoding="utf-8")), args.cases.resolve().parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report["settings"] = {name: getattr(settings, name) for name in (
        "image_candidate_limit", "image_color_weight", "image_detail_weight", "image_reid_weight", "image_min_score")}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
