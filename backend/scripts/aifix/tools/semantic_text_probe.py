"""Why the semantic queries (N11–N15) score lower on one experiment than on another: offline re-ranking of stored vectors.

The rule-based parser removes known words from the question before CLIP embeds it ("xe bốn chỗ nhỏ gọn" → "bốn nhỏ
gọn"). For every semantic query of scripts/eval/queries.yaml and every experiment id given, the tracks of the
experiment (db_tracks.csv, reid_tracks.jsonl) are ranked by cosine and scored like eval_search.py (top 60):
  stripped          text left by the parser = what the original API sends;
  full              the whole question = what the API sends with TL_AIFIX_SEMANTIC_FULL_QUESTION=true (default of the overlay);
                    one of the two must reproduce search_queries.csv for all queries (printed);
  */judged          the same ranking without the car/bus/truck tracks that map to no UA-DETRAC vehicle. Most of them are
                    real vehicles inside the "ignored" regions, which have no label, so they count as errors otherwise.

Needs the embedding service of a running stack with the CLIP text model (no TL_VICLIP_MODE); reads files only.

  backend/.venv/Scripts/python -X utf8 backend/scripts/aifix/tools/semantic_text_probe.py \
      --ai-url http://localhost:<port of trafficlens-ai-1> e7=<experiment id> f2=<experiment id>

Writes backend/data/eval/semantic_text_probe.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import yaml

BACKEND = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(BACKEND), str(BACKEND / "scripts/eval"), str(BACKEND / "scripts/viclip")]

from calibrate_semantic import candidates  # noqa: E402
from eval_search import QUERIES, gt_vehicles, relevant_set, retrieval_metrics  # noqa: E402
from trafficlens.domain.topology import Topology  # noqa: E402
from trafficlens.nlq.parser import RuleBasedParser  # noqa: E402

EVAL = BACKEND / "data" / "eval"
VEHICLES = ("car", "bus", "truck")
VARIANTS = ("stripped", "full", "stripped/judged", "full/judged")
RETURNED = 60  # TL_SEARCH_LIMIT of the runs


def load(exp: str) -> dict:
    d = EVAL / exp
    vectors = {}
    for line in (d / "reid_tracks.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        v = np.asarray(r["vector"])
        vectors[r["track_id"]] = v / np.linalg.norm(v)
    return {
        "tracks": list(csv.DictReader((d / "db_tracks.csv").open(encoding="utf-8"))), "vectors": vectors,
        "gt": {r["track"]: (r["seq"], int(r["gt_id"])) if r["gt_id"] else None
               for r in csv.DictReader((d / "track_gt_map.csv").open(encoding="utf-8"))},
        "vehicles": gt_vehicles(json.loads((d / "frames.json").read_text(encoding="utf-8"))),
        "recorded": {(r["need"], r["lang"]): float(r["ap"]) for r in csv.DictReader((d / "search_queries.csv").open(encoding="utf-8"))
                     if r["group"] == "False" and r["set"] == "semantic"},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai-url", required=True)
    ap.add_argument("experiments", nargs="+", metavar="label=id")
    a = ap.parse_args()

    topology = Topology.load(BACKEND / "config/dataset.detrac.yaml", 0, 600)
    parser = RuleBasedParser(topology.aliases(), [c.id for c in topology.cameras])
    needs = [n for n in yaml.safe_load(QUERIES.read_text(encoding="utf-8"))["needs"] if n.get("set") == "semantic"]
    queries = [(n, q["lang"], q["text"], parser.parse(q["text"], datetime.now().astimezone())) for n in needs for q in n["queries"]]

    def embed(texts: list[str]) -> np.ndarray:
        reply = httpx.post(f"{a.ai_url}/v1/embed/text", json={"texts": texts}, timeout=120).raise_for_status().json()["vectors"]
        return np.asarray(reply) / np.linalg.norm(reply, axis=1, keepdims=True)

    texts = {"stripped": embed([p.semantic_text for *_, p in queries]), "full": embed([t for _, _, t, _ in queries])}
    out = {"queries": [{"need": n["id"], "lang": l, "query": t, "semantic_text": p.semantic_text} for n, l, t, p in queries], "experiments": {}}
    for item in a.experiments:
        label, exp = item.split("=", 1)
        d = load(exp)
        vehicles = [t for t in d["tracks"] if t["vehicle_type"] in VEHICLES]
        unlabelled = {t["id"] for t in vehicles if not d["gt"].get(t["id"])}
        rows, mismatch = [], {"stripped": [], "full": []}
        for i, (need, lang, _, parsed) in enumerate(queries):
            relevant = relevant_set(need["relevant"], d["vehicles"])
            pool = [t["id"] for t in candidates(d["tracks"], {"cameras": parsed.filters.cameras, "motion": parsed.filters.motion})
                    if t["id"] in d["vectors"]]
            for variant in VARIANTS:
                q = texts[variant.split("/")[0]][i]
                ids = sorted((t for t in pool if "judged" not in variant or t not in unlabelled), key=lambda t: -float(d["vectors"][t] @ q))
                m = retrieval_metrics([d["gt"].get(t) if d["gt"].get(t) in relevant else None for t in ids][:RETURNED], len(relevant))
                rows.append({"need": need["id"], "lang": lang, "variant": variant, "ap": m["ap"], "p@10": m["p@10"], "rr": m["rr"]})
                if variant in mismatch and abs(m["ap"] - d["recorded"][need["id"], lang]) > 0.01:
                    mismatch[variant].append((need["id"], lang, round(m["ap"], 3), round(d["recorded"][need["id"], lang], 3)))
        summary = {}
        print(f"{label}: {len(d['tracks'])} track, xe không có nhãn {len(unlabelled)}/{len(vehicles)}; số câu lệch với search_queries.csv: "
              + ", ".join(f"{k} {len(v)}/{len(queries)}" for k, v in mismatch.items()))
        for variant in VARIANTS:
            part = [r for r in rows if r["variant"] == variant]
            summary[variant] = {"mAP": float(np.mean([r["ap"] for r in part])), "P@10": float(np.mean([r["p@10"] for r in part])),
                                "MRR": float(np.mean([r["rr"] for r in part])),
                                **{f"mAP {l}": float(np.mean([r["ap"] for r in part if r["lang"] == l])) for l in ("vi", "vi_nodiac", "en")}}
            print(f"  {variant:<16}", "  ".join(f"{k} {v:.3f}" for k, v in summary[variant].items()))
        out["experiments"][label] = {"id": exp, "tracks": len(d["tracks"]), "vehicle_tracks": len(vehicles), "unlabelled_vehicle_tracks": len(unlabelled),
                                     "mismatch_with_recorded": mismatch, "summary": summary, "rows": rows}
    path = EVAL / "semantic_text_probe.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
