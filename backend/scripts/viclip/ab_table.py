"""Việc 3 / 5.3: A/B table of text search, from the result files eval_search.py already wrote (no API call).

For each experiment id (label=id pairs, in the order given): P@5, P@10, R@10, mAP, MRR per query set (core,
semantic) and language (vi, vi_nodiac, en), group=false (one result per track), plus the server latency:
p50/p95 over all repetitions (search.json) and p50/p95 of the per-query median latency of the semantic set
(search_queries.csv), where the re-ranking cost shows.

  python backend/scripts/viclip/ab_table.py clip-e7=<id> replace=<id> rerank=<id> ... \
      --out backend/data/eval/viec3/ab_table
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parents[2] / "data" / "eval"
SETS = ("core", "semantic")
LANGS = ("vi", "vi_nodiac", "en")
METRICS = (("p@5", "P@5"), ("p@10", "P@10"), ("r@10", "R@10"), ("ap", "mAP"), ("rr", "MRR"))


def load(exp: str) -> dict:
    d = EVAL / exp
    search = json.loads((d / "search.json").read_text(encoding="utf-8"))["by_group"]["group=false"]
    rows = [r for r in csv.DictReader((d / "search_queries.csv").open(encoding="utf-8")) if r["group"] == "False"]
    out: dict = {"latency": search.get("server_latency_ms", {})}
    for s in SETS:
        for lang in LANGS:
            part = search["by_set"].get(s, {}).get(lang, {})
            for key, name in METRICS:
                out[f"{s}/{lang}/{name}"] = part.get(key)
        ms = [float(r["server_ms_p50"]) for r in rows if r["set"] == s and r["server_ms_p50"]]
        out[f"{s}/p50_ms"] = float(np.percentile(ms, 50)) if ms else None
        out[f"{s}/p95_ms"] = float(np.percentile(ms, 95)) if ms else None
    return out


def fmt(v, digits=3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="label=experiment_id")
    ap.add_argument("--out", type=Path, default=EVAL / "viec3" / "ab_table")
    args = ap.parse_args(argv)
    runs = [tuple(r.split("=", 1)) for r in args.runs]
    data = {label: load(exp) for label, exp in runs}

    lines = ["# Việc 3 — A/B tra cứu văn bản (group=false)", "",
             "Nguồn: `search.json`, `search_queries.csv` của từng thí nghiệm. Lệnh: `python backend/scripts/viclip/ab_table.py "
             + " ".join(args.runs) + "`", "", "| Cấu hình | Thí nghiệm |", "|---|---|"]
    lines += [f"| {label} | `{exp}` |" for label, exp in runs]
    csv_rows = []
    for s in SETS:
        lines += ["", f"## Tập `{s}`", "", "| Cấu hình | Ngôn ngữ | " + " | ".join(n for _, n in METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
        for label, _ in runs:
            for lang in LANGS:
                vals = [data[label][f"{s}/{lang}/{n}"] for _, n in METRICS]
                lines.append(f"| {label} | {lang} | " + " | ".join(fmt(v) for v in vals) + " |")
                csv_rows.append({"config": label, "set": s, "lang": lang, **{n: v for (_, n), v in zip(METRICS, vals)}})
    lines += ["", "## Độ trễ máy chủ (ms)", "", "| Cấu hình | p50 (tất cả) | p95 (tất cả) | p50 semantic | p95 semantic |", "|---|---|---|---|---|"]
    for label, _ in runs:
        lat = data[label]["latency"]
        lines.append(f"| {label} | {fmt(lat.get('p50'), 0)} | {fmt(lat.get('p95'), 0)} | "
                     f"{fmt(data[label]['semantic/p50_ms'], 0)} | {fmt(data[label]['semantic/p95_ms'], 0)} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with args.out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(args.out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
