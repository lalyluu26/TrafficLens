"""Measure a symmetric white/silver equivalence on frozen predictions."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    args = parser.parse_args()
    session = args.session.resolve()
    report_dir = session / "official-report"
    report = json.loads((report_dir / "report.json").read_bytes())
    verification = json.loads((report_dir / "verification.json").read_bytes())
    assert verification["passed"]
    for name in ("final-export/final_annotations.csv", "predictions/tracks.json"):
        assert hashlib.sha256((session / name).read_bytes()).hexdigest() == verification["inputHashes"][name], name
    tracks = {t["id"]: t for t in json.loads((session / "predictions/tracks.json").read_bytes())}
    with (session / "final-export/final_annotations.csv").open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    rows = []
    for row in labels:
        actual = row["color"]
        if actual in ("", "unknown"):
            continue
        track = tracks.get(report["mapping"].get(row["sample_id"]))
        predicted = track.get("color") or "unknown" if track else "missed"
        strict = actual == predicted
        relaxed = strict or actual in ("white", "silver") and predicted in ("white", "silver")
        rows.append(dict(sample_id=row["sample_id"], video_id=row["video_id"], actual=actual,
                         predicted=predicted, covered=predicted not in ("unknown", "missed"),
                         strict_correct=strict, relaxed_correct=relaxed, newly_correct=relaxed and not strict))
    valid = len(rows)
    covered = sum(r["covered"] for r in rows)
    strict = sum(r["strict_correct"] for r in rows)
    relaxed = sum(r["relaxed_correct"] for r in rows)
    original = report["attributes"]["color"]
    assert valid == original["valid"]
    assert abs(strict / valid - original["accuracy"]) < 1e-12
    assert abs(covered / valid - original["coverage"]) < 1e-12
    confusion = original["confusion"]
    independent = confusion.get("silver", {}).get("white", 0) + confusion.get("white", {}).get("silver", 0)
    assert relaxed - strict == independent
    changes = Counter(f"{r['actual']} -> {r['predicted']}" for r in rows if r["newly_correct"])
    summary = dict(rule="White and silver are equivalent in both directions. All other labels require exact equality.",
                   inferenceRerun=False, labelsChanged=False, valid=valid, covered=covered, coverage=covered/valid,
                   strict=dict(correct=strict, accuracy=strict/valid, accuracyCovered=strict/covered),
                   relaxed=dict(correct=relaxed, accuracy=relaxed/valid, accuracyCovered=relaxed/covered),
                   additionalCorrect=relaxed-strict, accuracyGainPercentagePoints=100*(relaxed-strict)/valid,
                   addedCorrectByPair=dict(changes),
                   whiteSilverSubset=[dict(label=c, valid=sum(r["actual"] == c for r in rows),
                                           strictCorrect=sum(r["strict_correct"] for r in rows if r["actual"] == c),
                                           relaxedCorrect=sum(r["relaxed_correct"] for r in rows if r["actual"] == c))
                                      for c in ("white", "silver")],
                   scope="Body color scoring only. Search rankings and retrieval metrics were not recomputed.")
    output = session / "white-silver-analysis"
    output.mkdir(exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output / "samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
