"""Score one frozen development run and check regressions against stored predictions."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output-name", default="development-report")
    args = p.parse_args()
    folder, old = args.session.resolve(), args.baseline.resolve()
    while True:
        run = folder / "predictions/run.json"
        old_run = old / "predictions/run.json"
        if (run.exists() and old_run.exists() and json.loads(run.read_bytes())["status"] == "complete"
                and json.loads(old_run.read_bytes())["status"] == "complete"):
            break
        time.sleep(10)
    run = json.loads(run.read_bytes())
    snapshot = folder / "snapshot"
    sys.path[:0] = [str(snapshot), str(snapshot/"scripts/attribute_eval"), str(snapshot/"scripts/aifix"),
                    str(snapshot/"scripts/dualbranch"), str(snapshot/"scripts/eval")]
    import evaluate as ev
    batch = json.loads((folder/"matching-diagnosis/reference-batch.json").read_bytes())
    rows = [r for r in ev.labels(folder/"final-export", batch) if r["video_id"] in run["videos"]]
    results = {}
    details = []
    for name, location in (("reference", old), ("development", folder)):
        tracks = json.loads((location/"predictions/tracks.json").read_bytes())
        tracks = [t for t in tracks if t["video"] in run["videos"]]
        by_id = {t["id"]:t for t in tracks}
        mapping = ev.match(rows,batch,tracks,run["fps"])
        attributes = ev.attributes(rows,by_id,mapping,False)
        color = attributes["color"]
        extra = color["confusion"].get("white",{}).get("silver",0)+color["confusion"].get("silver",{}).get("white",0)
        results[name] = dict(matched=len(mapping), attributes=attributes,
                             relaxedColorAccuracy=color["accuracy"]+extra/color["valid"])
        for row in rows:
            t = by_id.get(mapping.get(row["sample_id"]),{})
            direction = "stopped" if t.get("motion") == "stopped" else t.get("direction")
            details.append(dict(version=name,sample_id=row["sample_id"],video=row["video_id"],
                                actualColor=row["color"],predictedColor=t.get("color"),
                                actualDirection=row["direction"],predictedDirection=direction))
    results.update(scope="Fixed development videos only",videos=run["videos"],samples=len(rows),frames=run["frames"])
    before, after = results["reference"]["attributes"],results["development"]["attributes"]
    results["accepted"] = all(after[k]["accuracy"] >= before[k]["accuracy"] for k in ("color","direction","vehicle_type"))
    output=folder/args.output_name
    output.mkdir(exist_ok=False)
    (output/"report.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
    with (output/"samples.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print(json.dumps({n:{k:{m:round(v[m],4) if v[m] is not None else None for m in ("accuracy","coverage")}
                                    for k,v in results[n]["attributes"].items() if k in ("color","direction","vehicle_type")}
                      for n in ("reference","development")},indent=2),flush=True)
    print("Accepted",results["accepted"],flush=True)


if __name__ == "__main__":
    main()
