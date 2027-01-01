"""Diagnose reference-time coverage using original XML; never change official scores."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    args = parser.parse_args()
    folder = args.session.resolve()
    snapshot = folder / "snapshot"
    sys.path[:0] = [str(snapshot / "scripts/attribute_eval"), str(snapshot),
                    str(snapshot / "scripts/aifix"), str(snapshot / "scripts/eval")]
    import evaluate as ev
    batch = json.loads((folder / "inputs/batch.json").read_bytes())
    extended = copy.deepcopy(batch)
    rows = ev.read_csv(folder / "final-export/final_annotations.csv")
    for row in rows:
        row["bbox"] = json.loads(row["bbox"])
    labels = {r["sample_id"]: r for r in rows}
    tracks = json.loads((folder / "predictions/tracks.json").read_bytes())
    report = json.loads((folder / "official-report/report.json").read_bytes())
    sources, evidence, source_files = {}, {}, {}
    for video in batch["videos"]:
        vid = video["video_id"]
        path = ROOT / "tools/annotation/work/raw" / vid / f"{vid}.xml"
        if not path.exists():
            continue
        xml = ET.parse(path).getroot()
        assert xml.attrib["name"] == vid
        source = {}
        for frame in xml.findall("frame"):
            n = int(frame.attrib["num"])
            for item in frame.findall("target_list/target"):
                box = item.find("box")
                x, y, w, h = [float(box.attrib[k]) for k in ("left", "top", "width", "height")]
                source.setdefault(item.attrib["id"], {})[n] = [round(x), round(y), round(x+w), round(y+h)]
        sources[vid] = source
        source_files[vid] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for sample in extended["samples"]:
        sid = sample["sample_id"]
        if sid not in labels:
            continue
        refs = sources.get(sample["video_id"], {}).get(str(sample["track_id"]))
        row = labels[sid]
        if not refs or any(v["frame_id"] not in refs or ev.iou(v["bbox"], refs[v["frame_id"]]) < .9 for v in sample["views"]):
            evidence[sid] = "No verified XML trajectory"
            continue
        if int(row["frame_id"]) not in refs or ev.iou(row["bbox"], refs[int(row["frame_id"])]) < .9:
            evidence[sid] = "Human box differs; needs manual identity review"
            continue
        sample["track_frames"] = {str(n): b for n, b in refs.items()}
        evidence[sid] = "Original XML trajectory agrees with all representative boxes and human-reviewed box"
    mapping = ev.match(rows, extended, tracks, report["run"]["fps"])
    original = report["mapping"]
    recovered = [r for r in rows if r["sample_id"] not in original and r["sample_id"] in mapping]
    lost = [r for r in rows if r["sample_id"] in original and r["sample_id"] not in mapping]
    output = folder / "matching-diagnosis"
    output.mkdir(exist_ok=True)
    (output / "reference-batch.json").write_text(json.dumps(extended, ensure_ascii=False, indent=2), encoding="utf-8")
    provenance = dict(originalBatchSha256=hashlib.sha256((folder / "inputs/batch.json").read_bytes()).hexdigest(),
                      xmlSources=source_files, sampleEvidence=evidence,
                      policy="Only add track_frames from the original XML when every representative box and the human-reviewed box agree at IoU >= 0.9. "
                             "All original sample metadata, representative views, human labels, predictions, matching thresholds and queries are preserved.")
    (output / "reference-provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    details = []
    by_id = {t["id"]: t for t in tracks}
    by_sample = {s["sample_id"]: s for s in extended["samples"]}
    videos = {v["video_id"]: v for v in batch["videos"]}
    examples = []
    for row in recovered:
        sid, video = row["sample_id"], videos[row["video_id"]]
        track = by_id[mapping[sid]]
        rate = video.get("fps") or 25
        refs = {int(k): b for k, b in by_sample[sid].get("track_frames", {}).items()}
        best = None
        for offset, *box in track["boxes"]:
            frame = round(1+offset*rate/1000)
            if frame not in refs:
                continue
            pixel = [v*s for v, s in zip(box, [video["width"],video["height"]]*2)]
            value = ev.iou(pixel, refs[frame])
            if best is None or value > best["iou"]:
                best = dict(frame_id=frame, iou=value, reference=refs[frame], prediction=pixel)
        if best:
            examples.append(dict(sample_id=sid, video_id=row["video_id"], reviewedFrame=int(row["frame_id"]),
                                 reviewedBox=row["bbox"], track_id=track["id"], evidence=evidence.get(sid), **best))
    for row in rows:
        sid = row["sample_id"]
        details.append(dict(sample_id=sid, video_id=row["video_id"], frame_id=row["frame_id"],
                            referenceEvidence=evidence.get(sid, ""), originalMatched=sid in original,
                            trajectoryMatched=sid in mapping, originalTrack=original.get(sid, ""), trajectoryTrack=mapping.get(sid, "")))
    with (output / "diagnosis.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader(); writer.writerows(details)
    summary = dict(status="diagnostic only; not a new model/configuration or official score",
                   reviewedSamples=len(rows), originalMatched=len(original), trajectoryReferenceMatched=len(mapping),
                   previouslyUnmatchedNowAligned=len(recovered), previouslyMatchedNowUnassigned=len(lost),
                   verifiedXmlSamples=sum(v.startswith("Original XML") for v in evidence.values()),
                   explanation="Original scorer used at most three representative boxes for many vehicles. "
                               "XML provides same-vehicle boxes at actual prediction frame times. Human labels and predictions are unchanged.",
                   examples=examples)
    (output / "diagnosis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, ensure_ascii=False, indent=2))
    print(json.dumps(examples[:4], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
