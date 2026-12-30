"""Export the predictions of one experiment for MOT/detection scoring, READ-ONLY on PostgreSQL.

The ``tracks`` table keeps, per trajectory, only the centre path ``[offset_ms, cx, cy]`` (no box size), so boxes
are recovered by replaying the very frames the virtual camera sent through the ORIGINAL endpoint ``/v1/detect`` of
the running AI worker (same InferenceEngine: YOLO → without_riders → ByteTrack → embedding), under a separate run id
``eval-<run>`` that is released afterwards. The replay is then checked against PostgreSQL:

1. frames: the number of frames the simulator delivered (producer_deliveries) = frames re-sampled here, and every
   offset stored in a track path is one of them;
2. tracks: every stored track must coincide, point by point, with a replayed track (same centres at the same
   offsets, 4-decimal rounding of aggregation.py) → ``agreement.json``.

Outputs in backend/data/eval/<experiment>/:
  frames.json            sampled frames per sequence (index, position, offset_ms, XML frame)
  db_tracks.csv          the stored tracks (read-only copy)
  replay_<seq>.json      /v1/detect answer without images/embeddings
  pred_tracker.csv       every confirmed ByteTrack box of the replay (level "tracker")
  pred_persisted.csv     boxes of the tracks stored in PostgreSQL (level "persisted"), id = TrackRow.id
  track_gt_map.csv       stored track → UA-DETRAC vehicle (IoU ≥ 0.5 majority over its boxes)
  agreement.json
  reid_crops.jsonl       every embedded crop of the replay (Re-ID sample: local track, GT vehicle by IoU ≥ 0.5, vector)
  reid_tracks.jsonl      stored track vectors + payload read from Qdrant (read-only scroll)

Frames: frames_<SEQ>.jsonl of dump_frames.py (encoded inside the simulator image) when present, else re-encoded with
the host OpenCV (agreement.json says which).

Usage (repository root, stack DETRAC running, no run in progress):
  AI_URL=http://localhost:$(docker compose -f docker-compose.yml -f docker-compose.detrac.yml port ai 8100 | cut -d: -f2)
  backend/.venv/Scripts/python.exe -X utf8 backend/scripts/eval/export_tracks_mot.py --experiment <id> \
      --sample-fps 1 --ai-url "$AI_URL"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import httpx  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

from eval_common import (  # noqa: E402
    SEQUENCES,
    VIDEO_DIR,
    encode_like_simulator,
    experiment_dir,
    iou,
    iter_sampled_frames,
    load_gt,
    log_command,
    write_json,
)

DEFAULT_DB = "postgresql+psycopg://trafficlens:trafficlens@localhost:5432/trafficlens"
PRED_FIELDS = ["seq", "k", "gt_frame", "offset_ms", "track", "cls", "conf", "x1", "y1", "x2", "y2"]


def read_only_engine(url: str):
    return create_engine(url, connect_args={"options": "-c default_transaction_read_only=on"})


def find_run(conn, camera_id: str, file_name: str) -> dict:
    rows = conn.execute(text(
        "SELECT r.id, r.camera_id, r.source_id, r.mode, r.status, r.indexed, r.start_at, s.name, s.duration "
        "FROM runs r JOIN sources s ON s.id = r.source_id "
        "WHERE r.camera_id = :cam AND s.name = :name AND r.mode = 'offline' ORDER BY r.start_at DESC NULLS LAST"),
        {"cam": camera_id, "name": file_name}).mappings().all()
    if not rows:
        raise SystemExit(f"Không thấy lượt Offline của {file_name} trên {camera_id}")
    run = dict(rows[0])
    if run["status"] != "played" or run["indexed"] < run["duration"]:
        raise SystemExit(f"Lượt {run['id']} chưa hoàn tất (status={run['status']}, indexed={run['indexed']}/{run['duration']})")
    return run


def delivered_frames(conn, run_id: str) -> int:
    return conn.execute(text(
        "SELECT count(DISTINCT frame_no) FROM producer_deliveries WHERE run_id = :r AND final = 0 AND confirmed = 1"),
        {"r": run_id}).scalar_one()


def stored_tracks(conn, run_id: str) -> list[dict]:
    return [dict(r) for r in conn.execute(text(
        "SELECT id, run_id, camera_id, track_no, vehicle_type, vehicle_conf, color, color_conf, first_offset_ms, "
        "last_offset_ms, best_offset_ms, first_time, frames, motion, stop_seconds, activity, direction, path "
        "FROM tracks WHERE run_id = :r ORDER BY first_offset_ms, track_no"), {"r": run_id}).mappings()]


def replay(ai_url: str, run_id: str, frames, batch: int) -> list[dict]:
    with httpx.Client(base_url=ai_url.rstrip("/"), timeout=600) as client:
        health = client.get("/health").json()
        if health.get("active_run"):
            raise SystemExit(f"AI worker đang xử lý lượt {health['active_run']}: chờ xong rồi chạy lại")
        out: list[dict] = []
        client.post("/v1/runs/release", json={"runId": run_id}).raise_for_status()  # fresh tracker
        try:
            for start in range(0, len(frames), batch):
                body = {"frames": [{"runId": run_id, "frameNo": f["frame_no"], "offsetMs": f["offset_ms"],
                                    "jpegB64": f["jpeg"], "width": f["w"], "height": f["h"]}
                                   for f in frames[start:start + batch]]}
                response = client.post("/v1/detect", json=body)
                response.raise_for_status()
                out.extend(response.json()["frames"])
        finally:
            client.post("/v1/runs/release", json={"runId": run_id})
    for frame in out:  # images are not needed; the Re-ID vectors go to reid_crops.jsonl, not to replay_<seq>.json
        for det in frame["detections"]:
            crop = det.pop("crop", None) or {}
            det["color"] = crop.get("color")
            det["embedded"] = bool(crop.get("embedding"))
            if crop.get("embedding"):
                det["_embedding"] = crop["embedding"]
    return out


def stored_vectors(qdrant_url: str, collection: str, run_ids: list[str]) -> list[dict]:
    """Track vectors as the system stored them in Qdrant (read-only scroll): the Re-ID features that the
    cross-camera linker and "tìm xe giống" compare."""
    points, offset = [], None
    with httpx.Client(base_url=qdrant_url.rstrip("/"), timeout=60) as client:
        while True:
            body = {"limit": 256, "with_payload": True, "with_vector": True,
                    "filter": {"must": [{"key": "run_id", "match": {"any": run_ids}}]}}
            if offset is not None:
                body["offset"] = offset
            response = client.post(f"/collections/{collection}/points/scroll", json=body)
            response.raise_for_status()
            result = response.json()["result"]
            points.extend(result["points"])
            offset = result.get("next_page_offset")
            if offset is None:
                return [{**p["payload"], "vector": p["vector"]} for p in points]


def centre(box, w, h) -> tuple[float, float]:
    return round((box[0] + box[2]) / 2 / max(w, 1), 4), round((box[1] + box[3]) / 2 / max(h, 1), 4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="experiment id (folder of performance_logs/)")
    ap.add_argument("--sample-fps", type=int, required=True, help="TL_SAMPLE_FPS of the experiment")
    ap.add_argument("--ai-url", required=True)
    ap.add_argument("--db-url", default=DEFAULT_DB)
    ap.add_argument("--batch", type=int, default=16, help="frames per /v1/detect call (TL_AI_BATCH_SIZE)")
    ap.add_argument("--qdrant-url", default="http://localhost:6333", help="'' to skip reading the stored track vectors")
    ap.add_argument("--qdrant-collection", default="tracks", help="TL_QDRANT_COLLECTION")
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)

    engine = read_only_engine(args.db_url)
    frames_json, agreement, tracks_rows, map_rows, reid_crops, run_ids = {}, {}, [], [], [], []
    pred = {"tracker": [], "persisted": []}
    with engine.connect() as conn:
        for seq, camera in SEQUENCES.items():
            run = find_run(conn, camera, f"{seq}.mp4")
            run_ids.append(run["id"])
            dumped = out / f"frames_{seq}.jsonl"  # written by dump_frames.py inside the simulator image
            if dumped.exists():
                frames = [json.loads(line) for line in dumped.read_text(encoding="utf-8").splitlines() if line.strip()]
                frames_source = "simulator image (dump_frames.py)"
            else:
                print(f"[CẢNH BÁO] thiếu {dumped.name}: mã hóa khung trên máy host (OpenCV có thể khác simulator)")
                frames, frames_source = [], "host OpenCV"
                for sf, image in iter_sampled_frames(VIDEO_DIR / f"{seq}.mp4", args.sample_fps):
                    jpeg, w, h = encode_like_simulator(image)
                    frames.append({"index": sf.index, "position": sf.position, "frame_no": sf.frame_no,
                                   "offset_ms": sf.offset_ms, "gt_frame": sf.gt_frame, "jpeg": jpeg, "w": w, "h": h})
            by_offset = {f["offset_ms"]: k for k, f in enumerate(frames)}
            delivered = delivered_frames(conn, run["id"])
            tracks = stored_tracks(conn, run["id"])
            path_offsets = {int(p[0]) for t in tracks for p in (t["path"] or [])}
            unknown_offsets = sorted(path_offsets - set(by_offset))

            answer = replay(args.ai_url, f"eval-{run['id']}", frames, args.batch)
            gt = load_gt(seq)
            for k, frame in enumerate(answer):  # Re-ID samples: every embedded crop (one per selected detection)
                for det in frame["detections"]:
                    vector = det.pop("_embedding", None)
                    if vector is None:
                        continue
                    candidates = [(iou(tuple(det["bbox"]), g.box), g.gt_id) for g in gt.frames.get(frames[k]["gt_frame"], [])]
                    hit = max(candidates, default=(0.0, None))
                    reid_crops.append({"seq": seq, "k": k + 1, "offset_ms": frames[k]["offset_ms"], "track": det["trackNo"],
                                       "cls": det["cls"], "conf": det["conf"], "bbox": det["bbox"],
                                       "gt_id": hit[1] if hit[0] >= 0.5 else None, "embedding": vector})
            write_json(out / f"replay_{seq}.json", {"run_id": run["id"], "frames": answer})
            obs = defaultdict(dict)  # track no → {offset: detection}
            for k, frame in enumerate(answer):
                f = frames[k]
                assert frame["offsetMs"] == f["offset_ms"], "the AI answer is not in frame order"
                for det in frame["detections"]:
                    obs[det["trackNo"]][f["offset_ms"]] = det
                    pred["tracker"].append({"seq": seq, "k": k + 1, "gt_frame": f["gt_frame"], "offset_ms": f["offset_ms"],
                                            "track": det["trackNo"], "cls": det["cls"], "conf": det["conf"],
                                            **dict(zip(("x1", "y1", "x2", "y2"), det["bbox"]))})

            exact = partial = unmatched = same_number = 0
            for t in tracks:
                points = [(int(p[0]), float(p[1]), float(p[2])) for p in (t["path"] or [])]
                best_no, best_share = None, 0.0
                for no, seen in obs.items():
                    ok = sum(1 for off, cx, cy in points if off in seen and all(
                        abs(a - b) <= 1.01e-4 for a, b in zip(centre(seen[off]["bbox"], frames[by_offset[off]]["w"],
                                                                      frames[by_offset[off]]["h"]), (cx, cy))))
                    share = ok / len(points) if points else 0.0
                    if share > best_share:
                        best_no, best_share = no, share
                exact += best_share == 1.0
                partial += 0 < best_share < 1.0
                unmatched += best_share == 0.0
                same_number += best_no == t["track_no"]
                votes: Counter = Counter()
                for off, _cx, _cy in points:
                    det = obs.get(best_no, {}).get(off) if best_no is not None else None
                    if det is None:
                        continue
                    k = by_offset[off]
                    pred["persisted"].append({"seq": seq, "k": k + 1, "gt_frame": frames[k]["gt_frame"], "offset_ms": off,
                                              "track": t["id"], "cls": t["vehicle_type"], "conf": det["conf"],
                                              **dict(zip(("x1", "y1", "x2", "y2"), det["bbox"]))})
                    candidates = [(iou(tuple(det["bbox"]), g.box), g.gt_id) for g in gt.frames.get(frames[k]["gt_frame"], [])]
                    hit = max(candidates, default=(0.0, None))
                    if hit[0] >= 0.5:
                        votes[hit[1]] += 1
                gt_id, n = votes.most_common(1)[0] if votes else (None, 0)
                if gt_id is not None and n * 2 < len(points):
                    gt_id = None  # no majority: the track does not follow one labelled vehicle
                map_rows.append({"seq": seq, "track": t["id"], "track_no": t["track_no"], "vehicle_type": t["vehicle_type"],
                                 "color": t["color"], "motion": t["motion"], "activity": t["activity"], "frames": t["frames"],
                                 "points": len(points), "replay_match_share": round(best_share, 4), "gt_id": gt_id,
                                 "gt_votes": n, "gt_raw_type": gt.raw_type.get(gt_id) if gt_id else None})
                tracks_rows.append({**{k: v for k, v in t.items() if k != "path"}, "seq": seq, "points": len(points)})

            frames_json[seq] = [{k: v for k, v in f.items() if k != "jpeg"} for f in frames]
            agreement[seq] = {"run_id": run["id"], "source": run["name"], "duration_s": run["duration"],
                              "frames_source": frames_source,
                              "frames_resampled": len(frames), "frames_delivered_db": delivered,
                              "frames_equal": len(frames) == delivered, "path_offsets_not_resampled": unknown_offsets[:20],
                              "db_tracks": len(tracks), "replay_tracks": len(obs), "exact_track_matches": exact,
                              "partial_track_matches": partial, "unmatched_tracks": unmatched,
                              "same_track_number": same_number}

    with (out / "reid_crops.jsonl").open("w", encoding="utf-8") as fh:
        for row in reid_crops:
            fh.write(json.dumps(row) + "\n")
    if args.qdrant_url:
        with (out / "reid_tracks.jsonl").open("w", encoding="utf-8") as fh:
            for row in stored_vectors(args.qdrant_url, args.qdrant_collection, run_ids):
                fh.write(json.dumps(row) + "\n")
    write_json(out / "frames.json", frames_json)
    write_json(out / "agreement.json", agreement)
    for level, rows in pred.items():
        with (out / f"pred_{level}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=PRED_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    for name, rows in (("db_tracks.csv", tracks_rows), ("track_gt_map.csv", map_rows)):
        with (out / name).open("w", newline="", encoding="utf-8") as fh:
            if rows:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    for seq, a in agreement.items():
        print(f"[{seq}] khung: lấy mẫu lại {a['frames_resampled']} / DB {a['frames_delivered_db']}; "
              f"track DB {a['db_tracks']}: khớp hoàn toàn {a['exact_track_matches']}, một phần {a['partial_track_matches']}, "
              f"không khớp {a['unmatched_tracks']}")
    ok = all(a["frames_equal"] and not a["path_offsets_not_resampled"] and a["exact_track_matches"] == a["db_tracks"]
             for a in agreement.values())
    print("[OK] replay trùng khớp PostgreSQL" if ok else "[CẢNH BÁO] replay chưa trùng khớp hoàn toàn: xem agreement.json")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
