"""Step 6 — feed the UA-DETRAC sequences into the running TrafficLens stack (videos via the API, events via PostGIS).

1. Videos → the system's own ingestion endpoint, POST {api}/videos (multipart field "files", as the frontend
   does). Each MP4 of TL_DETRAC_VIDEOS that is not yet in the source library (GET {api}/state → sources[].name)
   is uploaded once; the API probes it, stores it and applies recorded_at/tags from config/dataset.detrac.yaml.
2. Events → the PostGIS table "events" (migration scripts/detrac/alembic). UA-DETRAC has no event labels, so
   they are derived from its XML ground truth with fixed, documented rules:
     traffic_density  one per window of --window s (default 5): mean vehicles per frame (XML "density");
                      severity low < 6 ≤ medium < 11 ≤ high (vehicles/frame); confidence = share of the frames
                      of the window whose own count falls in the same band.
     stopped_vehicle  a vehicle whose annotated speed stays < 0.5 px/frame for ≥ 2 s; severity by duration
                      (≥ 2 s low, ≥ 5 s medium, ≥ 10 s high); confidence = 1 − mean speed / threshold.
     heavy_vehicle    a track of type bus or "others" (trucks...); severity low; confidence = 1 − mean
                      truncation ratio (how much of the vehicle is visible).
   Inputs are the outputs of the previous steps: manifest.detrac.jsonl (fps, recorded_at, location, annotation)
   and osm/<SEQ>.geojson (road_segment_id). time = recorded_at (SYNTHETIC) + frame / fps; geom = the camera
   point (SIMULATED location); status = resolved once end_time has passed; source = ua-detrac/<SEQ>.
   Ids are UUIDv5 of (sequence, type, key): re-runs upsert the same rows, rows of a source that the current
   rules no longer produce are deleted, unchanged rows are left untouched (updated_at kept).

Inside the api container (docker-compose.detrac.yml sets TL_DETRAC_* and TL_DATABASE_URL):
    docker compose -f docker-compose.yml -f docker-compose.detrac.yml exec api python -I /opt/detrac/ingest_detrac_events.py
On the host:
    python -X utf8 scripts/detrac/ingest_detrac_events.py --api http://localhost:8000/api \
        --db postgresql+psycopg://trafficlens:trafficlens@localhost:5432/trafficlens
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from sqlalchemy import create_engine, text

sys.dont_write_bytecode = True  # no __pycache__ in the source tree (and /opt/detrac is read-only in Docker)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I: add this folder explicitly

from detrac_common import Annotation, data_dir, dod, parse_annotation, use_utf8_output  # noqa: E402

NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "trafficlens:ua-detrac:events")
DEFAULT_DB = "postgresql+psycopg://trafficlens:trafficlens@localhost:5432/trafficlens"
BANDS = (("low", 6.0), ("medium", 11.0))  # density: < 6 low, < 11 medium, else high
HEAVY_TYPES = {"bus", "others"}

UPSERT = text("""
INSERT INTO events (id, type, severity, geom, road_segment_id, start_time, end_time, source, confidence, status)
VALUES (:id, :type, :severity, ST_SetSRID(ST_MakePoint(:lng, :lat), 4326), :road_segment_id, :start_time,
        :end_time, :source, :confidence, :status)
ON CONFLICT (id) DO UPDATE SET
    type = EXCLUDED.type, severity = EXCLUDED.severity, geom = EXCLUDED.geom,
    road_segment_id = EXCLUDED.road_segment_id, start_time = EXCLUDED.start_time, end_time = EXCLUDED.end_time,
    source = EXCLUDED.source, confidence = EXCLUDED.confidence, status = EXCLUDED.status, updated_at = now()
WHERE (events.type, events.severity, events.geom, events.road_segment_id, events.start_time, events.end_time,
       events.source, events.confidence, events.status)
   IS DISTINCT FROM (EXCLUDED.type, EXCLUDED.severity, EXCLUDED.geom, EXCLUDED.road_segment_id,
       EXCLUDED.start_time, EXCLUDED.end_time, EXCLUDED.source, EXCLUDED.confidence, EXCLUDED.status)
RETURNING (xmax = 0) AS inserted
""")
DELETE_STALE = text("DELETE FROM events WHERE source = :source AND NOT (id = ANY(:ids))")


@dataclass(frozen=True)
class DerivedEvent:
    key: str
    type: str
    severity: str
    first_frame: int
    last_frame: int
    confidence: float


def band(vehicles: float) -> str:
    return next((name for name, upper in BANDS if vehicles < upper), "high")


def density_events(ann: Annotation, fps: float, window_s: float) -> list[DerivedEvent]:
    frames = sorted(ann.density)
    size = max(1, round(window_s * fps))
    out = []
    for index, offset in enumerate(range(0, len(frames), size)):
        chunk = frames[offset:offset + size]
        counts = [ann.density[f] for f in chunk]
        level = band(sum(counts) / len(counts))
        agreement = sum(band(c) == level for c in counts) / len(counts)
        out.append(DerivedEvent(f"w{index:03d}", "traffic_density", level, chunk[0], chunk[-1], round(agreement, 3)))
    return out


def stopped_events(ann: Annotation, fps: float, speed_max: float, min_s: float) -> list[DerivedEvent]:
    tracks: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for box in ann.boxes:
        tracks[box.track_id].append((box.frame, box.speed))
    out = []
    for track_id, observations in sorted(tracks.items()):
        runs, run = [], []
        for frame, speed in sorted(observations):
            if speed < speed_max and run and frame == run[-1][0] + 1:
                run.append((frame, speed))
                continue
            if run:
                runs.append(run)
            run = [(frame, speed)] if speed < speed_max else []
        if run:
            runs.append(run)
        for run in runs:
            duration = len(run) / fps
            if duration < min_s:
                continue
            severity = "high" if duration >= 10 else "medium" if duration >= 5 else "low"
            confidence = 1 - (sum(s for _, s in run) / len(run)) / speed_max
            out.append(DerivedEvent(f"t{track_id}-f{run[0][0]}", "stopped_vehicle", severity, run[0][0], run[-1][0],
                                    round(confidence, 3)))
    return out


def heavy_events(ann: Annotation) -> list[DerivedEvent]:
    tracks = defaultdict(list)
    for box in ann.boxes:
        tracks[box.track_id].append(box)
    out = []
    for track_id, boxes in sorted(tracks.items()):
        vehicle_type = Counter(b.vehicle_type for b in boxes).most_common(1)[0][0]
        if vehicle_type in HEAVY_TYPES:
            frames = [b.frame for b in boxes]
            visible = 1 - sum(b.truncation for b in boxes) / len(boxes)
            out.append(DerivedEvent(f"t{track_id}", "heavy_vehicle", "low", min(frames), max(frames), round(visible, 3)))
    return out


def load_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"[LỖI] Không thấy {path}. Chạy bước 3 (detrac_manifest_adapter.py) trước.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def road_segment(geojson: Path) -> str | None:
    if not geojson.is_file():
        raise SystemExit(f"[LỖI] Không thấy {geojson}. Chạy bước 4 (run_detrac_osm.py) trước.")
    camera = json.loads(geojson.read_text(encoding="utf-8"))["features"][0]["properties"]
    return camera.get("road_segment_id")


def wait_healthy(client: httpx.Client, timeout_s: float) -> None:
    deadline, last = time.monotonic() + timeout_s, ""
    while time.monotonic() < deadline:
        try:
            response = client.get("/health")
            if response.status_code == 200:
                return
            last = f"HTTP {response.status_code}: {response.text[:120]}"
        except httpx.TransportError as exc:
            last = exc.__class__.__name__
        time.sleep(3)
    raise SystemExit(f"[LỖI] API chưa sẵn sàng sau {timeout_s:.0f} giây ({last}).")


def upload_videos(api: str, videos: list[Path], timeout_s: float) -> None:
    with httpx.Client(base_url=api.rstrip("/"), timeout=300) as client:
        wait_healthy(client, timeout_s)
        known = {s["name"] for s in client.get("/state").raise_for_status().json().get("sources", [])}
        for video in videos:
            if video.name in known:
                print(f"[ok] {video.name}: đã có trong kho nguồn của TrafficLens (bỏ qua tải lên)")
                continue
            with video.open("rb") as fh:
                response = client.post("/videos", files={"files": (video.name, fh, "video/mp4")})
            if response.status_code != 201:
                raise SystemExit(f"[LỖI] POST /videos {video.name}: HTTP {response.status_code} {response.text[:200]}")
            print(f"[ok] {video.name}: đã tải lên qua POST {api.rstrip('/')}/videos → {response.json()['ids']}")
        names = {s["name"] for s in client.get("/state").raise_for_status().json().get("sources", [])}
        dod(all(v.name in names for v in videos),
            f"kho nguồn TrafficLens có {sum(v.name in names for v in videos)}/{len(videos)} video UA-DETRAC")


def main(argv: list[str] | None = None) -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default=os.environ.get("DETRAC_API_URL", "http://localhost:8000/api"))
    parser.add_argument("--db", default=os.environ.get("DETRAC_DATABASE_URL") or os.environ.get("TL_DATABASE_URL")
                        or DEFAULT_DB)
    parser.add_argument("--manifest", type=Path,
                        default=Path(os.environ.get("TL_DETRAC_MANIFEST") or data_dir() / "manifest.detrac.jsonl"))
    parser.add_argument("--videos", default=os.environ.get("TL_DETRAC_VIDEOS", ""),
                        help="MP4 cách nhau bởi dấu phẩy (mặc định: TL_DETRAC_VIDEOS, nếu trống: mọi video trong manifest)")
    parser.add_argument("--window", type=float, default=5.0, help="Cửa sổ traffic_density (giây)")
    parser.add_argument("--stop-speed", type=float, default=0.5, help="Ngưỡng 'đứng yên' (px/khung, thuộc tính speed)")
    parser.add_argument("--stop-seconds", type=float, default=2.0, help="Thời gian đứng yên tối thiểu (giây)")
    parser.add_argument("--skip-upload", action="store_true", help="Không tải video lên API")
    parser.add_argument("--wait", type=float, default=180.0, help="Chờ API healthy tối đa (giây)")
    args = parser.parse_args(argv)

    base = args.manifest.parent
    entries = load_manifest(args.manifest)
    if args.videos.strip():
        listed = {Path(v.strip()).stem: Path(v.strip()) for v in args.videos.split(",") if v.strip()}
        unknown = sorted(set(listed) - {e["sequence"] for e in entries})
        if unknown:
            raise SystemExit(f"[LỖI] Video không có trong manifest: {', '.join(unknown)}")
        entries = [e for e in entries if e["sequence"] in listed]
    else:
        listed = {e["sequence"]: base / e["video"] for e in entries}
    missing = [str(p) for p in listed.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"[LỖI] Thiếu file video: {', '.join(missing)}")

    if not args.skip_upload:
        upload_videos(args.api, [listed[e["sequence"]] for e in entries], args.wait)

    now = datetime.now(timezone.utc)
    engine = create_engine(args.db, future=True, pool_pre_ping=True)
    totals = Counter()
    with engine.begin() as conn:  # one transaction for every sequence: all or nothing
        for e in entries:
            ann = parse_annotation(base / e["annotation"])
            fps = float(e["fps"])
            origin = datetime.fromisoformat(e["recorded_at"])
            road = road_segment(data_dir() / "osm" / f"{e['sequence']}.geojson")
            source = f"ua-detrac/{e['sequence']}"
            derived = [*density_events(ann, fps, args.window),
                       *stopped_events(ann, fps, args.stop_speed, args.stop_seconds),
                       *heavy_events(ann)]
            ids = []
            for ev in derived:
                event_id = uuid.uuid5(NAMESPACE, f"{e['sequence']}/{ev.type}/{ev.key}")
                ids.append(event_id)
                start = origin + timedelta(seconds=(ev.first_frame - 1) / fps)
                end = origin + timedelta(seconds=ev.last_frame / fps)
                row = conn.execute(UPSERT, {
                    "id": event_id, "type": ev.type, "severity": ev.severity, "lng": e["location"]["lng"],
                    "lat": e["location"]["lat"], "road_segment_id": road, "start_time": start, "end_time": end,
                    "source": source, "confidence": ev.confidence, "status": "resolved" if end <= now else "active",
                }).first()
                totals["inserted" if row and row.inserted else "updated" if row else "unchanged"] += 1
            totals["deleted"] += conn.execute(DELETE_STALE, {"source": source, "ids": ids}).rowcount
            kinds = Counter(ev.type for ev in derived)
            print(f"[ok] {source}: {len(derived)} sự kiện ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}),"
                  f" road_segment_id {road}")
        print(f"[ok] PostGIS events: thêm {totals['inserted']}, cập nhật {totals['updated']}, "
              f"giữ nguyên {totals['unchanged']}, xóa {totals['deleted']}")
        counts = conn.execute(text(
            "SELECT source, type, count(*) AS n, min(start_time) AS first, max(end_time) AS last "
            "FROM events WHERE source = ANY(:sources) GROUP BY source, type ORDER BY source, type"),
            {"sources": [f"ua-detrac/{e['sequence']}" for e in entries]}).all()
    for c in counts:
        print(f"    {c.source:<20} {c.type:<16} {c.n:>3}   {c.first:%Y-%m-%d %H:%M:%S%z} → {c.last:%H:%M:%S%z}")
    with_events = {c.source for c in counts}
    ok = dod(len(with_events) == len(entries),
             f"PostGIS có sự kiện của {len(with_events)}/{len(entries)} sequence ({sum(c.n for c in counts)} dòng)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
