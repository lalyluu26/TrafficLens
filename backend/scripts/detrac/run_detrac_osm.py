"""Step 4 — OpenStreetMap road data around each UA-DETRAC camera, through the original scripts/osm_lookup.py.

1. detrac_locations.json → data/osm/detrac_cameras.csv, the input format of the original tool
   (camera_id,name,lat,lng).
2. Runs the original ``osm_lookup.main()`` unchanged (loaded by file path) → data/osm/cameras.geojson and
   data/osm/dataset_cameras.yaml. It accepts an injected HTTP client: this wrapper passes a caching client that
   stores every Overpass answer in data/osm/cache/. Re-runs make no request to the shared public server; a
   miss makes one request plus at most 3 retries on 429/5xx/timeouts (the public server answers 502/504 when it
   is overloaded); an answer carrying an Overpass runtime-error remark is never cached.
3. Per sequence, data/osm/<SEQ>.geojson: the camera point (with road_segment_id = the OSM way the original
   tool ranks first) and the named roads around it (way centres), from the original ``roads_near()``.
4. Generates config/dataset.detrac.yaml (TL_DATASET_CONFIG of the overlay): cameras with aliases and road
   names, videos with recorded_at, and a ``detrac`` block pointing at the GeoJSON files.
5. DoD: three non-empty GeoJSON files; the YAML loads with yaml.safe_load AND with the system's own
   trafficlens.domain.topology.Topology.load.

The positions are real Beijing intersections, but placing UA-DETRAC there is a SIMULATION (no GPS in the
dataset): every output says so. Road data © OpenStreetMap contributors (ODbL).

Usage:
    python -X utf8 scripts/detrac/run_detrac_osm.py [--radius 60] [--offline] [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import httpx
import yaml

sys.dont_write_bytecode = True  # no __pycache__ in the source tree (scripts/, trafficlens/)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I: add this folder explicitly

from detrac_common import (  # noqa: E402
    BACKEND_DIR,
    DATASET_CONFIG,
    Sequence,
    data_dir,
    dod,
    load_original,
    load_sequences,
    parse_annotation,
    rel_to_data,
    use_utf8_output,
    write_text_atomic,
)

RETRYABLE = {429, 500, 502, 503, 504}
# overpass-api.de answers HTTP 406 to the original USER_AGENT (its placeholder "your-email@example.com"):
# the client injected here identifies itself without that placeholder. Set DETRAC_OVERPASS_USER_AGENT to add
# a real contact, as the OSM usage policy recommends.
DEFAULT_USER_AGENT = "TrafficLens-student-project/1.0 (course project; UA-DETRAC overlay)"


class CachedResponse:
    """The two members of httpx.Response that osm_lookup uses."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class CachingOverpassClient:
    """Stands in for the httpx.Client of osm_lookup.main(client=...): only ``post`` is used by the original."""

    def __init__(self, cache_dir: Path, user_agent: str, timeout: float = 60.0, retries: int = 3,
                 offline: bool = False, endpoint: str | None = None) -> None:
        self.cache_dir, self.retries, self.offline, self.endpoint = cache_dir, retries, offline, endpoint
        self._http = httpx.Client(timeout=timeout, headers={"User-Agent": user_agent})
        self.requests = self.hits = 0

    def path(self, query: str) -> Path:
        return self.cache_dir / f"overpass_{hashlib.sha256(query.encode('utf-8')).hexdigest()[:20]}.json"

    def cached(self, query: str) -> dict | None:
        path = self.path(query)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def post(self, url: str, data: dict | None = None, **kwargs) -> CachedResponse:
        query = (data or {})["data"]
        if (payload := self.cached(query)) is not None:
            self.hits += 1
            return CachedResponse(payload)
        if self.offline:
            raise SystemExit(f"[LỖI] --offline nhưng chưa có cache cho truy vấn Overpass:\n{query}")
        target = self.endpoint or url
        for attempt in range(1, self.retries + 2):
            problem = ""
            try:
                self.requests += 1
                response = self._http.post(target, data=data, **kwargs)
                if response.status_code in RETRYABLE:
                    problem = f"HTTP {response.status_code}"
                elif response.status_code == 406:
                    raise SystemExit("[LỖI] Overpass từ chối User-Agent (HTTP 406). Đặt DETRAC_OVERPASS_USER_AGENT="
                                     "\"<tên ứng dụng> (<liên hệ thật>)\" rồi chạy lại.")
                else:
                    response.raise_for_status()
                    payload = response.json()
                    remark = str(payload.get("remark", ""))
                    if "error" in remark.lower():  # e.g. "runtime error: Query timed out": incomplete answer
                        problem = f"Overpass remark: {remark[:120]}"
                    else:
                        write_text_atomic(self.path(query), json.dumps(payload, ensure_ascii=False))
                        return CachedResponse(payload)
            except httpx.TransportError as exc:
                problem = exc.__class__.__name__
            if attempt > self.retries:
                raise SystemExit(f"[LỖI] Overpass ({target}) không trả lời được sau {attempt} lần: {problem}. "
                                 "Thử lại sau, hoặc đặt DETRAC_OVERPASS_URL=<máy chủ Overpass khác>.")
            wait = 10 * attempt
            print(f"[..] Overpass: {problem}; thử lại sau {wait} giây ({attempt}/{self.retries})", flush=True)
            time.sleep(wait)
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._http.close()


def write_cameras_csv(path: Path, sequences: list[Sequence]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["camera_id", "name", "lat", "lng"])
    for seq in sequences:
        writer.writerow([seq.camera_id, seq.title, seq.lat, seq.lng])
    write_text_atomic(path, buffer.getvalue())


def sequence_geojson(seq: Sequence, roads: list[dict], centres: dict[int, dict], attribution: str) -> dict:
    nearest = roads[0] if roads else {}
    camera = {
        "type": "Feature",
        "id": seq.camera_id,
        "geometry": {"type": "Point", "coordinates": [seq.lng, seq.lat]},
        "properties": {
            "kind": "camera", "sequence": seq.name, "camera_id": seq.camera_id, "name": seq.title,
            "intersection": seq.intersection, "osm_nodes": list(seq.osm_nodes),
            "road_name": nearest.get("name"),
            "road_segment_id": f"osm:way/{nearest['osm_way_id']}" if nearest else None,
            "roads": [r["name"] for r in roads[:3]],
            "recorded_at": seq.recorded_at.isoformat(), "recorded_at_is_synthetic": True,
            "location_is_synthetic": True,
        },
    }
    road_features = [
        {
            "type": "Feature",
            "id": f"osm:way/{r['osm_way_id']}",
            "geometry": {"type": "Point", "coordinates": [centres[r["osm_way_id"]]["lon"], centres[r["osm_way_id"]]["lat"]]},
            "properties": {"kind": "road_centre", "name": r["name"], "name_en": r.get("name_en", ""),
                           "highway": r.get("highway", ""), "osm_way_id": r["osm_way_id"],
                           "distance_m": r["distance_m"]},
        }
        for r in roads
        if r.get("osm_way_id") in centres
    ]
    return {"type": "FeatureCollection", "name": seq.name, "attribution": attribution,
            "features": [camera, *road_features]}


def dataset_yaml(sequences: list[Sequence], details: dict[str, dict], attribution: str) -> str:
    cameras, videos, block = [], [], {}
    for seq in sequences:
        d = details[seq.name]
        road = d["road_name"] or seq.intersection
        aliases = list(dict.fromkeys([seq.name, *seq.aliases, *d["roads"][:2]]))
        cameras.append({
            "id": seq.camera_id, "name": seq.title, "location": f"{road} · Bắc Kinh (vị trí giả lập)",
            "aliases": aliases, "lat": seq.lat, "lng": seq.lng, "road_name": road,
            "road_segment_id": d["road_segment_id"], "geojson": rel_to_data(seq.geojson_path),
        })
        videos.append({"file": seq.video_path.name, "recorded_at": seq.recorded_at.isoformat(),
                       "tags": ["ua-detrac", seq.name, *([d["weather"]] if d["weather"] else [])]})
        block[seq.name] = {
            "camera_id": seq.camera_id, "source": seq.source, "video": rel_to_data(seq.video_path),
            "annotation": rel_to_data(seq.xml_path), "geojson": rel_to_data(seq.geojson_path),
            "road_segment_id": d["road_segment_id"], "lat": seq.lat, "lng": seq.lng,
            "recorded_at": seq.recorded_at.isoformat(),
        }
    header = (
        "# TrafficLens dataset manifest for UA-DETRAC (TL_DATASET_CONFIG=config/dataset.detrac.yaml).\n"
        "# GENERATED by scripts/detrac/run_detrac_osm.py from scripts/detrac/detrac_locations.json and OpenStreetMap:\n"
        "# edit those and re-run the script (or scripts/run_detrac_pipeline.sh), not this file.\n"
        f"# Road names: {attribution}\n"
        "# UA-DETRAC has no GPS and no capture time: lat/lng (real Beijing intersections) and recorded_at are SIMULATED.\n"
        "# cameras/edges/videos follow config/dataset.yaml (extra keys are ignored by trafficlens.domain.topology).\n"
        "# edges: none, UA-DETRAC sequences are independent cameras (not usable to measure cross-camera tracing).\n"
        "# detrac: paths relative to the data folder (backend/data on the host, /data in Docker).\n"
    )
    body = yaml.safe_dump({"cameras": cameras, "edges": [], "videos": videos,
                           "detrac": {"manifest": "manifest.detrac.jsonl", "osm_cameras": "osm/cameras.geojson",
                                      "sequences": block}},
                          allow_unicode=True, sort_keys=False, width=120)
    return header + "\n" + body


def check(sequences: list[Sequence], config: Path) -> bool:
    ok = True
    for seq in sequences:
        try:
            gj = json.loads(seq.geojson_path.read_text(encoding="utf-8"))
            features = gj.get("features", [])
            cam = features[0] if features else {}
            props = cam.get("properties", {})
            good = (gj.get("type") == "FeatureCollection" and features
                    and cam.get("geometry", {}).get("coordinates") == [seq.lng, seq.lat])
            ok &= dod(bool(good), f"{rel_to_data(seq.geojson_path)}: {seq.geojson_path.stat().st_size} byte, "
                                  f"{len(features)} feature, đường gần nhất {props.get('road_name')} "
                                  f"({props.get('road_segment_id')})")
        except (OSError, ValueError) as exc:
            ok &= dod(False, f"{seq.geojson_path}: {exc}")
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        sys.path.insert(0, str(BACKEND_DIR))
        from trafficlens.domain.topology import Topology  # the system's own loader (stdlib + yaml only)

        topo = Topology.load(config, 0.0, 600.0)
        geo_ok = all((data_dir() / c["geojson"]).is_file() for c in data["cameras"])
        ok &= dod(len(topo.cameras) == len(sequences) and len(topo.videos) == len(sequences) and geo_ok
                  and all(v.recorded_at for v in topo.videos.values()),
                  f"{config.relative_to(BACKEND_DIR).as_posix()}: yaml.safe_load OK; Topology.load → "
                  f"{len(topo.cameras)} camera, {len(topo.videos)} video có recorded_at, "
                  f"{len(topo.aliases())} alias; geojson trỏ tới file có thật: {geo_ok}")
    except Exception as exc:  # noqa: BLE001 - any failure here is a failed DoD
        ok &= dod(False, f"{config}: {exc.__class__.__name__}: {exc}")
    return ok


def main(argv: list[str] | None = None) -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--radius", type=int, default=60, help="Bán kính tìm đường (mét), như script gốc")
    parser.add_argument("--offline", action="store_true", help="Chỉ dùng cache, không gọi Overpass")
    parser.add_argument("--check", action="store_true", help="Chỉ kiểm tra kết quả đã có")
    args = parser.parse_args(argv)

    sequences = load_sequences()
    out = data_dir() / "osm"
    if not args.check:
        original = load_original("osm_lookup")  # scripts/osm_lookup.py, unchanged
        client = CachingOverpassClient(out / "cache", os.environ.get("DETRAC_OVERPASS_USER_AGENT") or DEFAULT_USER_AGENT,
                                       offline=args.offline, endpoint=os.environ.get("DETRAC_OVERPASS_URL") or None)
        try:
            cameras_csv = out / "detrac_cameras.csv"
            write_cameras_csv(cameras_csv, sequences)
            queries = [original.query(s.lat, s.lng, args.radius) for s in sequences]
            all_cached = all(client.cached(q) is not None for q in queries)
            # The original pauses between cameras to spare the public server; nothing to spare when cached.
            original.main(["--cameras", str(cameras_csv), "--out", str(out), "--radius", str(args.radius),
                           "--pause", "0" if all_cached else "2"], client=client)
            details: dict[str, dict] = {}
            for seq, q in zip(sequences, queries):
                roads = original.roads_near(client, seq.lat, seq.lng, args.radius)  # served by the cache
                centres = {el["id"]: el["center"] for el in client.cached(q).get("elements", []) if "center" in el}
                gj = sequence_geojson(seq, roads, centres, original.ATTRIBUTION)
                write_text_atomic(seq.geojson_path, json.dumps(gj, ensure_ascii=False, indent=2) + "\n")
                cam = gj["features"][0]["properties"]
                details[seq.name] = {"road_name": cam["road_name"], "road_segment_id": cam["road_segment_id"],
                                     "roads": cam["roads"], "weather": parse_annotation(seq.xml_path).weather}
            write_text_atomic(DATASET_CONFIG, dataset_yaml(sequences, details, original.ATTRIBUTION))
            print(f"[ok] Overpass: {client.requests} request, {client.hits} lần đọc cache → {out}")
            print(f"[ok] {DATASET_CONFIG.relative_to(BACKEND_DIR).as_posix()} (TL_DATASET_CONFIG của overlay DETRAC)")
        finally:
            client.close()
    return 0 if check(sequences, DATASET_CONFIG) else 1


if __name__ == "__main__":
    raise SystemExit(main())
