"""Look up the real road name around each camera position with the OpenStreetMap Overpass API.

Input: a CSV with one camera per line (lat/lng picked on openstreetmap.org: right click → "Show address",
or copy from the URL ``#map=19/<lat>/<lng>``)::

    camera_id,name,lat,lng
    CAM-01,Ngã tư Nguyễn Huệ - Lê Lợi,10.77372,106.70325

Output: the YAML block to paste into ``backend/config/dataset.yaml`` (cameras + aliases with the road
names found), and ``cameras.geojson`` to check positions on https://geojson.io.

The public Overpass server is shared: the script sends one request per camera, waits between requests and
identifies itself with a User-Agent. Data © OpenStreetMap contributors, ODbL — keep that attribution.

Usage:
    python scripts/osm_lookup.py --cameras data/cameras.csv --out data/osm
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import httpx

ENDPOINT = "https://overpass-api.de/api/interpreter"
USER_AGENT = "TrafficLens-student-project/1.0 (course project; contact: your-email@example.com)"
ATTRIBUTION = "© OpenStreetMap contributors (ODbL) — https://www.openstreetmap.org/copyright"


def query(lat: float, lng: float, radius: int) -> str:
    return (
        "[out:json][timeout:25];\n"
        f'way(around:{radius},{lat},{lng})["highway"]["name"];\n'
        "out tags center;"
    )


def distance_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def roads_near(client: httpx.Client, lat: float, lng: float, radius: int) -> list[dict]:
    response = client.post(ENDPOINT, data={"data": query(lat, lng, radius)})
    response.raise_for_status()
    roads: dict[str, dict] = {}
    for el in response.json().get("elements", []):
        tags, centre = el.get("tags", {}), el.get("center") or {}
        name = tags.get("name")
        if not name or "lat" not in centre:
            continue
        d = distance_m(lat, lng, centre["lat"], centre["lon"])
        if name not in roads or d < roads[name]["distance_m"]:
            roads[name] = {"name": name, "highway": tags.get("highway", ""), "osm_way_id": el.get("id"),
                           "distance_m": round(d, 1), "name_en": tags.get("name:en", "")}
    return sorted(roads.values(), key=lambda r: r["distance_m"])


def yaml_block(cameras: list[dict]) -> str:
    lines = [f"# Road names: {ATTRIBUTION}", "cameras:"]
    for cam in cameras:
        aliases = [cam["name"], *[r["name"] for r in cam["roads"][:2]]]
        location = cam["roads"][0]["name"] if cam["roads"] else cam["name"]
        q = lambda s: json.dumps(s, ensure_ascii=False)  # noqa: E731 - JSON strings are valid YAML scalars
        lines += [
            f"  - id: {cam['camera_id']}",
            f"    name: {q(cam['name'])}",
            f"    location: {q(location)}",
            f"    lat: {cam['lat']}",
            f"    lng: {cam['lng']}",
            f"    road_name: {q(location)}",
            f"    aliases: [{', '.join(q(a) for a in dict.fromkeys(a for a in aliases if a))}]",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cameras", type=Path, required=True, help="CSV: camera_id,name,lat,lng")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=60, help="Bán kính tìm đường (mét)")
    parser.add_argument("--pause", type=float, default=2.0, help="Nghỉ giữa các request (giây)")
    args = parser.parse_args(argv)

    with args.cameras.open(newline="", encoding="utf-8") as fh:
        cameras = [dict(r) for r in csv.DictReader(fh)]
    own = client is None
    client = client or httpx.Client(timeout=40, headers={"User-Agent": USER_AGENT})
    try:
        for i, cam in enumerate(cameras):
            cam["lat"], cam["lng"] = float(cam["lat"]), float(cam["lng"])
            cam["roads"] = roads_near(client, cam["lat"], cam["lng"], args.radius)
            found = ", ".join(f"{r['name']} ({r['distance_m']:.0f} m)" for r in cam["roads"][:3]) or "không thấy đường có tên"
            print(f"[ok] {cam['camera_id']}: {found}")
            if i < len(cameras) - 1:
                time.sleep(args.pause)
    finally:
        if own:
            client.close()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dataset_cameras.yaml").write_text(yaml_block(cameras), encoding="utf-8")
    geojson = {
        "type": "FeatureCollection",
        "attribution": ATTRIBUTION,
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [c["lng"], c["lat"]]},
             "properties": {"id": c["camera_id"], "name": c["name"], "roads": [r["name"] for r in c["roads"][:3]]}}
            for c in cameras
        ],
    }
    (args.out / "cameras.geojson").write_text(json.dumps(geojson, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] đã ghi {args.out / 'dataset_cameras.yaml'} và {args.out / 'cameras.geojson'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
