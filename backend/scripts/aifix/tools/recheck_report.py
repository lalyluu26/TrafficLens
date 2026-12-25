"""Thử lại đúng các câu trong "Báo cáo lỗi TrafficLens" trên stack đang chạy, qua API mà giao diện dùng.

  cd <repo>; backend/.venv/Scripts/python -X utf8 backend/scripts/aifix/tools/recheck_report.py --label before
  ...                                                                                          --label after --replay

--replay: "Reset và phát lại" every finished Streaming run and "Xử lý lại" every Offline run first. This REPLACES the
index (tracks, thumbnails, vectors) of those runs; a run with a saved result is refused by the API and reported.
--fps N (with --replay): first sets cameras.fps = N (no command of the API changes it), so the simulator sends N frames/s.
Writes backend/data/eval/recheck_<UTC>_<label>/: results.csv, results.json, sheet_<n>.jpg (top results of each query).
The search box and the open trace of the UI are put back at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT_ROOT = ROOT / "backend" / "data" / "eval"
QUERIES = ["xe buýt màu xanh", "xe buýt màu vàng", "xe buýt màu xanh lá", "xe tải", "con người", "người đi bộ", "xe máy",
           "xe đạp", "xe buýt", "ô tô màu đỏ", "ô tô màu trắng"]
BLANK = {"camera": "all", "date": "", "start": "", "end": "", "sort": "relevance", "group": False}
STAGGER = 20.0  # seconds between two cameras: inside the 5–180 s travel window of config/dataset.yaml


class Api:
    def __init__(self, base: str) -> None:
        self.client = httpx.Client(base_url=base.rstrip("/"), timeout=60)

    def state(self) -> dict:
        for attempt in range(5):  # GET only: safe to retry
            try:
                r = self.client.get("/state")
                r.raise_for_status()
                return r.json()
            except httpx.TransportError:
                if attempt == 4:
                    raise
                time.sleep(1)
        raise AssertionError

    def send(self, command: dict) -> None:
        r = self.client.post("/commands", json=command)
        if r.status_code >= 400:
            raise RuntimeError(f"{command['type']}: HTTP {r.status_code} {r.text[:300]}")


def runs_of(state: dict) -> list[tuple[dict, dict, dict]]:
    sources = {s["id"]: s for s in state["sources"]}
    return [(c, r, sources[r["sourceId"]]) for c in state["cameras"] for r in c.get("playlist", []) if r["sourceId"] in sources]


def complete(run: dict, source: dict) -> bool:
    return run["status"] in ("played", "done") and run["indexed"] >= source["duration"]


def set_fps(api: Api, fps: int, container: str) -> None:
    print("fps cũ:", {c["id"]: c["fps"] for c in api.state()["cameras"]}, flush=True)
    sql = f"update cameras set fps = {int(fps)}"
    subprocess.run(["docker", "exec", container, "psql", "-U", "trafficlens", "-d", "trafficlens", "-v", "ON_ERROR_STOP=1", "-c", sql], check=True)
    now = {c["id"]: c["fps"] for c in api.state()["cameras"]}
    if set(now.values()) != {fps}:
        raise SystemExit(f"[LỖI] API vẫn trả về fps {now}")


def replay(api: Api, timeout: float, fps: int = 0, container: str = "") -> None:
    deadline = time.time() + timeout
    while any(r["status"] == "playing" or c["state"] == "playing" for c, r, _ in runs_of(api.state())):
        if time.time() > deadline:  # the API refuses to reset a run that is still being processed
            raise SystemExit("[LỖI] có lượt đang phát chưa xử lý xong")
        time.sleep(3)
    if fps:
        set_fps(api, fps, container)
    began = time.time()
    refused = []
    for cam, run, source in runs_of(api.state()):
        kind = "stream.reset" if run["mode"] == "streaming" else "offline.reprocess"
        try:
            api.send({"type": kind, "cameraId": cam["id"], "runId": run["id"]})
            print(f"{cam['id']} {source['name']}: {kind}", flush=True)
        except RuntimeError as exc:
            refused.append(f"{cam['id']} {source['name']}: {exc}")
    if refused:
        raise SystemExit("[LỖI] API từ chối:\n" + "\n".join(refused))
    started: dict[str, float] = {}
    next_start = 0.0
    last = ""
    while time.time() < deadline:
        state = api.state()
        rows = runs_of(state)
        line = " | ".join(f"{c['id']}:{c['state']} {s['name'][:10]} {r['status']} {r['indexed']}/{s['duration']}" for c, r, s in rows)
        if line != last:
            print(f"{datetime.now(timezone.utc):%H:%M:%S} {line}", flush=True)
            last = line
        if rows and all(complete(r, s) for _, r, s in rows):
            frames = sum((r.get("progress") or {}).get("ai", {}).get("frames") or 0 for _, r, _ in rows)
            print(f"xử lý xong: {frames} khung AI, {time.time() - began:.0f} giây cho {sum(s['duration'] for _, _, s in rows)} giây video", flush=True)
            return
        for cam in state["cameras"]:
            waiting = [r for c, r, _ in rows if c["id"] == cam["id"] and r["mode"] == "streaming" and r["status"] == "waiting"]
            if waiting and cam["state"] in ("ready", "finished", "idle") and time.time() >= next_start \
                    and time.time() - started.get(cam["id"], 0) > 15:
                api.send({"type": "camera.control", "id": cam["id"]})
                started[cam["id"]] = time.time()
                next_start = time.time() + STAGGER
                print(f"{cam['id']}: phát", flush=True)
                break
        time.sleep(3)
    raise SystemExit("[LỖI] hết thời gian chờ xử lý lại")


def search(api: Api, patch: dict) -> tuple[dict, list[dict]]:
    api.send({"type": "search.update", "patch": {**BLANK, **patch}})
    api.send({"type": "search.execute", "history": False})
    state = api.state()
    found = {r["id"]: r for r in state.get("results") or []}  # also holds the tracks of the open trace and saved ones
    return state["search"], [found[i] for i in state["search"].get("snapshotIds") or [] if i in found]


def cell(api: Api, url: str | None, lines: list[str], w: int = 230, h: int = 210) -> np.ndarray:
    out = np.full((h, w, 3), 255, np.uint8)
    if url:
        try:
            r = api.client.get(url)
            image = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR) if r.status_code == 200 else None
        except httpx.HTTPError:
            image = None
        if image is not None:
            k = min((w - 8) / image.shape[1], (h - 48) / image.shape[0])
            image = cv2.resize(image, (max(1, int(image.shape[1] * k)), max(1, int(image.shape[0] * k))), interpolation=cv2.INTER_CUBIC)
            out[4 : 4 + image.shape[0], 4 : 4 + image.shape[1]] = image
    for i, text in enumerate(lines):  # cv2 has no Vietnamese glyphs: ASCII labels only
        cv2.putText(out, text, (4, h - 26 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000/api")
    ap.add_argument("--label", required=True)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--timeout", type=float, default=1500)
    ap.add_argument("--queries", nargs="+", default=[], metavar="CÂU", help="these questions instead of those of the bug report")
    ap.add_argument("--fps", type=int, default=0, choices=range(0, 11), metavar="0-10")
    ap.add_argument("--postgres", default="trafficlens-postgres-1", help="container of the database (--fps)")
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args()
    api = Api(a.api)
    if a.replay:
        replay(api, a.timeout, a.fps, a.postgres)
    elif a.fps:
        ap.error("--fps cần --replay: số ảnh/giây chỉ có tác dụng khi phát lại")
    out = OUT_ROOT / f"recheck_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{a.label}"
    out.mkdir(parents=True)
    state = api.state()
    previous = {k: state["search"].get(k) for k in ("mode", "query", "imageName", "referenceId", *BLANK)}
    old_trace = (state.get("trace") or {}).get("seedId")
    report, strips = {"label": a.label, "fps": {c["id"]: c["fps"] for c in state["cameras"]}, "runs": [
        {"camera": c["id"], "source": s["name"], "mode": r["mode"], "status": r["status"], "indexed": r["indexed"]}
        for c, r, s in runs_of(state)], "queries": []}, []
    rows: list[dict] = []

    def add(name: str, tag: str, results: list[dict], extra: dict) -> None:
        by_type: dict[str, int] = {}
        for r in results:
            by_type[r["vehicleType"]] = by_type.get(r["vehicleType"], 0) + 1
        report["queries"].append({"query": name, "tag": tag, "n": len(results), "by_type": by_type, **extra})
        for rank, r in enumerate(results, 1):
            rows.append({"query": name, "rank": rank, "id": r["id"], "camera": r["cameraId"], "offset_s": r["offset"],
                         "type": r["vehicleType"], "color": r.get("color"), "score": r.get("score"), "title": r.get("title")})
        cells = [cell(api, r.get("thumbnailUrl"), [f"{r['cameraId']} {r['offset']}s {r.get('score') or 0:.2f}",
                                                   f"{r['vehicleType']}/{r.get('color') or '-'}"]) for r in results[: a.top]]
        head = np.full((210, 150, 3), 235, np.uint8)
        for i, text in enumerate((tag, f"n={len(results)}")):
            cv2.putText(head, text, (6, 60 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        cells += [np.full((210, 230, 3), 255, np.uint8)] * (a.top - len(cells))
        strips.append(np.hstack([head, *cells]))
        print(f"{name:32} n={len(results):3d} {by_type}", flush=True)

    try:
        buses: list[dict] = []
        for i, text in enumerate(a.queries or QUERIES, 1):
            doc, results = search(api, {"mode": "text", "query": text, "imageName": "", "referenceId": None})
            parsed = doc.get("parsed") or {}
            add(text, f"Q{i:02d}", results, {"parsed": {"filters": parsed.get("filters"), "semantic": parsed.get("semanticText")}})
            if text == "xe buýt":
                buses = results
        # Lỗi 6 / 13: the yellow bus of CAM-02 at 00:13 of the report (nearest CAM-02 bus otherwise)
        seed = min((b for b in buses if b["cameraId"] == "CAM-02"), key=lambda b: abs(b["offset"] - 13), default=None)
        if seed:
            add("Khung mẫu (xe buýt CAM-02 00:13)", "SEED", [seed], {"seed": seed["id"]})
            _, similar = search(api, {"mode": "image", "query": "", "imageName": "", "referenceId": seed["id"]})
            add("Tìm cảnh tương tự", "SIMILAR", similar, {"seed": seed["id"]})
        traces = []
        for r in ([seed] if seed else []) + [b for b in buses if not seed or b["id"] != seed["id"]]:
            api.send({"type": "trace.start", "resultId": r["id"]})
            t = api.state().get("trace") or {}
            traces.append({"seed": r["id"], "camera": r["cameraId"], "offset": r["offset"], "method": t.get("method"),
                           "steps": [{k: s[k] for k in ("resultId", "cameraId", "offset", "score", "method")} for s in t.get("steps", [])]})
            print(f"truy vết {r['cameraId']} {r['offset']}s: {t.get('method')} {[(s['cameraId'], s['offset'], s['score']) for s in t.get('steps', [])]}")
        report["traces"] = traces
    finally:
        api.send({"type": "trace.clear"})
        if old_trace:
            try:
                api.send({"type": "trace.start", "resultId": old_trace})
            except RuntimeError as exc:
                print(f"không khôi phục được lộ trình cũ: {exc}")
        api.send({"type": "search.update", "patch": previous})
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["query", "rank", "id", "camera", "offset_s", "type", "color", "score", "title"])
        w.writeheader()
        w.writerows(rows)
    for n in range(0, len(strips), 5):
        cv2.imwrite(str(out / f"sheet_{n // 5 + 1}.jpg"), np.vstack(strips[n : n + 5]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
