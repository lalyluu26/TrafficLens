"""Manual ("test tay") check of a running TrafficLens stack through the same API the web UI uses.

Runs a fixed set of searches (vehicle types incl. bicycle / motorcycle / pedestrian, colours, motion, camera, count,
free-text semantic, Vietnamese without diacritics, English) plus "tìm xe giống" (mode=image + referenceId), downloads
the thumbnails of the top results, and samples frames of every source video so a person can check each answer by eye.
No ground truth is assumed: the report lists what the system answered and leaves a "đúng?" column to fill in.

Read-only except the single-user search state, which is put back at the end (search history is not written).

Usage:
  backend/.venv/Scripts/python -X utf8 backend/scripts/eval/manual_check.py [--api http://localhost:8000/api]
      [--top 6] [--frame-every 3] [--label main-stack]
Writes backend/data/eval/manual_check_<UTC>_<label>/ : report.md, results.csv, results.json, thumbs/, frames/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "backend" / "data" / "eval"

# (id, query, what it exercises)
QUERIES = [
    ("Q01", "xe đạp", "loại: xe đạp"),
    ("Q02", "xe máy", "loại: xe máy"),
    ("Q03", "người đi bộ", "người"),
    ("Q04", "xe buýt", "loại: xe buýt"),
    ("Q05", "xe tải", "loại: xe tải"),
    ("Q06", "ô tô màu trắng", "loại + màu"),
    ("Q07", "xe màu đỏ", "màu"),
    ("Q08", "xe buýt màu vàng", "loại + màu"),
    ("Q09", "xe đang dừng", "chuyển động: dừng"),
    ("Q10", "xe tải ở Đường C", "loại + camera (tên vị trí)"),
    ("Q11", "ô tô ở CAM-02", "loại + camera (mã)"),
    ("Q12", "có bao nhiêu xe buýt", "intent đếm"),
    ("Q13", "xe buyt mau vang", "không dấu"),
    ("Q14", "yellow bus", "tiếng Anh"),
    ("Q15", "white car", "tiếng Anh"),
    ("Q16", "chiếc xe buýt lớn chở khách trên đại lộ", "mô tả tự do (CLIP)"),
    ("Q17", "a red car driving on a city street", "mô tả tự do tiếng Anh (CLIP)"),
    ("Q18", "người đi xe máy chở hàng", "mô tả tự do: xe máy"),
    ("Q19", "xe cứu thương", "lớp không có trong mô hình"),
]
BLANK = {"camera": "all", "date": "", "start": "", "end": "", "sort": "relevance", "group": False}


def execute(client: httpx.Client, patch: dict) -> dict:
    client.post("/commands", json={"type": "search.update", "patch": {**BLANK, **patch}}).raise_for_status()
    started = time.perf_counter()
    client.post("/commands", json={"type": "search.execute", "history": False}).raise_for_status()
    client_ms = round((time.perf_counter() - started) * 1000)
    state = client.get("/state").json()
    search = state["search"]
    return {"parsed": search.get("parsed"), "stats": search.get("stats"), "server_ms": search.get("latencyMs"),
            "client_ms": client_ms, "results": state.get("results") or []}


def save_thumb(client: httpx.Client, url: str, path: Path) -> str | None:
    try:
        r = client.get(url)
        if r.status_code == 200 and r.content:
            path.write_bytes(r.content)
            return path.name
    except httpx.HTTPError:
        pass
    return None


def sample_frames(client: httpx.Client, sources: list[dict], out: Path, every: float) -> list[dict]:
    import cv2  # only needed for this step

    rows = []
    for source in sources:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.mp4"
            r = client.get(f"/media/videos/{source['id']}", timeout=120)
            if r.status_code not in (200, 206):
                rows.append({"source": source["name"], "error": f"HTTP {r.status_code}"})
                continue
            video.write_bytes(r.content)
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            t = 0.0
            while t * fps < count:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, frame = cap.read()
                if not ok:
                    break
                name = f"{Path(source['name']).stem}_t{int(t):03d}s.jpg"
                cv2.imwrite(str(out / name), frame)
                rows.append({"source": source["name"], "t": t, "file": name, "size": f"{frame.shape[1]}x{frame.shape[0]}"})
                t += every
            cap.release()
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000/api")
    ap.add_argument("--top", type=int, default=6, help="thumbnails saved per query")
    ap.add_argument("--frame-every", type=float, default=3.0, help="seconds between sampled video frames (0 = none)")
    ap.add_argument("--label", default="stack")
    args = ap.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = OUT_ROOT / f"manual_check_{stamp}_{args.label}"
    (out / "thumbs").mkdir(parents=True)
    (out / "frames").mkdir()

    with httpx.Client(base_url=args.api.rstrip("/"), timeout=60) as client:
        state = client.get("/state").json()
        previous = {k: state["search"].get(k) for k in ("mode", "query", "imageName", "referenceId")}
        sources = state["sources"]
        cameras = [{"id": c["id"], "name": c.get("name"), "fps": c.get("fps"),
                    "runs": [{"mode": r["mode"], "status": r["status"], "indexed": r.get("indexed"),
                              "source": next((s["name"] for s in sources if s["id"] == r["sourceId"]), r["sourceId"])}
                             for r in c.get("playlist", [])]} for c in state["cameras"]]
        report = {"api": args.api, "utc": stamp, "cameras": cameras,
                  "sources": [{"id": s["id"], "name": s["name"], "duration": s.get("duration")} for s in sources],
                  "queries": []}
        try:
            for qid, text, purpose in QUERIES:
                res = execute(client, {"mode": "text", "query": text, "imageName": "", "referenceId": None})
                report["queries"].append({"id": qid, "query": text, "purpose": purpose, **res})
            # "tìm xe giống": reference = top hit of a bus query and of a white-car query
            for qid, from_q in (("S01", "Q08"), ("S02", "Q06")):
                base = next(q for q in report["queries"] if q["id"] == from_q)
                if not base["results"]:
                    continue
                ref = base["results"][0]
                res = execute(client, {"mode": "image", "query": "", "imageName": "", "referenceId": ref["id"]})
                report["queries"].append({"id": qid, "query": f"tìm xe giống {ref['id']} ({ref.get('title')})",
                                          "purpose": "tìm xe giống (Re-ID, mode=image + referenceId)",
                                          "reference": ref["id"], **res})
        finally:
            client.post("/commands", json={"type": "search.update", "patch": previous})

        rows = []
        for q in report["queries"]:
            for rank, r in enumerate(q["results"], 1):
                thumb = save_thumb(client, r["thumbnailUrl"], out / "thumbs" / f"{q['id']}_{rank:02d}.jpg") \
                    if rank <= args.top and r.get("thumbnailUrl") else None
                rows.append({"query_id": q["id"], "query": q["query"], "rank": rank, "id": r["id"],
                             "camera": r.get("cameraId"), "type": r.get("vehicleType"), "color": r.get("color"),
                             "motion": r.get("motion"), "title": r.get("title"), "score": r.get("score"),
                             "confidence": r.get("confidence"), "offset_s": r.get("offset"),
                             "global_id": r.get("globalId"), "thumb": thumb})
        report["frames"] = sample_frames(client, sources, out / "frames", args.frame_every) if args.frame_every > 0 else []

    for q in report["queries"]:  # keep results.json small: full rows live in results.csv
        q["n_results"] = len(q.pop("results"))
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["query_id"])
        w.writeheader()
        w.writerows(rows)

    md = [f"# Kiểm tra tay TrafficLens — {stamp}", "",
          f"API `{args.api}`. Lệnh: `backend/.venv/Scripts/python -X utf8 backend/scripts/eval/manual_check.py "
          f"--label {args.label}`. Cột **đúng?** để người kiểm tra điền sau khi xem ảnh.", "",
          "## Dữ liệu trong stack", "", "| Camera | Tên | fps | Lượt (nguồn, chế độ, trạng thái, đã index s) |", "|---|---|---|---|"]
    for c in cameras:
        md.append(f"| {c['id']} | {c['name']} | {c['fps']} | " +
                  "; ".join(f"{r['source']} {r['mode']} {r['status']} {r['indexed']}" for r in c["runs"]) + " |")
    md += ["", "## Câu tra cứu", "", "| # | Câu | Kiểm tra gì | Parser hiểu | Số KQ | Theo loại | ms (server) |", "|---|---|---|---|---|---|---|"]
    for q in report["queries"]:
        p = q.get("parsed") or {}
        f = p.get("filters") or {}
        understood = ", ".join(x for x in [
            f"intent={p.get('intent')}" if p.get("intent") else "",
            f"loại={f.get('vehicleType')}" if f.get("vehicleType") else "",
            f"màu={f.get('color')}" if f.get("color") else "",
            f"camera={f.get('cameras')}" if f.get("cameras") else "",
            f"motion={f.get('motion')}" if f.get("motion") else "",
            f"ngữ nghĩa=\"{p.get('semanticText')}\"" if p.get("semanticText") else ""] if x)
        md.append(f"| {q['id']} | {q['query']} | {q['purpose']} | {understood or '—'} | {q['n_results']} | "
                  f"{(q.get('stats') or {}).get('byVehicleType', {})} | {q.get('server_ms')} |")
    md += ["", "## Kết quả đầu của từng câu", ""]
    for q in report["queries"]:
        sub = [r for r in rows if r["query_id"] == q["id"] and r["thumb"]]
        md += [f"### {q['id']} — {q['query']} ({q['n_results']} kết quả)", ""]
        if not sub:
            md += ["Không có kết quả.", ""]
            continue
        md += ["| Hạng | Ảnh | Camera | Loại / màu / chuyển động | Điểm | đúng? |", "|---|---|---|---|---|---|"]
        md += [f"| {r['rank']} | ![](thumbs/{r['thumb']}) | {r['camera']} | {r['type']} / {r['color']} / {r['motion']} | "
               f"{r['score']} | |" for r in sub]
        md.append("")
    if report["frames"]:
        md += ["## Khung trích từ video gốc (để đối chiếu)", ""]
        md += [f"- `{r['source']}` t={r['t']:.0f}s: ![](frames/{r['file']})" if "file" in r else f"- `{r['source']}`: {r['error']}"
               for r in report["frames"]]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
