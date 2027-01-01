"""TrafficLens local annotation server. No model imports here."""
import argparse
import hashlib
import io
import json
import threading
import zipfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from common import DATA, ROOT, FPS, write_json, iou
from labels import OPTIONS, validate
from storage import PEOPLE, Store


def create_app(folder=DATA, db=ROOT / "work/labels.sqlite"):
    store = Store(folder, db)
    lock = threading.RLock()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("sec-fetch-site") == "cross-site":
            return Response(status_code=403)
        if request.method == "POST" and request.headers.get("X-Batch") != store.batch_id:
            return JSONResponse({"detail": "Lô đã thay đổi, hãy tải lại trang"}, status_code=409)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/api/state")
    def state(who: str):
        if who not in PEOPLE:
            raise ValueError("Chọn A hoặc B")
        with lock:
            rows = store.read()
            videos = store.statistics(rows)
            for v in videos:
                for p in PEOPLE:
                    del v[p+"_motos"]
            notes = folder / "review_notes.json"
            provenance = json.loads(notes.read_bytes()).get("provenance", "") if notes.exists() else ""
            return dict(batch=store.batch_id, videos=videos, ready=store.ready(rows), review_provenance=provenance,
                        locked=bool(rows["final"]), options=OPTIONS,
                        samples=[dict(sample_id=k, video_id=s["video_id"],
                                      status=rows[who].get(k, {}).get("status", "pending"))
                                 for k, s in store.samples.items()])

    @app.get("/api/sample/{sid}")
    def sample(sid: str, who: str):
        if sid not in store.samples or who not in PEOPLE:
            raise ValueError("Sai mã mẫu hoặc người gán nhãn")
        s = store.samples[sid]
        saved = store.read()[who].get(sid)
        values = saved or store.initial(s)
        result = {**{k: v for k, v in s.items() if k not in ("initial", "track_id")}, "values": values}
        notes = folder / "review_notes.json"
        if notes.exists():
            metadata = json.loads(notes.read_bytes())
            entry = metadata.get("samples", {}).get(sid, {})
            result["review_note"] = entry.get("by_annotator", {}).get(who, {}).get("note", entry.get("note", ""))
            result["review_provenance"] = metadata.get("provenance", "")
        return result

    @app.get("/frame/{video}/{number}")
    def frame(video: str, number: int):
        if video not in store.videos or not 1 <= number <= store.videos[video]["frames"]:
            raise ValueError("Không có khung hình này")
        return FileResponse(folder / "images" / video / f"img{number:05}.jpg",
                            headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/save/{sid}")
    def save(sid: str, who: str, row: dict):
        with lock:
            store.save(who, {sid: row})
        return {"ok": True}

    @app.post("/api/add")
    def add(video: str, number: int, row: dict):
        with lock, store.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            if con.execute("SELECT 1 FROM labels WHERE batch=?", (store.batch_id,)).fetchone():
                raise ValueError("Chỉ thêm mẫu trước khi chia lô và bắt đầu gán nhãn")
            if video not in store.videos or not 1 <= number <= store.videos[video]["frames"]:
                raise ValueError("Sai khung hình")
            box = validate(dict(status="review", bbox=row.get("bbox")), store.videos[video])["bbox"]
            if not box:
                raise ValueError("Vẽ khung mới trước")
            for s in store.samples.values():
                if s["video_id"] == video and any(
                        abs(v["frame_id"]-number) <= 5 and iou(box, v["bbox"]) > .5 for v in s["views"]):
                    raise ValueError("Khung trùng với mẫu đã có")
            path = folder / "batch.json"
            batch = json.loads(path.read_bytes())
            sid = hashlib.sha256(f"{video}/{number}/{box}".encode()).hexdigest()[:16]
            view = dict(frame_id=number, bbox=box)
            batch["samples"].append(dict(sample_id=sid, track_id="manual-"+sid, video_id=video,
                                         **view, timestamp=round((number-1)/store.videos[video].get("fps", FPS), 3),
                                         views=[view], initial={}, draftLabels=bool(store.videos[video].get("draftLabels"))))
            next(v for v in batch["videos"] if v["video_id"] == video)["samples"] += 1
            write_json(path, batch)
            store.reload()
            return {"sample_id": sid}

    @app.get("/api/compare")
    def compare():
        return dict(items=store.comparisons(store.read()), metrics=store.report())

    @app.post("/api/import")
    async def upload(who: str, request: Request):
        content = await request.body()
        if len(content) > 10_000_000:
            raise ValueError("CSV quá lớn")
        with lock:
            return {"count": store.import_csv(who, content)}

    @app.get("/api/csv")
    def personal(who: str, reviewed: bool = False):
        payload = store.personal(who, store.read(), reviewed=reviewed)
        prefix = "reviewed" if reviewed else "annotations"
        return Response(payload, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{prefix}_{who}.csv"'})

    @app.get("/api/export")
    def export():
        if not store.ready(store.read()):
            raise ValueError("Chưa hoàn tất cả hai lượt")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in store.exports().items():
                archive.writestr(name, data)
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="TrafficLens.zip"'})

    app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--db", type=Path, default=ROOT / "work/labels.sqlite")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not (args.data / "batch.json").exists():
        parser.error("Thiếu data/batch.json. Sao chép gói mẫu hoặc chạy prepare.py theo README.")
    uvicorn.run(create_app(args.data, args.db), host="127.0.0.1", port=args.port)
