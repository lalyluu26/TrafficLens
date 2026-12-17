"""Real API runner. Never imports backend workers or starts video analysis."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

from generate_report import generate
from metrics import digest, evaluate

ROOT = Path(__file__).resolve().parent


class Pending(Exception):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason
        super().__init__(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Api:
    def __init__(self, base, timeout):
        self.base, self.timeout = base.rstrip("/"), timeout

    def request(self, path, payload=None, binary=False):
        headers = {"Content-Type": "application/json"}
        if os.getenv("TRAFFICLENS_EVAL_TOKEN"):
            headers["Authorization"] = "Bearer " + os.environ["TRAFFICLENS_EVAL_TOKEN"]
        request = Request(self.base + path, data=json.dumps(payload).encode() if payload is not None else None,
                          headers=headers, method="POST" if payload is not None else "GET")
        with urlopen(request, timeout=self.timeout) as response:
            data = response.read()
        return data if binary else json.loads(data) if data else None


def searchable(state, camera_id):
    durations = {s["id"]: s["duration"] for s in state["sources"]}
    found = []
    for camera in state["cameras"]:
        if camera["id"] != camera_id:
            continue
        for run in camera["playlist"]:
            if run["status"] == "waiting" or run["indexed"] < 1:
                continue
            if run["mode"] == "offline" and not (run["status"] == "played" and run["indexed"] >= durations.get(run["sourceId"], float("inf"))):
                continue
            found.append(run)
    return found


def resolve(case, state, bindings):
    video = case["scope"]["videos"][0]
    configured = bindings.get("videos", {}).get(video["name"], {})
    camera_id = configured.get("camera_id") or video["camera_id"]
    if camera_id != video["camera_id"]:
        raise Pending("NEEDS_MANUAL_VERIFICATION", "Camera mapping khác camera đã chú giải.")
    sources = [s for s in state["sources"] if s["name"] == video["name"] and (not configured.get("source_id") or s["id"] == configured["source_id"])]
    if not sources:
        raise Pending("MISSING_DATA", f"Chưa có nguồn {video['name']} trên API.")
    if len(sources) != 1:
        raise Pending("NEEDS_MANUAL_VERIFICATION", "Tên video trùng; cần source_id trong bindings.")
    source = sources[0]
    runs = [r for r in searchable(state, camera_id) if r["sourceId"] == source["id"] and r["mode"] == "offline" and (not configured.get("run_id") or r["id"] == configured["run_id"])]
    if not runs:
        raise Pending("MISSING_DATA", "Video chưa có Offline run hoàn tất và indexed đủ duration. Không tự chạy phân tích.")
    if len(runs) != 1:
        raise Pending("NEEDS_MANUAL_VERIFICATION", "Có nhiều run nguồn; cần run_id rõ ràng.")
    database = runs[0].get("database")
    if not isinstance(database, dict) or not isinstance(database.get("saved"), (int, float)) or database["saved"] <= 0:
        raise Pending("MISSING_DATA", "Chưa có xác nhận metadata track đã lưu cho run (database.saved > 0). Không coi kết quả rỗng là FAIL khi thiếu dữ liệu tra cứu.")
    if any(database.get(key) for key in ("error", "failed", "pending", "aggregating")) or any(stage.get("error") for stage in runs[0].get("progress", {}).values() if isinstance(stage, dict)):
        raise Pending("MISSING_DATA", "Run còn dữ liệu chờ lưu/đang tổng hợp hoặc lỗi giai đoạn xử lý.")
    # No source/run filter exists on SearchPatch. Enforce isolation BEFORE querying.
    if {r["id"] for r in searchable(state, camera_id)} != {runs[0]["id"]}:
        raise Pending("NEEDS_MANUAL_VERIFICATION", "API không lọc source/run: camera còn run tra cứu ngoài phạm vi. Dùng môi trường cô lập; không lọc hậu kỳ kết quả.")
    return source, runs[0], camera_id


def time_patch(case, run):
    if not case["filters"].get("time_window"):
        return {}
    if not run.get("startAt"):
        raise Pending("MISSING_DATA", "Thiếu startAt để quy đổi thời gian sự kiện.")
    origin = datetime.fromisoformat(run["startAt"].replace("Z", "+00:00"))
    if origin.tzinfo is None:
        raise Pending("NEEDS_MANUAL_VERIFICATION", "startAt phải có múi giờ.")
    local = origin.astimezone(timezone(timedelta(hours=7)))
    end = local + timedelta(seconds=19)
    if local.date() != end.date():
        raise Pending("NEEDS_MANUAL_VERIFICATION", "Clip qua nửa đêm; UI chỉ hỗ trợ một ngày.")
    return {"date": local.strftime("%Y-%m-%d"), "start": local.strftime("%H:%M"), "end": end.strftime("%H:%M")}


def new_record_dir(folder):
    for number in range(1, 1_000_000):
        run_id = f"run_{number:06d}"
        directory = folder / "results" / run_id
        if (folder / "results" / f"{run_id}.json").exists():
            continue
        try:
            directory.mkdir()
            return run_id, directory
        except FileExistsError:
            continue
    raise RuntimeError("Không còn số lần chạy khả dụng.")


def execute_case(case, api, bindings, batch_id, suite_hash, media_cache, selected_ids):
    folder = ROOT / case["id"]
    truth = load(folder / "ground_truth.json")
    run_id, assets = new_record_dir(folder)
    record = {"test_id": case["id"], "split": case["split"], "group": case["group"],
              "run_id": run_id, "batch_id": batch_id, "suite_sha256": suite_hash,
              "selected_test_ids": selected_ids,
              "case_sha256": digest(case), "truth_sha256": digest(truth),
              "created_at": datetime.now(timezone.utc).isoformat(), "api_base": api.base,
              "status": "ERROR", "metrics": {}, "search_completed": False, "response_ms": None,
              "requests": [], "results": []}
    try:
        state = api.request("/state")
        source, run, camera_id = resolve(case, state, bindings)
        record["scope"] = {"source_id": source["id"], "source_name": source["name"], "run_id": run["id"], "camera_id": camera_id}
        manifest = next(v for v in load(ROOT / "data/manifest.json") if v["name"] == source["name"])
        original = ROOT / manifest["path"]
        if not original.is_file() or hashlib.sha256(original.read_bytes()).hexdigest() != manifest["sha256"]:
            raise Pending("MISSING_DATA", "Video minh chứng cục bộ thiếu hoặc SHA-256 đã thay đổi.")
        cache_key = (api.base, source["id"])
        if cache_key not in media_cache:
            media_cache[cache_key] = hashlib.sha256(api.request("/media/videos/" + quote(source["id"], safe=""), binary=True)).hexdigest()
        record["api_media_sha256"] = media_cache[cache_key]
        if media_cache[cache_key] != manifest["sha256"]:
            raise Pending("MISSING_DATA", "Media API khác video đã xây Ground Truth.")
        patch = {"mode": case["input"]["mode"], "query": case["input"].get("query", ""), "camera": camera_id,
                 "date": "", "start": "", "end": "", "sort": "relevance", "group": False,
                 "imageName": "", "referenceId": None, "executed": False, "snapshotIds": [], "page": 1}
        patch.update(time_patch(case, run))
        command = {"type": "search.execute", "history": False}
        if case["group"] == "image_upload":
            image_path = folder / case["input"]["image"]
            image_bytes = image_path.read_bytes()
            patch["imageName"] = image_path.name
            command["imageB64"] = base64.b64encode(image_bytes).decode("ascii")
            record["input_image_sha256"] = hashlib.sha256(image_bytes).hexdigest()
        elif case["group"] == "similarity":
            reference = bindings.get("references", {}).get(case["input"]["reference_object_id"], {})
            if not reference.get("verified") or not reference.get("reviewer") or not reference.get("evidence"):
                raise Pending("NEEDS_MANUAL_VERIFICATION", "Chưa gắn referenceId với đối tượng gốc bằng ảnh/video và mốc thời gian.")
            result = next((r for r in state.get("results", []) if r["id"] == reference.get("result_id")), None)
            seed = case["input"]["reference_observation"]
            if not result or result.get("sourceId") != source["id"] or result.get("playlistId") != run["id"] or result.get("cameraId") != camera_id or not seed["appearance_seconds"][0] - 1 <= result.get("offset", -999) <= seed["appearance_seconds"][1] + 1:
                raise Pending("NEEDS_MANUAL_VERIFICATION", "Tham chiếu phải có trong state.results (ví dụ mục đã lưu), đúng nguồn/run/camera/thời gian.")
            thumbnail = api.request("/media/thumbnails/" + quote(result["id"], safe=""), binary=True)
            if hashlib.sha256(thumbnail).hexdigest() != reference.get("thumbnail_sha256"):
                raise Pending("NEEDS_MANUAL_VERIFICATION", "Ảnh tham chiếu không khớp ảnh được người duyệt xác minh.")
            (assets / "reference.jpg").write_bytes(thumbnail)
            record["reference_binding"] = reference
            patch["referenceId"] = result["id"]
            patch["imageName"] = "reference.jpg"
        health = api.request("/health")
        record["health"] = health
        if any(health.get("checks", {}).get(key) != "ok" for key in ("database", "vector_db", "object_store", "ai_service")):
            raise Pending("MISSING_DATA", "Dịch vụ tra cứu chưa sẵn sàng đầy đủ.")
        record["preflight_state"] = state
        update = {"type": "search.update", "patch": patch}
        record["requests"] = [update, {k: v for k, v in command.items() if k != "imageB64"}]
        api.request("/commands", update)
        started = time.perf_counter()
        api.request("/commands", command)
        state = api.request("/state")
        record["response_ms"] = (time.perf_counter() - started) * 1000
        record["postflight_state"] = state
        source_after, run_after, _ = resolve(case, state, bindings)
        if source_after["id"] != source["id"] or run_after != run:
            raise Pending("NEEDS_MANUAL_VERIFICATION", "Phạm vi/run thay đổi trong lúc tìm kiếm.")
        search = state["search"]
        if not search.get("executed") or any(search.get(k) != v for k, v in patch.items() if k not in ("executed", "snapshotIds")):
            raise Pending("NEEDS_MANUAL_VERIFICATION", "Trạng thái tìm kiếm bị phiên khác thay đổi.")
        snapshot = search.get("snapshotIds", [])
        lookup = {r["id"]: r for r in state.get("results", [])}
        if len(set(snapshot)) != len(snapshot) or any(key not in lookup for key in snapshot):
            raise Pending("NEEDS_MANUAL_VERIFICATION", "Snapshot trùng ID hoặc thiếu DTO; không được dùng toàn bộ state.results vì có saved/reference.")
        record["results"] = [{**lookup[key], "sourceName": source["name"]} for key in snapshot]
        if any(r.get("sourceId") != source["id"] or r.get("playlistId") != run["id"] or r.get("cameraId") != camera_id for r in record["results"]):
            raise Pending("NEEDS_MANUAL_VERIFICATION", "Kết quả ngoài phạm vi; không lọc bỏ để che sai lệch.")
        parsed = search.get("parsed") or {}
        if parsed.get("intent", "search") != "search":
            raise Pending("NEEDS_MANUAL_VERIFICATION", "API hiểu thành thống kê/truy vết; không chấm bằng metric tra cứu.")
        record["search_completed"] = True
        for rank, result in enumerate(record["results"], 1):
            if not result.get("thumbnailUrl"):
                continue
            try:
                data = api.request("/media/thumbnails/" + quote(result["id"], safe=""), binary=True)
                (assets / f"rank_{rank:03d}.jpg").write_bytes(data)
            except (OSError, HTTPError) as exc:
                record.setdefault("evidence_errors", []).append({"rank": rank, "error": str(exc)})
        status, metrics, reason = evaluate(case, truth, record["results"])
        record.update(status=status, metrics=metrics, reason=reason)
        if record["results"]:
            template = {"status": "NEEDS_MANUAL_VERIFICATION", "reviewer": "", "results_sha256": digest(record["results"]),
                        "truth_sha256": digest(truth), "entries": [
                            {"rank": rank, "object_id": "UNREVIEWED", "evidence": f"{run_id}/rank_{rank:03d}.jpg", "reason": "", "duplicate_key": None}
                            for rank in range(1, len(record["results"]) + 1)]}
            (assets / "judgments.template.json").write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Pending as exc:
        record.update(status=exc.status, reason=exc.reason, metrics={})
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:4000]
        record.update(status="MISSING_DATA" if exc.code in (404, 503) else "ERROR", reason=f"HTTP {exc.code}: {detail}")
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        record.update(status="ERROR", reason=f"{type(exc).__name__}: {exc}")
    with (folder / "results" / f"{run_id}.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return record


def review(case, previous_path, judgment_path, suite_hash):
    previous, judgment = load(previous_path), load(judgment_path)
    if previous["test_id"] != case["id"] or not previous.get("search_completed"):
        raise ValueError("Lần chạy không thuộc test hoặc chưa hoàn tất tìm kiếm.")
    if previous["case_sha256"] != digest(case):
        raise ValueError("Test case đã đổi; cần chạy lại trước khi chấm.")
    for entry in judgment.get("entries", []):
        if not entry.get("evidence") or not (previous_path.parent / entry["evidence"]).is_file():
            raise ValueError("Ảnh minh chứng đối chiếu phải tồn tại, đường dẫn tính từ results/.")
    truth = load(ROOT / case["id"] / "ground_truth.json")
    run_id, assets = new_record_dir(ROOT / case["id"])
    record = dict(previous)
    status, metrics, reason = evaluate(case, truth, previous["results"], judgment)
    record.update(run_id=run_id, batch_id="review_" + uuid4().hex, suite_sha256=suite_hash,
                  truth_sha256=digest(truth), status=status, metrics=metrics, reason=reason,
                  reviewed_from=previous_path.relative_to(ROOT).as_posix(),
                  selected_test_ids=[case["id"]],
                  created_at=datetime.now(timezone.utc).isoformat(), judgment=judgment)
    (assets / "judgments.json").write_text(json.dumps(judgment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (assets.parent / f"{run_id}.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--all", action="store_true")
    choose.add_argument("--split", choices=("baseline", "extended"))
    choose.add_argument("--test", nargs="+", help="Ví dụ test_01 test_11")
    parser.add_argument("--api-base", default="http://localhost:8000/api")
    parser.add_argument("--baseline-api")
    parser.add_argument("--extended-api")
    parser.add_argument("--bindings", type=Path, default=ROOT / "bindings.example.json")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--isolated-server", action="store_true", help="Môi trường eval không có người dùng/worker thay đổi trạng thái")
    parser.add_argument("--review-run", type=Path)
    parser.add_argument("--judgments", type=Path)
    args = parser.parse_args()
    cases = [load(path) for path in sorted(ROOT.glob("test_*/test_case.json"))]
    if args.test and set(args.test) - {c["id"] for c in cases}:
        parser.error("Test ID không tồn tại")
    if bool(args.review_run) != bool(args.judgments):
        parser.error("--review-run và --judgments phải đi cùng nhau")
    if args.review_run and (not args.test or len(args.test) != 1):
        parser.error("Chấm lại yêu cầu --test đúng một ID")
    if not args.review_run and not args.isolated_server:
        parser.error("API dùng trạng thái tìm kiếm chung; chỉ chạy trên môi trường eval cô lập với --isolated-server")
    selected = [c for c in cases if (not args.split or c["split"] == args.split) and (not args.test or c["id"] in args.test)]
    artifacts = [ROOT / "data/manifest.json", ROOT / "metrics.py", ROOT / "run_eval.py"]
    artifacts += sorted(ROOT.glob("test_*/evidence/*"))
    suite_hash = digest({"definitions": [{"case": c, "truth": load(ROOT / c["id"] / "ground_truth.json")} for c in cases],
                         "artifacts": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts if p.is_file()}})
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:12]
    bindings = load(args.bindings)
    cache = {}
    records = []
    try:
        for case in selected:
            if args.review_run:
                record = review(case, args.review_run.resolve(), args.judgments.resolve(), suite_hash)
            else:
                base = (args.baseline_api if case["split"] == "baseline" else args.extended_api) or args.api_base
                record = execute_case(case, Api(base, args.timeout), bindings, batch, suite_hash, cache, [c["id"] for c in selected])
            records.append(record)
            print(f"{case['id']}: {record['status']} — {record['reason']}")
    finally:
        generate()
    raise SystemExit(1 if any(r["status"] in ("FAIL", "ERROR") for r in records) else 2 if any(r["status"] not in ("PASS",) for r in records) else 0)


if __name__ == "__main__":
    main()
