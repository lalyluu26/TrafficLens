"""Package the frozen 467/109 release; verify it using only Python's standard library."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[3]
RUN = Path("performance_logs/segmented-colors-467-test109")
SHIRT = Path("performance_logs/neutral-shirt-467-test109/shirt-only")
OLD = Path("performance_logs/attributes-final-20270101")
MISSING = ("", "unknown", "no_helmet", None)
DEFAULT = ROOT / "datasets/attributes-467-109"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return stream_sha(stream)


def stream_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def repo_file(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"Missing or invalid source: {value}")
    return path


def scores(test, predictions):
    details = []
    for row in test:
        prediction = predictions.get(row["sample_id"], {})
        for key in ("vehicle_type", "direction", "color", "riders", "shirt_color", "helmet_color"):
            for slot in (range(1, 7) if key in ("shirt_color", "helmet_color") else [0]):
                field = key + (f"_{slot}" if slot > 1 else "")
                truth = row.get(field)
                if truth in MISSING:
                    continue
                guess = prediction.get(field) or ("unknown" if prediction else "missed")
                details.append(dict(attribute=key, person=slot, actual=truth, prediction=guess,
                                    correct=truth == guess, covered=guess not in ("unknown", "missed")))

    def metric(rows):
        n = len(rows)
        correct, covered = sum(r["correct"] for r in rows), sum(r["covered"] for r in rows)
        return dict(valid=n, correct=correct, predicted=covered, accuracy=correct/n if n else None,
                    coverage=covered/n if n else None, accuracy_covered=correct/covered if covered else None)

    result = {}
    for key in ("vehicle_type", "direction", "color", "riders", "shirt_color", "helmet_color"):
        selected = [r for r in details if r["attribute"] == key]
        result[key] = metric(selected)
        if key in ("shirt_color", "helmet_color"):
            for slot in (1, 2):
                result[f"{key}_{slot}"] = metric([r for r in selected if r["person"] == slot])
        if key == "color":
            result["color_white_silver"] = metric([
                dict(r, correct=r["correct"] or {r["actual"], r["prediction"]} == {"white", "silver"})
                for r in selected])
    return result


def copy_file(out, source, target):
    destination = out / target
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo_file(source), destination)


def archive(out, name, sources, compression):
    entries = []
    sources = sorted(set(sources))
    print(f"Writing {name}: {len(sources)} files", flush=True)
    with zipfile.ZipFile(out/name, "x", compression=compression, allowZip64=True) as bundle:
        for index, source in enumerate(sources):
            path = repo_file(source)
            relative = path.relative_to(ROOT).as_posix()
            bundle.write(path, relative)
            entries.append(dict(path=relative, bytes=path.stat().st_size, sha256=sha(path)))
            if index and index % 1000 == 0:
                print(f"  {index}/{len(sources)}", flush=True)
    return entries


def package(out):
    if out.exists():
        raise ValueError(f"Output already exists; choose a new folder: {out}")
    train, test, split = [read(ROOT/RUN/name) for name in ("train.json", "test.json", "split.json")]
    assert len(train) == 467 and len(test) == 109
    assert len({r["sample_id"] for r in train+test}) == 576
    assert not {r["video_id"] for r in train} & {r["video_id"] for r in test}
    for folder in (RUN, SHIRT):
        audit = read(ROOT/folder/"verification.json")
        assert audit["passed"]
        assert all(sha(repo_file(folder/name)) == digest for name, digest in audit["hashes"].items())
        assert scores(test, read(ROOT/folder/"predictions.json")) == read(ROOT/folder/"report.json")
    assert all(sha(ROOT/RUN/name) == sha(ROOT/SHIRT/name) for name in ("train.json", "test.json", "split.json"))

    groups = {r["sample_id"]: s for s, rows in (("train", train), ("test", test)) for r in rows}
    segments = [json.loads(line) for line in (ROOT/RUN/"segments.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(segments) == 5026 and len({r["path"] for r in segments}) == 3435
    assert {r["sid"] for r in segments} <= groups.keys()
    references, video_sources, support = {}, {}, set()
    for name, images in ((Path("performance_logs/new-training-clips/scan"), None),
                         (Path("performance_logs/new-video-e891d3ba/scan"), None),
                         (OLD/"matching-diagnosis", Path("tools/annotation/data/images"))):
        batch_path = name/("reference-batch.json" if images else "batch.json")
        batch = read(repo_file(batch_path))
        support.add(batch_path.as_posix())
        for sample in batch["samples"]:
            if sample["sample_id"] in groups:
                references[sample["sample_id"]] = (sample, images or name/"images", batch_path)
        for video in batch["videos"]:
            video_sources[video["video_id"]] = dict(video, metadata_source=batch_path.as_posix())
    assert groups.keys() <= references.keys()

    observations = []
    for row in segments:
        observations.append(dict(sample_id=row["sid"], split=groups[row["sid"]], role="model_observation",
                                 frame=row["frame"], bbox=json.dumps(row["box"], separators=(",", ":")),
                                 image=row["path"], geometry_source=(RUN/"segments.jsonl").as_posix()))
    # Reference images retain all test examples, including the nine without a predicted track.
    for row in train+test:
        sid = row["sample_id"]
        sample, images, batch_path = references[sid]
        frame = int(row.get("frame_id") or sample["frame_id"])
        box = row.get("bbox") or sample["bbox"]
        if isinstance(box, str):
            box = json.loads(box)
        observations.append(dict(sample_id=sid, split=groups[sid], role="label_reference",
                                 frame=frame, bbox=json.dumps(box, separators=(",", ":")),
                                 image=(images/row["video_id"]/f"img{frame:05d}.jpg").as_posix(),
                                 geometry_source=batch_path.as_posix()))
    paths = {r["image"] for r in observations}
    for path in paths:
        repo_file(path)

    # Explicit experiment allowlist: no SQLite, environments, credentials, browser caches or prior ZIPs.
    for folder in ("reviewed-attributes-283", "reviewed-attributes-283-test109", "reviewed-attributes-v2",
                   "reviewed-colors-283-test109", "ua-cars-467-test109", "segmented-colors-467-test109",
                   "neutral-shirt-467-test109"):
        for path in (ROOT/"performance_logs"/folder).rglob("*"):
            if path.is_file() and path.suffix in (".json", ".jsonl", ".csv", ".npz", ".md"):
                support.add(path.relative_to(ROOT).as_posix())
    for folder in (OLD/"final-export", OLD/"official-report"):
        for path in (ROOT/folder).iterdir():
            if path.is_file() and path.suffix in (".json", ".csv", ".md"):
                support.add(path.relative_to(ROOT).as_posix())
    support.update((OLD/path).as_posix() for path in ("inputs/batch.json", "predictions/tracks.json"))
    for folder in ("new-training-clips", "new-video-e891d3ba"):
        for name in ("annotations_A.csv", "annotations_B.csv"):
            support.add((Path("performance_logs")/folder/name).as_posix())
    for path in (ROOT/"backend/scripts/attribute_eval").iterdir():
        if path.is_file() and path.suffix in (".py", ".md", ".yaml"):
            support.add(path.relative_to(ROOT).as_posix())

    out.mkdir(parents=True)
    for name in ("train.json", "test.json", "split.json"):
        copy_file(out, RUN/name, name)
    for label, folder in (("segmented", RUN), ("shirt-only", SHIRT)):
        for name in ("predictions.json", "report.json", "metrics.csv", "scores_by_label.csv", "classes.csv",
                     "color_groups.csv", "verification.json", "model/training.json"):
            copy_file(out, folder/name, f"evidence/{label}/{name}")
    copy_file(out, RUN/"bao-cao.md", "evidence/segmented/bao-cao.md")
    copy_file(out, SHIRT.parent/"bao-cao.md", "evidence/shirt-only/bao-cao.md")
    copy_file(out, RUN/"validation.csv", "evidence/segmented/validation.csv")
    copy_file(out, RUN/"code-hashes.json", "evidence/segmented/code-hashes.json")
    copy_file(out, "backend/trafficlens/ai/track_colors/assets/manifest.json", "runtime-manifest.json")
    used_videos = sorted({r["video_id"] for r in train+test})
    write(out/"videos.json", {v: video_sources[v] for v in used_videos})
    table(out/"observations.csv", observations)
    table(out/"samples.csv", [dict(split=groups[r["sample_id"]], **{
        k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()})
        for r in train+test])
    (out/".gitattributes").write_text("# Preserve evidence checksums across Windows and Linux checkouts.\n* -text\n"
                                    "/images.zip filter=lfs diff=lfs merge=lfs -text\n"
                                    "/support.zip filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")

    images = archive(out, "images.zip", paths, zipfile.ZIP_STORED)
    supporting = archive(out, "support.zip", support, zipfile.ZIP_DEFLATED)
    summary = dict(train=len(train), test=len(test), train_videos=len(split["train_videos"]),
                   test_videos=len(split["test_videos"]), model_observations=len(segments),
                   model_frames=3435, images=len(images), label_references=len(train)+len(test),
                   matched_test=len(read(ROOT/RUN/"predictions.json")),
                   train_by_video=dict(Counter(r["video_id"] for r in train)),
                   test_by_video=dict(Counter(r["video_id"] for r in test)))
    write(out/"provenance.json", dict(
        release="attributes-467-109", selected_runtime="segmented-467-shirt-fusion-v1", summary=summary,
        labels=dict(train="283 reviewed B samples + 184 adjudicated UA-DETRAC cars",
                    test="109 adjudicated samples, four videos held apart from training"),
        source_runs=dict(segmented=RUN.as_posix(), shirt_only=SHIRT.as_posix()),
        scope="Saved input frames, labels, features, predictions and scoring. Not a new inference or training run.",
        limitations=["Test videos have been evaluated repeatedly; the retained shirt change was selected after test review.",
                     "Nine unmatched test samples stay in the scoring denominators.",
                     "Original source videos and every intermediate frame are not included.",
                     "No new independent holdout or end-to-end runtime accuracy is claimed.",
                     "The 326-sample historical exports in support.zip are provenance; images cover this 467/109 release."]))
    write(out/"image-index.json", images)
    write(out/"support-index.json", supporting)
    (out/"README.md").write_text(readme(summary), encoding="utf-8")
    files = {p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(out.rglob("*")) if p.is_file()}
    write(out/"manifest.json", dict(version=1, summary=summary, files=files))
    verify(out, archives=True)


def readme(summary):
    return f"""# Dữ liệu và bằng chứng cho bộ màu 467/109

Gói bàn giao cố định từ các thí nghiệm đã lưu, gắn với runtime `segmented-467-shirt-fusion-v1`.
Có **467 mẫu train / 11 video**, **109 mẫu test / 4 video**, **100 test ghép được quỹ đạo**.
Đơn vị mẫu là xe/quỹ đạo, không phải khung hình. Train có 283 mẫu B đã xác nhận từ ba clip và
184 ô tô UA-DETRAC có nhãn phân xử. Các video test tách khỏi train nhưng đã được đánh giá nhiều lần;
thay đổi áo cuối được giữ sau khi xem điểm test, nên đây không phải holdout mới.

## Có gì trong gói?

| Tệp | Mục đích |
|---|---|
| `train.json`, `test.json`, `split.json` | Bản nhãn và split gốc, giữ nguyên byte/hash của lượt cuối. |
| `samples.csv` | 576 mẫu với split và nhãn để xem nhanh. |
| `videos.json`, `provenance.json` | Nguồn batch/video, checksum nguồn khi có và giới hạn phép đo. |
| `observations.csv` | Nối sample → ảnh/frame/box; tách `model_observation` khỏi `label_reference`. |
| `image-index.json` | Từng ảnh và SHA-256, đường dẫn tương đối từ gốc repo. |
| `images.zip` | **{summary['images']} ảnh JPG nguyên bản**, gồm 3.435 frame đã dùng trích đặc trưng và ảnh tham chiếu nhãn bổ sung. |
| `support.zip`, `support-index.json` | Batch, nhãn A/B/phân xử, geometry, features, model/config/CV, dự đoán, báo cáo và snapshot mã đánh giá. |
| `evidence/segmented/` | Điểm bộ phân đoạn: màu xe 71/107, áo 30/54, mũ 31/50. |
| `evidence/shirt-only/` | Bản được giữ: màu xe 71/107, áo **31/54**, mũ 31/50. |
| `runtime-manifest.json` | Phiên bản và hash trọng số đã đóng gói vào ứng dụng. |
| `manifest.json` | Hash/kích thước tất cả tệp phát hành, kể cả hai ZIP. |

Hai ZIP dùng Git LFS. JSON/CSV/Markdown nằm trong Git thường để xem và review trên GitHub.
Nhãn tham chiếu test, kể cả chín mẫu không ghép được, chỉ dùng đối chiếu/chấm; không dùng box GT
thay box dự đoán để trích đặc trưng kiểm thử. Một ảnh toàn cảnh có thể chứa nhiều xe; membership
train/test xác định theo sample và video. Mỗi ảnh chỉ lưu một lần trong ZIP.

`support.zip` giữ đường dẫn thí nghiệm gốc. Các file JSON/CSV gốc có thể tham chiếu đầu vào khác;
đọc manifest và phạm vi gói trước khi chạy một script lịch sử. Không đóng gói video nguồn,
mọi frame video, SQLite đang làm việc, môi trường Python hay Docker volume. Các bản export 326 mẫu
cũ trong ZIP dùng truy nguồn nhãn; gói ảnh này tập trung vào 467/109, không đủ chấm lại mọi benchmark cũ.

## Tải và kiểm tra

Chạy tại gốc repo sau khi pull code và cài Git LFS:

```powershell
git lfs pull --include="datasets/attributes-467-109/images.zip,datasets/attributes-467-109/support.zip"
python backend/scripts/attribute_eval/package_dataset.py verify --archives
```

Chỉ cần Python 3.10+ standard library để xác minh. Lệnh kiểm tra hash, ranh giới train/test,
đủ 576 mẫu/567 quỹ đạo có quan sát và tính lại toàn bộ bảng thuộc tính từ nhãn + dự đoán đã lưu,
kể cả mẫu thiếu dự đoán. `--archives` kiểm tra thêm hash từng file bên trong ZIP.
Đây là chấm lại dự đoán có sẵn, không chạy lại detector, chọn cấu hình hoặc huấn luyện.

Để khôi phục ảnh và đầu vào thí nghiệm vào đúng đường dẫn tương đối của repo:

```powershell
python backend/scripts/attribute_eval/package_dataset.py restore
```

Lệnh kiểm tra gói trước khi ghi; từ chối ghi đè file đang có nội dung khác. Sau khi khôi phục,
có thể học lại từ đặc trưng đã lưu và mã được bàn giao. Ví dụ lệnh dưới **ghi lại** model/report
của thư mục thí nghiệm đã khôi phục, vì vậy hãy dùng bản sao repo riêng nếu cần giữ nguyên bằng chứng:

```powershell
.\\backend\\.venv\\Scripts\\python.exe -X utf8 backend/scripts/attribute_eval/fit_segmented.py performance_logs/segmented-colors-467-test109
```

Khả năng tái lập học lại phụ thuộc phiên bản NumPy/OpenCV/môi trường. Để chạy lại từ video nguồn
cần thêm video, checkpoint detector và môi trường như các README đánh giá; không xem gói này là
bản sao toàn bộ máy làm việc. Ảnh UA-DETRAC giữ nguồn dataset đã dùng trong dự án;
xem `tools/annotation/README.md` về nguồn và trích dẫn. Khi chia sẻ tiếp, giữ thông tin nguồn đó.
"""


def verify(out, archives=False):
    manifest = read(out/"manifest.json")
    for name, info in manifest["files"].items():
        path = (out/name).resolve()
        assert path.is_relative_to(out.resolve()), name
        assert path.stat().st_size == info["bytes"] and sha(path) == info["sha256"], name
    train, test, split = [read(out/name) for name in ("train.json", "test.json", "split.json")]
    assert len(train) == 467 and len(test) == 109
    assert len({r["sample_id"] for r in train+test}) == 576
    assert not {r["video_id"] for r in train} & {r["video_id"] for r in test}
    assert sorted(r["sample_id"] for r in train) == sorted(split["train_ids"])
    assert sorted(r["sample_id"] for r in test) == sorted(split["test_ids"])
    for label in ("segmented", "shirt-only"):
        folder = out/"evidence"/label
        assert scores(test, read(folder/"predictions.json")) == read(folder/"report.json"), label
        assert len(read(folder/"predictions.json")) == 100
    with (out/"observations.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected_groups = {r["sample_id"]: s for s, items in (("train", train), ("test", test)) for r in items}
    assert all(expected_groups[r["sample_id"]] == r["split"] for r in rows)
    assert Counter(r["role"] for r in rows) == {"model_observation": 5026, "label_reference": 576}
    assert {r["sample_id"] for r in rows if r["role"] == "label_reference"} == expected_groups.keys()
    observed = [r for r in rows if r["role"] == "model_observation"]
    assert len({r["sample_id"] for r in observed}) == 567 and len({r["image"] for r in observed}) == 3435
    assert {r["image"] for r in rows} == {r["path"] for r in read(out/"image-index.json")}
    if archives:
        for name, index in (("images.zip", "image-index.json"), ("support.zip", "support-index.json")):
            with zipfile.ZipFile(out/name) as bundle:
                records = read(out/index)
                assert len(bundle.namelist()) == len(records)
                assert set(bundle.namelist()) == {r["path"] for r in records}
                for item in records:
                    assert bundle.getinfo(item["path"]).file_size == item["bytes"], item["path"]
                    with bundle.open(item["path"]) as stream:
                        assert stream_sha(stream) == item["sha256"], item["path"]
    print("PASS: 467 train / 109 test; disjoint videos; all saved attribute scores reproduced", flush=True)


def restore(out):
    verify(out, archives=True)
    jobs = []
    for name, index in (("images.zip", "image-index.json"), ("support.zip", "support-index.json")):
        for item in read(out/index):
            path = (ROOT/item["path"]).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError(f"Unsafe archive path: {item['path']}")
            if path.exists():
                if not path.is_file() or sha(path) != item["sha256"]:
                    raise ValueError(f"Refusing to overwrite different content: {path}")
            else:
                jobs.append((name, item["path"], path))
    for name in ("images.zip", "support.zip"):
        with zipfile.ZipFile(out/name) as bundle:
            for archive_name, member, path in jobs:
                if archive_name != name:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
    print(f"Restored {len(jobs)} missing files; existing matching files kept.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify", "restore"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--archives", action="store_true", help="Also hash every ZIP member")
    args = parser.parse_args()
    destination = args.output.resolve()
    if args.command == "build":
        package(destination)
    elif args.command == "verify":
        verify(destination, args.archives)
    else:
        restore(destination)
