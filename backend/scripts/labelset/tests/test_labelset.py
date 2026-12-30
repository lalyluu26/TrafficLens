"""A painted UA-DETRAC sequence and a clip; no download. From backend/:  .venv/Scripts/python.exe -m pytest scripts/labelset/tests -q"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]
import fetch_detrac  # noqa: E402
import rebuild  # noqa: E402

VIDEO, CLIP = "MVI_12345", "camera9_offline_1"


def sample_id(video, track):
    return hashlib.sha256(f"{video}/{track}".encode()).hexdigest()[:16]


def car(n):
    return 20 + 4 * n, 30, 60, 40  # left, top, width, height


@pytest.fixture
def raw(tmp_path, monkeypatch):
    folder = tmp_path / "raw" / VIDEO
    folder.mkdir(parents=True)
    frames, noise = [], np.random.default_rng(1)
    for n in range(1, 13):
        image = np.full((120, 200, 3), 90, np.uint8)
        x, y, w, h = car(n)
        image[y:y + h, x:x + w] = noise.integers(0, 40 + 15 * n, (h, w, 3))  # sharper and sharper
        cv2.imwrite(str(folder / f"img{n:05}.jpg"), image)
        frames.append(f'<frame num="{n}"><target_list><target id="7"><box left="{x}" top="{y}" width="{w}" height="{h}"/>'
                      '<attribute vehicle_type="van" truncation_ratio="0"/></target></target_list></frame>')
    (folder / f"{VIDEO}.xml").write_text(f'<sequence name="{VIDEO}"><sequence_attribute sence_weather="sunny"/>{"".join(frames)}</sequence>')
    monkeypatch.setattr(rebuild, "RAW", tmp_path / "raw")
    return folder


def row(video, track, frame, box, status="done", fps=25, **labels):
    values = dict.fromkeys(rebuild.COLUMNS, "")
    values.update(batch_id="0" * 20, mode="assisted", annotator="A", sample_id=sample_id(video, track), video_id=video, track_id=track, frame_id=frame,
                  timestamp=round((frame - 1) / fps, 3), status=status, bbox=json.dumps(box, separators=(",", ":")) if box else "", **labels)
    return values


@pytest.fixture
def exported(tmp_path, raw):
    shots, _ = rebuild.rank(raw, {"7": rebuild.xml_tracks(raw, VIDEO)[0]["7"]})
    best = shots["7"][0]
    rows = [row(VIDEO, "7", best["frame_id"], best["bbox"], vehicle_type="car", color="blue", direction="ltr"),
            row(VIDEO, "m3", 5, [1, 2, 30, 40], vehicle_type="motorcycle", color="red", riders="2", shirt_color="white", shirt_color_2="unknown"),
            row(CLIP, "m1", 4, [5, 5, 25, 45], fps=30, vehicle_type="motorcycle")]
    path = tmp_path / "annotations_A.csv"
    write(path, rows)
    return path, rows


def write(path, rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=rebuild.COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(text.getvalue().encode("utf-8-sig"))


def run(path, tmp_path):
    return rebuild.rebuild(path, tmp_path / "out", tmp_path / "clips", workers=1)


def test_the_package_opens_in_the_tool_with_every_label(exported, tmp_path):
    path, rows = exported
    report = run(path, tmp_path)
    assert (report["samples"], report["labels_imported"], report["values_changed_by_the_import"], report["pictures"]) == (2, 2, 0, 2)
    assert report["counts"] == {"same frame as in the CSV": 1, "frame and box taken from the CSV": 1, "samples left out, video missing": 1}
    store = rebuild.Store(tmp_path / "out" / "data", tmp_path / "out" / "labels.sqlite")
    back = {r["sample_id"]: r for r in csv.DictReader(io.StringIO(store.personal("A", store.read()).decode("utf-8-sig"), newline=""))}
    for r in rows[:2]:
        assert {k: str(v) for k, v in r.items() if k != "batch_id"} == {k: v for k, v in back[r["sample_id"]].items() if k != "batch_id"}
    assert store.read()["B"] == {} and len(list((tmp_path / "out/data/images" / VIDEO).iterdir())) == 12


def test_the_flat_set_has_the_picture_of_the_box(exported, tmp_path, raw):
    path, rows = exported
    run(path, tmp_path)
    flat = list(csv.DictReader((tmp_path / "out/labels.csv").open(encoding="utf-8-sig")))
    assert [r["vehicle_type"] for r in flat] == ["car", "motorcycle"] and flat[1]["riders"] == "2"
    from trafficlens.ai.engine import crop_box

    image = cv2.imread(str(raw / f"img{int(flat[0]['frame_id']):05}.jpg"))
    assert cv2.imread(str(tmp_path / "out" / flat[0]["crop"])).shape == crop_box(image, json.loads(flat[0]["bbox"])).shape


def test_a_clip_that_is_present_is_included(exported, tmp_path):
    (tmp_path / "clips").mkdir()
    writer = cv2.VideoWriter(str(tmp_path / "clips" / f"{CLIP}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    for n in range(8):
        writer.write(np.full((64, 64, 3), 20 * n, np.uint8))
    writer.release()
    report = run(exported[0], tmp_path)
    assert report["samples"] == 3 and report["notes"] == [] and (tmp_path / "out/data/images" / CLIP / "img00008.jpg").is_file()


def test_a_wrong_frame_rate_is_refused(exported, tmp_path):
    path, rows = exported
    write(path, [rows[0] | {"timestamp": "0.123"}])
    with pytest.raises(SystemExit, match="does not fit"):
        run(path, tmp_path)


def test_redrawn_boxes_and_rejected_samples_are_kept(exported, tmp_path):
    path, rows = exported
    write(path, [rows[0] | {"bbox": "[22,31,80,69]"}])
    assert run(path, tmp_path)["counts"]["box redrawn by the annotator"] == 1
    assert json.loads(next(csv.DictReader((tmp_path / "out/labels.csv").open(encoding="utf-8-sig")))["bbox"]) == [22, 31, 80, 69]
    (tmp_path / "out").rename(tmp_path / "first")
    write(path, [rows[1], rows[0] | {"status": "rejected", "bbox": "", "vehicle_type": "", "color": "", "direction": ""}])
    report = run(path, tmp_path)
    assert (report["samples"], report["pictures"], report["types"]) == (2, 1, {"motorcycle": 1, "rejected": 1})


def test_an_existing_result_is_never_overwritten(exported, tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match="exists already"):
        run(exported[0], tmp_path)


def test_download_reads_only_the_wanted_sequence(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("Images/MVI_00001/img00001.jpg", f"Images/{VIDEO}/img00001.jpg", f"Images/{VIDEO}/img00002.jpg", f"Images/{VIDEO}/../evil.jpg", f"XML/{VIDEO}.xml"):
            z.writestr(name, name * 50)
    data = archive.getvalue()

    class Local(fetch_detrac.RemoteFile):
        def __init__(self, url):
            self.size, self.pos, self.start, self.block = len(data), 0, 0, b""

        def get(self, start, end):
            return data[max(0, start):end]

        def load(self, start, end):
            super().load(max(0, start), end)

    monkeypatch.setattr(fetch_detrac, "RemoteFile", Local)
    monkeypatch.setattr(fetch_detrac, "RAW", tmp_path)
    fetch_detrac.fetch([VIDEO])
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.*")) == [f"{VIDEO}/{f}" for f in (f"{VIDEO}.xml", "img00001.jpg", "img00002.jpg")]
