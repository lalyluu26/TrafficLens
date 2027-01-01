import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
import diagnostics


def test_raw_counts_keep_unknown_and_not_applicable_separate():
    tracks = [dict(vehicleType="car"), dict(vehicleType="person"),
              dict(vehicleType="motorcycle", attributes=dict(count=2, people=[
                  dict(helmetStatus="no_helmet"), dict(helmetStatus="unknown")]))]
    result = diagnostics.predictions(tracks)
    assert result["vehicleTracks"] == 2 and result["riderCount"]["total"] == 1
    assert result["byPerson"]["helmetStatus"]["fraction"] == .5
    assert result["helmetColor"]["fraction"] is None
    with pytest.raises(ValueError, match="videos"):
        diagnostics.compare({"videos": ["a"]}, {"videos": ["b"]})


def test_metrics_include_abstentions_and_misses():
    r = ev.metrics([("red", "red"), ("red", None), ("black", "missed"), ("", "blue"), ("unknown", "white")])
    assert r["valid"] == 3 and r["accuracy"] == r["coverage"] == 1/3
    assert r["accuracyCovered"] == 1 and r["classes"]["red"]["recall"] == .5
    assert ev.metrics([])["accuracy"] is None


def test_no_scores_before_adjudication(tmp_path):
    (tmp_path / "final_annotations.csv").write_text("sample_id,status\n")
    with pytest.raises(ValueError, match="Chưa có nhãn"):
        ev.labels(tmp_path, {"samples": []})


def test_complete_export_with_adjudication_and_rejection(tmp_path, monkeypatch):
    def write(name, rows):
        with (tmp_path / name).open("w", newline="", encoding="utf-8-sig") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    sample = dict(sample_id="a", video_id="clip", frame_id=1, timestamp=0, track_id=1)
    row = dict(sample, bbox="[1,2,51,52]", status="done", color="red", direction="ltr",
               vehicle_type="motorcycle", riders="2", helmet_color="no_helmet", shirt_color_2="white")
    rejected = dict(row, sample_id="b", status="rejected")
    write("annotations_A.csv", [row, rejected])
    write("annotations_B.csv", [dict(row, color="blue"), rejected])
    write("final_annotations.csv", [row])
    write("adjudication.csv", [dict(row, reason="decision")])
    batch = dict(samples=[dict(sample, views=[]), dict(sample, sample_id="b")],
                 videos=[dict(video_id="clip", width=100, height=100)])
    t = dict(id="p", video="clip", boxes=[[0,.01,.02,.51,.52]], vehicleType="motorcycle",
             attributes=dict(count=2, people=[dict(riderIndex=1, helmetStatus="unknown"),
                                             dict(riderIndex=2, shirtColor="white")]))
    for name, obj in [("batch", batch), ("run", dict(fps=1, videos=["clip"], colors=True)), ("tracks", [t])]:
        (tmp_path / (name + ".json")).write_text(json.dumps(obj))
    output = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--batch", str(tmp_path/"batch.json"),
                        "--export", str(tmp_path), "--predictions", str(tmp_path), "--output", str(output)])
    ev.main()
    report = json.loads(output.read_bytes())
    assert report["matched"] == report["samples"] == 1
    assert report["attributes"]["helmet_status"]["unknownRate"] == 1
    assert report["attributes"]["helmet_color"]["valid"] == 0
    assert report["attributes"]["shirt_color_person_2"]["accuracy"] == 1
    with pytest.raises(FileExistsError):
        ev.main()


def test_missing_shirt_label_is_unjudged_but_missing_passenger_is_negative():
    rows = [dict(sample_id=k, riders=n, shirt_color_2=color)
            for k, n, color in [("a", "2", "unknown"), ("b", "1", ""), ("c", "2", "red")]]
    q = dict(id="q", expected={"people": [{"role": "passenger", "shirt_color": "red"}]})
    ranks = {"q": {k: ["a", "b", "c"] for k in ("E1", "E2", "E3", "E4")}}
    result = ev.retrieval(rows, {k:k for k in "abc"}, [q], ranks)
    assert result["queries"]["q"]["E4"]["unjudged"] == 1
    assert result["summary"]["E4"]["MRR"] == .5


def test_wrong_type_does_not_prevent_matching():
    batch = {"videos":[dict(video_id="v", width=100, height=100)],
             "samples":[dict(sample_id="a", views=[])]}
    rows = [dict(video_id="v", sample_id="a", frame_id="1", bbox=[0,0,50,50], vehicle_type="truck")]
    tracks = [dict(id="wrong", video="v", boxes=[[0,0,0,.5,.5]], vehicleType="car")]
    assert ev.match(rows, batch, tracks, 1) == {"a": "wrong"}


def test_reference_metrics_do_not_change_end_to_end_results():
    rows = [dict(sample_id="a", color="other")]
    with pytest.raises(ValueError, match="Incomplete"):
        ev.region_metrics(rows, {})
    result = ev.region_metrics(rows, {"a": dict(clip=None, hsv="other", grabcut_clip="red")})
    assert result["clip"]["coverage"] == 0
    assert result["hsv"]["accuracy"] == 1
    assert result["grabcut_clip"]["accuracy"] == 0


def test_query_answers_never_affect_ranking():
    q = dict(id="test", text="xe máy chở hai người", expected={"riders": 2})
    base = dict(video="v", attributes=None, color=None, confidence=.8, quality=.5, direction="rtl",
                vehicleType="motorcycle", motion="moving")
    tracks = [dict(base, id="a", embedding=[1, 0]),
              dict(base, id="b", embedding=[0, 1], attributes={"status":"known","count":2,"people":[]})]
    rankings = ev.rank(tracks, [q], {q["text"]: [1, 0]})
    assert rankings["test"] == {"E1":["a","b"], "E2":["b"], "E3":["a","b"], "E4":["b"]}
    report = ev.retrieval([dict(sample_id="1", riders="2"),dict(sample_id="2", riders="1")],
                          {"1":"b","2":"a"}, [q], rankings)
    assert report["summary"]["E1"]["MRR"] == .5
    assert report["summary"]["E4"]["mAP"] == 1
    assert not ev.relevance({"shirt_color":"red", "helmet_color":"blue", "helmet_color_2":"black"},
                            {"people":[{"shirt_color":"red","helmet_color":"black"}]})
