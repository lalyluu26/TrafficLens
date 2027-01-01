import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate
from current_search import rank_current
from finish_current_eval import score_search
from finish_current_eval import validate_reference_batch


def track(tid, quality, vector, **extra):
    return dict(id=tid, video="v", vehicleType="car", color="white", confidence=.8,
                quality=quality, colorConf=.8, motion="moving", direction="ltr",
                attributes=None, embedding=vector, bestOffsetMs=1000, **extra)


def test_current_attribute_search_uses_production_quality_ranking_without_clip():
    tracks = [track("a", .1, [1., 0.]), track("b", .9, [0., 1.])]
    query = dict(id="q", text="Tìm ô tô màu trắng", expected={"color": "white"})
    result, parsed = rank_current(tracks, [query], {}, {})
    assert parsed["q"].get("semanticText") is None
    assert result["q"] == ["b", "a"]
    query["expected"] = {"color": "black"}
    assert rank_current(tracks, [query], {}, {})[0] == result


def test_current_open_description_uses_clip_threshold_and_attribute_fallback():
    tracks = [track("a", .1, [1., 0.]), track("b", .9, [0., 1.])]
    query = dict(id="q", text="Tìm ô tô màu trắng nhỏ gọn")
    result, parsed = rank_current(tracks, [query], {query["text"]: [1., 0.]}, {})
    assert parsed["q"]["semanticText"]
    assert result["q"] == ["a"]
    fallback, _ = rank_current(tracks, [query], {query["text"]: [-1., -1.]}, {})
    assert fallback["q"] == ["b", "a"]


def test_single_configuration_metrics_keep_missed_relevant_and_fixed_five_denominator():
    rows = [dict(sample_id="one", color="white"), dict(sample_id="missed", color="white")]
    queries = [dict(id="q", text="white", expected={"color": "white"}),
               dict(id="empty", text="black", expected={"color": "black"})]
    scores = score_search(evaluate, rows, {"one": "track"}, queries,
                          {"q": ["unjudged", "track"], "empty": []})
    assert scores["summary"] == dict(validQueries=1, totalQueries=2,
                                     **{"Precision@5": .2, "Recall@5": .5, "MRR": 1.})
    assert scores["queries"]["q"]["unjudged"] == 1


def test_official_export_requires_review_then_writes_one_configuration(tmp_path, monkeypatch):
    import finish_current_eval as finish
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/annotation"))
    from storage import Store
    import pytest
    data, session = tmp_path / "data", tmp_path / "session"
    data.mkdir()
    (session / "inputs").mkdir(parents=True)
    predictions = session / "predictions"
    predictions.mkdir()
    sample = dict(sample_id="s", video_id="v", frame_id=1, timestamp=0, track_id=1,
                  bbox=[10, 10, 60, 60], views=[dict(frame_id=1, bbox=[10, 10, 60, 60])], initial={})
    batch = dict(samples=[sample], videos=[dict(video_id="v", width=100, height=100, fps=25)])
    raw = json.dumps(batch)
    (data / "batch.json").write_text(raw)
    (session / "inputs/batch.json").write_text(raw)
    store = Store(data, session / "review.sqlite")
    label = dict(status="done", vehicle_type="car", color="white", direction="ltr", bbox=sample["bbox"])
    store.save("A", {"s": label})
    store.save("B", {"s": dict(label, color="black")})
    monkeypatch.setattr(sys, "argv", ["finish", "--data", str(data), "--session", str(session)])
    with pytest.raises(SystemExit):
        finish.main()
    assert not (session / "official-report").exists()
    store.save("final", {"s": dict(label, reason="Synthetic human decision for test")})
    objects = {"run": dict(status="complete", fps=1, videos=["v"], colors=False),
               "tracks": [dict(track("t", .9, [1., 0.]), boxes=[[0, .1, .1, .6, .6]])], "texts": {}}
    for name, value in objects.items():
        (predictions / f"{name}.json").write_text(json.dumps(value))
    (session / "queries.yaml").write_text('queries:\n  - id: Q\n    text: "Tìm ô tô màu trắng"\n    expected: {color: white}\n', encoding="utf-8")
    (session / "search-settings.json").write_text("{}")
    finish.main()
    report = json.loads((session / "official-report/report.json").read_bytes())
    assert report["configurationCount"] == 1 and report["matched"] == 1
    assert report["attributes"]["color"]["accuracy"] == 1.
    assert report["search"]["summary"]["Precision@5"] == .2
    assert (session / "final-export/final_annotations.csv").exists()


def test_reference_repair_only_adds_trajectory_boxes_without_changing_sample_or_video():
    import copy
    import pytest
    original = dict(videos=[dict(video_id="v", fps=25)], samples=[dict(sample_id="s", frame_id=10, bbox=[0,0,20,20])])
    reference = copy.deepcopy(original)
    reference["samples"][0]["track_frames"] = {"11": [1,1,21,21]}
    validate_reference_batch(original, reference)
    changed = copy.deepcopy(reference)
    changed["samples"][0]["bbox"] = [0,0,30,30]
    with pytest.raises(ValueError, match="changed sample"):
        validate_reference_batch(original, changed)
    changed = copy.deepcopy(reference)
    changed["videos"][0]["fps"] = 30
    with pytest.raises(ValueError, match="changed the corpus"):
        validate_reference_batch(original, changed)
