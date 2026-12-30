import importlib.util
from pathlib import Path

from helpers import state
from test_image_search import indexed  # noqa: F401 - indexed fixture with real SQL/vector stores

_spec = importlib.util.spec_from_file_location("eval_image_appearance", Path(__file__).parents[1] / "scripts/eval/eval_image_appearance.py")
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


def test_labelled_evaluation_reports_positive_negative_and_rejected_cases_without_changing_ui(indexed, tmp_path):
    before = state(indexed)["search"]
    report = evaluation.evaluate(indexed.search, [
        {"id": "same", "reference_id": "white-car", "relevant_ids": ["unknown-car"], "expected_color": "white"},
        {"id": "absent", "reference_id": "white-car", "relevant_ids": []},
        {"id": "missing-reference", "reference_id": "deleted", "relevant_ids": ["unknown-car"]},
    ], tmp_path)
    assert state(indexed)["search"] == before
    scores = report["metrics"]
    assert scores["hit_at_1"] == scores["mAP"] == 0.5
    assert scores["false_accept_rate"] == 1.0
    assert scores["color_accuracy_when_labelled"] == scores["color_coverage"] == 1.0
    assert report["cases"][-1]["error"]
