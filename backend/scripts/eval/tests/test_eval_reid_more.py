"""Metrics of eval_reid_more.py against values worked out by hand and a direct per-query loop."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_reid_more import bootstrap_ci, hog_features, ranking_metrics  # noqa: E402


def one_query(pattern: str) -> dict[str, float]:
    """pattern[i] == 'x' means the image at rank i + 1 shows the right vehicle."""
    ids = np.array([1 if c == "x" else 100 + i for i, c in enumerate(pattern)])
    similarity = -np.arange(len(pattern), dtype=float)[None]
    return {k: float(v[0]) for k, v in ranking_metrics(similarity, np.array([1]), ids).items()}


def test_hand_worked_example():
    # Correct at ranks 1 and 3: P@1 = 1, P@3 = 2/3, so AP = (1 + 2/3) / 2.
    m = one_query("x.x.........")
    assert m["rank1"] == 1 and m["rank10"] == 1
    assert m["map10"] == pytest.approx((1 + 2 / 3) / 2)
    assert m["map_full"] == pytest.approx(m["map10"])
    assert m["p10"] == pytest.approx(0.2)
    assert m["mean_pk"] == pytest.approx(np.mean([1, 1 / 2, 2 / 3, 2 / 4, 2 / 5, 2 / 6, 2 / 7, 2 / 8, 2 / 9, 2 / 10]))


def test_wrong_first_image():
    m = one_query(".x..........")
    assert m["rank1"] == 0 and m["rank5"] == 1
    assert m["map10"] == pytest.approx(0.5)


def test_correct_image_after_rank_10_counts_only_in_the_full_map():
    m = one_query("...........x")
    assert m["rank10"] == 0 and m["map10"] == 0
    assert m["map_full"] == pytest.approx(1 / 12)


def test_perfect_ranking_is_one_but_mean_pk_is_not():
    m = one_query("x...........")
    assert m["map10"] == 1 and m["map_full"] == 1
    assert m["mean_pk"] == pytest.approx(m["mean_pk_best_possible"]) and m["mean_pk"] < 0.3


def test_more_than_ten_correct_images_can_still_reach_one():
    assert one_query("x" * 12)["map10"] == 1


def test_matches_a_direct_loop():
    rng = np.random.default_rng(0)
    gallery = rng.integers(0, 15, 200)
    query = rng.choice(np.unique(gallery), 40)
    similarity = rng.normal(size=(40, 200))
    got = ranking_metrics(similarity, query, gallery)
    for i in range(40):
        hits, ap = 0, 0.0
        for k, j in enumerate(np.argsort(-similarity[i]), 1):
            if gallery[j] == query[i]:
                hits += 1
                ap += hits / k
        assert got["map_full"][i] == pytest.approx(ap / hits)


def test_query_without_a_correct_image_is_refused():
    with pytest.raises(ValueError):
        ranking_metrics(np.zeros((1, 3)), np.array([9]), np.array([1, 2, 3]))


def test_bootstrap_interval_contains_the_mean():
    ids = np.repeat(np.arange(200), 3)
    values = np.random.default_rng(1).integers(0, 2, 600).astype(float)
    low, high = bootstrap_ci(values, ids, rounds=300)
    assert low < values.mean() < high


def test_hog_reacts_to_edge_direction():
    vertical = np.zeros((128, 64, 3), np.uint8)
    vertical[:, 32:] = 255
    horizontal = np.zeros((128, 64, 3), np.uint8)
    horizontal[64:] = 255
    f = hog_features([vertical, vertical, horizontal])
    assert f.shape == (3, 3780)
    assert np.allclose(f[0], f[1]) and float(f[0] @ f[2]) < 0.2 * float(f[0] @ f[0])
