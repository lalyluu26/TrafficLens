"""The trained layers: what is computed, and that everything still works without their files."""

from __future__ import annotations

import numpy as np
import pytest
from nlsearch_overlay import trained
from nlsearch_overlay.vehicle_type import TYPES


class Prompts:
    def scores(self, vectors):
        return np.tile([0.0, 0.0, 1.0], (len(vectors), 1))  # always "bus"


def save_types(folder):
    """Three directions: van and car count as car, truck as truck."""
    np.savez(folder / "types.npz", weight=np.eye(3, 512, dtype=np.float32) * 50, bias=np.zeros(3, np.float32),
             app=np.array(["car", "car", "truck"]))


def direction(i):
    return np.eye(1, 512, i, dtype=np.float32)


def test_types_use_the_same_order_as_the_overlay():
    assert trained.TYPES == TYPES


@pytest.mark.parametrize(("picture", "answer"), [(0, "car"), (1, "car"), (2, "truck")])
def test_trained_layer_decides(tmp_path, picture, answer):
    save_types(tmp_path)
    scores = trained.types(Prompts(), True, tmp_path).scores(direction(picture))
    assert scores.shape == (1, 3)
    assert scores.sum() == pytest.approx(1.0)
    assert TYPES[int(scores[0].argmax())] == answer
    assert scores[0][TYPES.index("bus")] == 0.0  # the prompts are not asked any more


def test_without_file_or_switched_off_the_prompts_decide(tmp_path):
    prompts = Prompts()
    assert trained.types(prompts, True, tmp_path) is prompts
    save_types(tmp_path)
    assert trained.types(prompts, False, tmp_path) is prompts
    assert trained.question_map(True, tmp_path) is None


def test_question_map_moves_and_keeps_length_one(tmp_path):
    matrix = np.zeros((512, 512), np.float16)
    matrix[0, 1] = 1.0
    np.savez_compressed(tmp_path / "text.npz", matrix=matrix)
    move = trained.question_map(True, tmp_path)
    out = move(direction(0)[0].tolist())
    assert out[:2] == pytest.approx([2**-0.5, 2**-0.5])
    assert np.linalg.norm(out) == pytest.approx(1.0)
    assert move(direction(5)[0].tolist())[5] == pytest.approx(1.0)
    assert trained.question_map(False, tmp_path) is None


def test_shipped_files_fit_the_overlay():
    """The files in the repository: sizes, order of the types, no broken numbers."""
    prompts = Prompts()
    types = trained.types(prompts, True)
    if types is not prompts:
        scores = types.scores(np.random.default_rng(0).normal(size=(4, 512)))
        assert scores.shape == (4, 3)
        assert np.allclose(scores.sum(axis=1), 1.0, atol=1e-5)
    move = trained.question_map(True)
    if move is not None:
        assert move.matrix.shape == (512, 512)
        assert np.isfinite(move.matrix).all()
