"""Retrieval metrics of eval_openviic.py (same protocol as ViCLIP-OT get_retrieval_metrics)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_openviic import retrieval_metrics  # noqa: E402


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_perfect_alignment_gives_recall_one():
    images = unit(np.eye(3))
    texts = unit(np.repeat(np.eye(3), 2, axis=0))  # two captions per image
    idx = np.array([0, 0, 1, 1, 2, 2])
    m = retrieval_metrics(images, texts, idx)
    assert m["t2i_R@1"] == pytest.approx(1.0)
    assert m["i2t_R@1"] == pytest.approx(1.0)
    assert m["t2i_median_rank"] == 1.0
    assert m["random_t2i_R@1"] == pytest.approx(1 / 3)


def test_i2t_counts_any_caption_of_the_image():
    images = unit([[1, 0], [0, 1]])
    # image 0 has one wrong caption (points at image 1) and one right caption
    texts = unit([[0, 1], [1, 0.1], [0, 1]])
    idx = np.array([0, 0, 1])
    m = retrieval_metrics(images, texts, idx)
    assert m["i2t_R@1"] == pytest.approx(1.0)  # image 0 finds caption 1 first
    assert m["t2i_R@1"] == pytest.approx(2 / 3)  # caption 0 retrieves image 1


def test_swapped_pairs_rank_second():
    images = unit([[1, 0], [0, 1]])
    texts = unit([[0, 1], [1, 0]])
    idx = np.array([0, 1])
    m = retrieval_metrics(images, texts, idx)
    assert m["t2i_R@1"] == 0.0
    assert m["t2i_R@5"] == 1.0
    assert m["t2i_mean_rank"] == 2.0
    assert m["rsum"] == pytest.approx(4.0)  # R@5 and R@10 hit in both directions
