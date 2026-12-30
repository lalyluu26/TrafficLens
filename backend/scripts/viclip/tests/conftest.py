"""Tests of the ViCLIP-OT overlay. Run from backend/ with the TrafficLens venv:

    pytest scripts/viclip/tests

No model is downloaded: ViCLIP-OT is replaced by a deterministic fake with the same encode_image/encode_text API,
Qdrant runs in memory (":memory:").
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[3]
for _path in (BACKEND / "scripts" / "viclip", BACKEND):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


class FakeViclip:
    """encode_text: a fixed 768-D vector per text (hash seeded); encode_image: from the mean colour of the image."""

    dim = 768

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.images = 0

    def _unit(self, seed: int) -> np.ndarray:
        v = np.random.default_rng(seed).normal(size=self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_text(self, sentences, batch_size=32, normalize=True):
        self.texts.extend(sentences)
        return np.stack([self._unit(sum(map(ord, s)) % (2**31)) for s in sentences])

    def encode_image(self, images, batch_size=32, normalize=True):
        self.images += len(images)
        return np.stack([self._unit(int(np.asarray(im).mean() * 1000)) for im in images])


@pytest.fixture
def fake_model() -> FakeViclip:
    return FakeViclip()
