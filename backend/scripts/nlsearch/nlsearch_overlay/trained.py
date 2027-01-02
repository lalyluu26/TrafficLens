"""The two small layers trained by ../training, on top of the unchanged CLIP models.

trained/types.npz  car / truck / bus of a picture, from its CLIP vector (used by vehicle_type.py)
trained/text.npz   moves the vector of a question before it is compared with the pictures (used by ranking.py)

Both are optional: without the file, or switched off, the overlay works as it did before the training. Stored picture
vectors are not touched, so descriptions improve for videos that were processed before; vehicle types need
"Xử lý lại", as they are written while a video is processed."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
FOLDER = Path(__file__).with_name("trained")
TYPES = ("car", "truck", "bus")  # as in vehicle_type.py


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class TrainedTypes:
    """Takes the place of TypePrompts: same ``scores``, with the prompts as the training moved them."""

    def __init__(self, file: Path) -> None:
        with np.load(file) as z:
            self.weight, self.bias, app = z["weight"], z["bias"], z["app"].tolist()
        self.groups = [[i for i, name in enumerate(app) if name == t] for t in TYPES]

    def scores(self, vectors: np.ndarray) -> np.ndarray:
        p = softmax(np.asarray(vectors, dtype=np.float32) @ self.weight.T + self.bias)
        return np.stack([p[:, group].sum(axis=1) for group in self.groups], axis=1)


def types(prompts: Any, enabled: bool, folder: Path = FOLDER) -> Any:
    file = folder / "types.npz"
    if not enabled or not file.is_file():
        logger.warning("Vehicle types: prompts only (enabled=%s, %s exists=%s)", enabled, file.name, file.is_file())
        return prompts
    return TrainedTypes(file)


class QuestionMap:
    """question vector q → unit(q + q·M)"""

    def __init__(self, file: Path) -> None:
        with np.load(file) as z:
            self.matrix = z["matrix"].astype(np.float32)

    def __call__(self, vector: Any) -> list[float]:
        q = np.asarray(vector, dtype=np.float32)
        moved = q + q @ self.matrix
        return (moved / np.linalg.norm(moved)).tolist()


def question_map(enabled: bool, folder: Path = FOLDER) -> Any:
    """None when there is nothing to apply."""
    file = folder / "text.npz"
    return QuestionMap(file) if enabled and file.is_file() else None
