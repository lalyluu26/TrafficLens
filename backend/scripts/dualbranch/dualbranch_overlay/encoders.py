"""The branch encoders inside the AI worker: every embedded crop gets the vectors of its branch.

Without car_encoder.pt / moto_encoder.pt the overlay still works: Vietnamese text searches the CLIP vectors, and links
between cameras follow the original rule."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from trafficlens.core.performance import measure

from .branches import CAR, MOTO, Box, branch_of, cut
from .store import CLIP, JOINT, REID

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class View:
    """Where a crop comes from."""

    frame: np.ndarray  # the whole image, BGR
    box: Box
    union: Box | None = None  # motorbike and rider(s), not enlarged


def _rgb(image: np.ndarray) -> np.ndarray:
    return image[:, :, ::-1]


def _rounded(vector: Any) -> list[float]:
    return [round(float(v), 6) for v in vector]


class BranchEncoders:
    def __init__(self, image_embedder: Any, directory: Path, dim: int, rider_enlarge: float, device: str = "cpu") -> None:
        self.image_embedder, self.rider_enlarge, self.device = image_embedder, rider_enlarge, device
        self.models: dict[str, Any] = {}
        self.meta: dict[str, dict[str, Any]] = {}
        self._tokenizer: Any = None
        for branch in (CAR, MOTO):
            path = directory / f"{branch}_encoder.pt"
            if not path.is_file():
                logger.warning("dualbranch: %s not found, the %s branch uses CLIP only", path, branch)
                continue
            from . import nets  # torch

            model, meta = nets.load(path, device)
            if meta["kind"] != branch or meta["config"]["dim"] != dim:
                raise ValueError(f"{path}: expected a {branch!r} encoder with {dim}-D vectors, found {meta['kind']!r} with "
                                 f"{meta['config']['dim']}-D (TL_DUAL_ENCODER_DIM)")
            self.models[branch], self.meta[branch] = model, meta
            logger.warning("dualbranch: %s loaded as %s, metrics %s", path, meta["id"], meta["metrics"])

    # ------------------------------------------------------------------------------------------------------ images
    def describe(self, items: Sequence[tuple[dict[str, Any], View]]) -> None:
        """Adds ``det["dual"]`` = {rider, encoder, tau, vectors} to the detections whose crop was embedded. JSON-safe: the
        same dictionaries also leave through /v1/detect."""
        groups: dict[str, list[tuple[dict[str, Any], View]]] = {CAR: [], MOTO: []}
        for det, view in items:
            branch = branch_of(det["cls"])
            if branch:
                meta = self.meta.get(branch)
                det["dual"] = {"rider": view.union is not None, "encoder": meta["id"] if meta else None,
                               "tau": meta["calibration"]["reid_tau"] if meta else None,
                               "vectors": {CLIP: det["crop"]["embedding"]}}
                groups[branch].append((det, view))
        crops = [cut(view.frame, view.union or view.box, self.rider_enlarge) for _, view in groups[MOTO]]
        ridden = [k for k, (_, view) in enumerate(groups[MOTO]) if view.union]
        if ridden:  # without a rider the CLIP vector of the original crop shows the same motorbike
            with self._measure("rider", len(ridden)):
                vectors = self.image_embedder.embed_images([crops[k] for k in ridden])
            for k, vector in zip(ridden, vectors, strict=True):
                groups[MOTO][k][0]["dual"]["vectors"][CLIP] = _rounded(vector)
        if groups[MOTO] and MOTO in self.models:
            with self._measure("moto", len(crops)):
                self._add(groups[MOTO], {REID: self._moto(crops)})
        if groups[CAR] and CAR in self.models:
            with self._measure("car", len(groups[CAR])):
                self._add(groups[CAR], self._car([view for _, view in groups[CAR]]))

    @staticmethod
    def _measure(operation: str, count: int):
        return measure("image_embedding", operation, implementation="BranchEncoders", input_count=count, unit="crops")

    @staticmethod
    def _add(group: Sequence[tuple[dict[str, Any], View]], vectors: dict[str, np.ndarray]) -> None:
        for name, matrix in vectors.items():
            for (det, _), vector in zip(group, matrix, strict=True):
                det["dual"]["vectors"][name] = _rounded(vector)

    def _batch(self, branch: str, images: Sequence[np.ndarray]):
        from . import nets

        model = self.models[branch]
        return nets.to_batch([_rgb(i) for i in images], model.size, model.norm).to(self.device)

    def _moto(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        with torch.inference_mode():
            return self.models[MOTO](self._batch(MOTO, crops)).cpu().numpy()

    def _car(self, views: Sequence[View]) -> dict[str, np.ndarray]:
        import torch

        model = self.models[CAR]
        frames = {id(v.frame): v.frame for v in views}  # one global view per frame, shared by its vehicles
        order = {key: k for k, key in enumerate(frames)}
        with torch.inference_mode():
            scenes = model.features(self._batch(CAR, list(frames.values())))
            crops = model.features(self._batch(CAR, [cut(v.frame, v.box) for v in views]))
            out = model.encode_images(scenes[[order[id(v.frame)] for v in views]], crops)
        return {JOINT: out["joint"].cpu().numpy(), REID: out["crop"].cpu().numpy()}

    # ------------------------------------------------------------------------------------------------------- texts
    def embed_texts(self, texts: Sequence[str]) -> dict[str, Any]:
        """Standardised English texts in the "joint" space of the car encoder. The motorbike encoder reads images only."""
        if CAR not in self.models:
            return {"encoder": None, "vectors": []}
        import torch

        from . import nets

        meta = self.meta[CAR]
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_str(meta["tokenizer"])
        ids, mask = nets.tokenize(self._tokenizer, [t.lower() for t in texts])
        with torch.inference_mode():
            vectors = self.models[CAR].encode_texts(ids.to(self.device), mask.to(self.device))["joint"].cpu().numpy()
        return {"encoder": meta["id"], "vectors": [_rounded(v) for v in vectors],
                "low": meta["calibration"]["text_low"], "high": meta["calibration"]["text_high"]}
