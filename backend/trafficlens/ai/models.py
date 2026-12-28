"""Model adapters of the AI service: YOLOv8 detector, CLIP embedders, optional PaddleOCR.

Each adapter is a small class so the inference engine can be unit-tested with fakes.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from ..domain.vocabulary import canonical_vehicle_name

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent


def resolve_weight_path(weights: str) -> Path:
    """Find a configured checkpoint from cwd, backend/, repo root or the bundled models dir."""
    raw = Path(weights).expanduser()
    if raw.is_absolute():
        return raw
    basename = raw.name
    candidates = [
        Path.cwd() / raw,
        BACKEND_ROOT / raw,
        REPO_ROOT / raw,
        BACKEND_ROOT / "models" / basename,
        REPO_ROOT / "models" / basename,
        REPO_ROOT / "another project" / "master" / basename,
        REPO_ROOT / "another project" / "master" / "embedder" / "weights" / basename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return raw


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[tuple[str, float, Box]]: ...


class ImageEmbedder(Protocol):
    def embed_images(self, images: list[np.ndarray]) -> np.ndarray: ...
    def embed_prompts(self, prompts: list[str]) -> np.ndarray: ...


class TextEmbedder(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class PlateReader(Protocol):
    def read(self, crop: np.ndarray) -> tuple[str, float] | None: ...


class YoloDetector:
    """Ultralytics YOLO detector, adapted to TrafficLens' canonical object types.

    Works both with the generic COCO YOLOv8 checkpoint and with the fine-tuned 2-class checkpoint
    from ``another project/master/yolo_weight.pt`` (Ultralytics YOLOv5, classes ``xe_may``/``o_to``).
    """

    def __init__(self, weights: str, confidence: float, device: str) -> None:
        from ultralytics import YOLO

        path = resolve_weight_path(weights)
        # Ultralytics downloads its own published checkpoints (/models/yolov8n.pt on a new volume).
        if not path.is_file() and not re.fullmatch(r"yolov?\d+[a-z]u?\.pt", path.name):
            raise FileNotFoundError(f"Detector weights not found: {weights} (looked in {path})")
        self.weights = str(path)
        self.model = YOLO(self.weights)
        self.confidence = confidence
        self.device = device
        raw_names = self.model.names
        names = dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))
        self.raw_names = {int(i): str(n) for i, n in names.items()}
        self.names = {
            i: canonical
            for i, name in self.raw_names.items()
            if (canonical := canonical_vehicle_name(name)) is not None
        }
        self.class_ids = list(self.names)
        if not self.class_ids:
            raise ValueError(f"Detector {self.weights} has no recognised vehicle/person classes: {self.raw_names}")
        logger.info("Detector %s classes: %s", path.name, {i: f"{self.raw_names[i]}→{c}" for i, c in self.names.items()})

    def detect(self, image: np.ndarray) -> list[tuple[str, float, Box]]:
        result = self.model.predict(
            image, conf=self.confidence, classes=self.class_ids, device=self.device, verbose=False
        )[0]
        out: list[tuple[str, float, Box]] = []
        for xyxy, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=True):
            canonical = self.names.get(int(cls))
            if canonical is not None:
                out.append((canonical, float(conf), tuple(float(v) for v in xyxy)))  # type: ignore[arg-type]
        return out


class ReIDImageEmbedder:
    """Fine-tuned OSNet / MobileNetV2 vehicle Re-ID embedder (weights from ``another project/master``)."""

    def __init__(self, model_name: str, weights: str, device: str) -> None:
        from .reid import REID_DEFAULT_WEIGHTS, ReIDEmbedder, canonical_reid_model

        self.model_name = canonical_reid_model(model_name, weights)
        path = resolve_weight_path(weights or REID_DEFAULT_WEIGHTS[self.model_name])
        if not path.is_file():
            raise FileNotFoundError(f"Re-ID weights not found: {weights or REID_DEFAULT_WEIGHTS[self.model_name]} (looked in {path})")
        self.weights = str(path)
        self._embedder = ReIDEmbedder(self.model_name, self.weights, device)
        self.dim = self._embedder.dim

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        return self._embedder.embed_images(images)

    def embed_prompts(self, prompts: list[str]) -> np.ndarray:
        raise NotImplementedError("Re-ID embeddings are visual-only; colour prompts use the CLIP embedder.")


def load_sentence_transformer(model_name: str, device: str):
    """Use installed weights without Hub lookups; allow downloading on the first run."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s from local cache", model_name)
    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except OSError:
        logger.info("Model %s is not fully cached; loading from Hugging Face", model_name)
    return SentenceTransformer(model_name, device=device)


class ClipImageEmbedder:
    """OpenAI CLIP ViT-B/32 through sentence-transformers; images and English prompts share one space."""

    def __init__(self, model_name: str, device: str) -> None:
        self.model = load_sentence_transformer(model_name, device)

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        pil = [Image.fromarray(img[:, :, ::-1]) for img in images]  # BGR → RGB
        return self.model.encode(pil, batch_size=32, convert_to_numpy=True, normalize_embeddings=True)

    def embed_prompts(self, prompts: list[str]) -> np.ndarray:
        return self.model.encode(prompts, convert_to_numpy=True, normalize_embeddings=True)


class MultilingualTextEmbedder:
    """Multilingual text encoder distilled into the CLIP ViT-B/32 space (Vietnamese queries supported)."""

    def __init__(self, model_name: str, device: str) -> None:
        self.model = load_sentence_transformer(model_name, device)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)


PLATE_PATTERN = re.compile(r"^\d{2}[A-Z]{1,2}\d?\d{4,5}$")
OCR_FIXES_LETTER = {"0": "D", "8": "B", "5": "S", "2": "Z", "1": "T", "6": "G"}
OCR_FIXES_DIGIT = {"D": "0", "O": "0", "Q": "0", "B": "8", "S": "5", "Z": "2", "I": "1", "L": "1", "T": "1", "G": "6"}


def normalise_vn_plate(text: str) -> str | None:
    """Join the lines, fix OCR confusions by position (2 digits, series letter(s), digits) and validate."""
    raw = re.sub(r"[^0-9A-Z]", "", text.upper())
    if len(raw) < 7 or len(raw) > 10:
        return None
    chars = list(raw)
    for i in (0, 1):
        chars[i] = OCR_FIXES_DIGIT.get(chars[i], chars[i])
    chars[2] = OCR_FIXES_LETTER.get(chars[2], chars[2])
    for i in range(4, len(chars)):
        chars[i] = OCR_FIXES_DIGIT.get(chars[i], chars[i])
    plate = "".join(chars)
    return plate if PLATE_PATTERN.match(plate) else None


class PaddlePlateReader:
    """PaddleOCR text detection + CRNN/CTC recognition on the vehicle crop (enabled by ``TL_ENABLE_OCR``)."""

    def __init__(self) -> None:
        from paddleocr import PaddleOCR

        self.ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)

    def read(self, crop: np.ndarray) -> tuple[str, float] | None:
        result = self.ocr.ocr(crop, cls=False) or []
        lines = [line for page in result if page for line in page]
        if not lines:
            return None
        # Two-line Vietnamese plates: order text boxes top-to-bottom, then left-to-right.
        lines.sort(key=lambda item: (round(min(p[1] for p in item[0]) / 12), min(p[0] for p in item[0])))
        text = "".join(item[1][0] for item in lines)
        conf = float(np.mean([item[1][1] for item in lines]))
        plate = normalise_vn_plate(text)
        return (plate, conf) if plate else None
