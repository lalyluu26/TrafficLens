"""Deterministic stand-ins for the neural models, so the whole pipeline runs in unit tests.

The real ByteTrack tracker, aggregation, storage, vector index and API code are exercised; only YOLO and
CLIP are replaced: the fake detector finds bright blobs, the fake embedders encode mean colour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from trafficlens.ai.engine import InferenceEngine, TrackerFactory

COLOR_RGB = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "gray": (128, 128, 128),
    "silver": (192, 192, 192),
    "red": (220, 20, 20),
    "blue": (20, 40, 220),
    "green": (20, 200, 40),
    "yellow": (240, 220, 20),
    "orange": (250, 140, 0),
    "brown": (120, 70, 20),
}
DIM = 512


def _vec(rgb: tuple[float, float, float]) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[:3] = (np.array(rgb, dtype=np.float32) / 255.0) - 0.5
    v[3] = 0.3
    return v / np.linalg.norm(v)


class BlobDetector:
    """Every bright region larger than 400 px² is a vehicle; wide ones are trucks, others cars."""

    def detect(self, image: np.ndarray):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 400:
                continue
            out.append(("truck" if w > 1.5 * h else "car", 0.9, (float(x), float(y), float(x + w), float(y + h))))
        return out


class ColorEmbedder:
    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        out = []
        for img in images:
            pixels = img.reshape(-1, 3)
            bright = pixels[pixels.max(axis=1) > 40]  # ignore the dark road around the vehicle
            out.append(_vec(tuple((bright if len(bright) else pixels).mean(axis=0)[::-1])))
        return np.stack(out)

    def embed_prompts(self, prompts: list[str]) -> np.ndarray:
        out = []
        for prompt in prompts:
            name = next((c for c in COLOR_RGB if f" {c} " in f" {prompt} "), "gray")
            out.append(_vec(COLOR_RGB[name]))
        return np.stack(out)


class ColorTextEmbedder:
    WORDS = {"trắng": "white", "trang": "white", "white": "white", "đỏ": "red", "red": "red", "xanh": "blue"}

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = []
        for text in texts:
            name = next((c for w, c in self.WORDS.items() if w in text.lower()), "white")
            out.append(_vec(COLOR_RGB[name]))
        return np.stack(out)


def make_engine(fps: int = 2) -> InferenceEngine:
    return InferenceEngine(BlobDetector(), ColorEmbedder(), ColorTextEmbedder(), TrackerFactory(fps, 3.0))


class EngineAi:
    """``AiBackend`` calling the engine in-process instead of over HTTP."""

    def __init__(self, engine: InferenceEngine) -> None:
        self.engine = engine
        self.healthy = True

    def detect(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self.engine.detect(frames)

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        return self.engine.embed_text(texts)

    def embed_image(self, image_b64: str) -> list[float]:
        return self.engine.embed_image(image_b64)

    def describe_image(self, image_b64: str, target=None) -> dict[str, Any]:
        return self.engine.describe_image(image_b64, target)

    def release_run(self, run_id: str) -> None:
        self.engine.release(run_id)

    def health(self) -> bool:
        return self.healthy


def write_video(path: Path, seconds: int, color_bgr=(255, 255, 255), fps: int = 10, size=(640, 360)) -> Path:
    """A white box crossing the frame left → right (one vehicle per video)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    w, h = size
    total = seconds * fps
    for i in range(total):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x = int(40 + (w - 240) * i / max(total - 1, 1))
        cv2.rectangle(frame, (x, 140), (x + 150, 220), color_bgr, -1)
        writer.write(frame)
    writer.release()
    return path
