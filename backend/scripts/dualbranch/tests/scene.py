"""A painted street: the detector recognises objects by colour and shape, so a video file runs through the whole pipeline
without a neural network. Wide boxes are cars, tall ones motorbikes, one shade of red is a rider."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fakes import DIM

from dualbranch_overlay import ingest
from dualbranch_overlay.encoders import BranchEncoders
from trafficlens.ai.engine import InferenceEngine, TrackerFactory

RGB = {"red": (220, 20, 20), "blue": (20, 40, 220), "white": (250, 250, 250), "green": (20, 200, 40)}
RIDER = (170, 20, 75)
WORDS = {"đỏ": "red", "red": "red", "xanh": "blue", "blue": "blue", "trắng": "white", "white": "white", "green": "green"}
SIZE = (960, 540)


@dataclass
class Painted:
    colour: str
    x: float  # left edge at t = 0
    y: float
    w: float
    h: float
    speed: float = 0.0  # px/s to the right
    rider: bool = False
    since: float = 0.0  # seconds
    until: float = 1e9

    def at(self, t: float) -> tuple[int, int, int, int]:
        x = round(self.x + self.speed * t)
        return x, round(self.y), x + round(self.w), round(self.y + self.h)


def paint(objects: list[Painted], t: float) -> np.ndarray:
    image = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    for o in objects:
        if o.since <= t < o.until:
            x1, y1, x2, y2 = o.at(t)
            cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), RGB[o.colour][::-1], -1)
            if o.rider:  # 2/3 of the width, from above the motorbike down to 2/3 of its height
                dx, dy = round(o.w / 6), round(o.h / 3)
                cv2.rectangle(image, (x1 + dx, y1 - dy), (x2 - 1 - dx, y1 + 2 * dy), RIDER[::-1], -1)
    return image


def write(path: Path, objects: list[Painted], seconds: int, fps: int = 10) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    for i in range(seconds * fps):
        writer.write(paint(objects, i / fps))
    writer.release()
    return path


class PaintedDetector:
    def detect(self, image):
        out = []
        for colour in (*RGB.values(), RIDER):
            low, high = (np.clip(np.array(colour[::-1]) + d, 0, 255).astype(np.uint8) for d in (-24, 24))
            mask = cv2.inRange(image, low, high)
            for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(contour)
                if w * h < 400:
                    continue
                cls = "person" if colour == RIDER else "car" if w > h else "motorcycle"
                out.append((cls, 0.9, (float(x), float(y), float(x + w), float(y + h))))
        return out


def vector(rgb) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[:3], v[3] = np.asarray(rgb, dtype=np.float32) / 255 - 0.5, 0.2
    return v / np.linalg.norm(v)


class PaintEmbedder:
    """Images: their mean colour. Texts: the colour they name, or grey."""

    def embed_images(self, images):
        out = []
        for image in images:
            pixels = image.reshape(-1, 3)
            bright = pixels[pixels.max(axis=1) > 60]
            out.append(vector((bright if len(bright) else pixels).mean(axis=0)[::-1]))
        return np.stack(out)

    def embed_texts(self, texts):
        return np.stack([vector(next((RGB[c] for w, c in WORDS.items() if w in t.lower()), (128, 128, 128))) for t in texts])

    embed_prompts = embed_texts


def make_engine(settings, encoders: BranchEncoders | None = None, fps: int = 2) -> InferenceEngine:
    embedder = PaintEmbedder()
    engine = InferenceEngine(PaintedDetector(), embedder, embedder, TrackerFactory(fps, 3.0))
    engine.dual_encoders = encoders or BranchEncoders(embedder, settings.encoder_dir, settings.encoder_dim, settings.rider_enlarge)
    return ingest.install_encoders(engine, engine.dual_encoders)
