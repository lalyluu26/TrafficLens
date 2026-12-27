"""ViCLIP-OT adapters with the interface of trafficlens.ai.models (embed_images / embed_prompts / embed_texts).

ViCLIP-OT: DINOv3 ViT-B/16 image tower + Vietnamese SBERT (PhoBERT) text tower, 768-D, trained on full scenes
of UIT-OpenViIC. Captions are fed raw (no word segmentation), as in its own evaluation.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from trafficlens.domain.vocabulary import COLOR_LABELS_VI, COLOR_PROMPTS, COLORS, IMAGE_TYPE_PROMPTS, PERSON_COLOR_PROMPTS

from .config import ViclipSettings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
# One forward pass at a time per process: encode_image/encode_text toggle the module's training flag.
infer_lock = threading.Lock()
_models: dict[tuple[str, str], object] = {}


def load_model(settings: ViclipSettings):
    """One model per (name, revision) and process; loaded from the HF cache (HF_HOME) or the Hub."""
    key = (settings.model, settings.revision)
    with _lock:
        if key not in _models:
            from transformers import AutoModel

            logger.info("Loading %s@%s", settings.model, settings.revision[:7])
            _models[key] = AutoModel.from_pretrained(settings.model, revision=settings.revision, trust_remote_code=True).eval()
        return _models[key]


# The engine asks for the English colour prompts of trafficlens.domain.vocabulary; ViCLIP-OT only reads
# Vietnamese, so they are translated here (TL_VICLIP_COLOR=viclip). Anything else passes unchanged.
VI_PROMPTS: dict[str, str] = {
    **{COLOR_PROMPTS[c]: f"một chiếc xe màu {COLOR_LABELS_VI[c]}" for c in COLORS},
    **{PERSON_COLOR_PROMPTS[c]: f"một người mặc quần áo màu {COLOR_LABELS_VI[c]}" for c in COLORS},
    **{IMAGE_TYPE_PROMPTS[c]: text for c, text in {
        "car": "một chiếc ô tô", "truck": "một chiếc xe tải", "bus": "một chiếc xe buýt",
        "motorcycle": "một chiếc xe máy", "bicycle": "một chiếc xe đạp", "person": "một người",
        "background": "một con đường vắng không có xe và người", "unknown": "một vật thể không nhận dạng được",
    }.items()},
}


class ViclipImageEmbedder:
    def __init__(self, settings: ViclipSettings, model=None) -> None:
        self.model = model if model is not None else load_model(settings)
        self.batch_size = settings.batch_size

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        pil = [Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])) for img in images]  # BGR → RGB
        with infer_lock:
            out = self.model.encode_image(pil, batch_size=self.batch_size, normalize=True)
        return np.asarray(out, dtype=np.float32).reshape(len(images), -1)

    def embed_prompts(self, prompts: list[str]) -> np.ndarray:
        return embed_texts(self.model, [VI_PROMPTS.get(p, p) for p in prompts], self.batch_size)


class ViclipTextEmbedder:
    def __init__(self, settings: ViclipSettings, model=None) -> None:
        self.model = model if model is not None else load_model(settings)
        self.batch_size = settings.batch_size

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return embed_texts(self.model, texts, self.batch_size)


def embed_texts(model, texts: list[str], batch_size: int) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    with infer_lock:
        out = model.encode_text(list(texts), batch_size=batch_size, normalize=True)
    return np.asarray(out, dtype=np.float32).reshape(len(texts), -1)
