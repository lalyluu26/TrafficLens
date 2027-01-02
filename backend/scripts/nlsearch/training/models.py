"""The app's three frozen encoders, loaded one at a time through transformers (this computer has little free memory).

Same weights and same steps as sentence-transformers uses in the app: CLIP ViT-B/32 for pictures and English prompts,
clip-ViT-B-32-multilingual-v1 (DistilBERT, mean pooling, one dense layer) for questions. All vectors have length 1."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

CLIP = "openai/clip-vit-base-patch32"
MULTILINGUAL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
FILES = ["*.json", "*.txt", "*.safetensors", "1_Pooling/*", "2_Dense/*"]  # without the ONNX copies


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Pictures:
    def __init__(self) -> None:
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.model = CLIPVisionModelWithProjection.from_pretrained(CLIP).eval()
        self.processor = CLIPImageProcessor.from_pretrained(CLIP)

    def __call__(self, images: list) -> np.ndarray:
        """``images``: RGB pictures (PIL)."""
        import torch

        with torch.inference_mode():
            pixels = self.processor(images=images, return_tensors="pt")
            return unit(self.model(**pixels).image_embeds.numpy()).astype(np.float32)


class English:
    def __init__(self) -> None:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

        self.model = CLIPTextModelWithProjection.from_pretrained(CLIP).eval()
        self.tokenizer = CLIPTokenizerFast.from_pretrained(CLIP)

    def __call__(self, texts: list[str], batch: int = 64) -> np.ndarray:
        import torch

        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                out.append(self.model(**self.tokenizer(texts[i : i + batch], padding=True, return_tensors="pt")).text_embeds.numpy())
        return unit(np.concatenate(out)).astype(np.float32)


class Questions:
    def __init__(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, DistilBertModel

        folder = Path(snapshot_download(MULTILINGUAL, allow_patterns=FILES))
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = DistilBertModel.from_pretrained(folder).eval()
        dense = folder / "2_Dense"
        weights = load_file(dense / "model.safetensors") if (dense / "model.safetensors").exists() else torch.load(dense / "pytorch_model.bin", weights_only=True)
        if set(weights) != {"linear.weight"}:
            raise ValueError(f"Unexpected dense layer: {sorted(weights)}")
        self.dense = weights["linear.weight"]

    def __call__(self, texts: list[str], batch: int = 64) -> np.ndarray:
        import torch

        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                tokens = self.tokenizer(texts[i : i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
                tokens.pop("token_type_ids", None)
                hidden, mask = self.model(**tokens).last_hidden_state, tokens["attention_mask"][..., None]
                mean = (hidden * mask).sum(1) / mask.sum(1)
                out.append((mean @ self.dense.T).numpy())
        return unit(np.concatenate(out)).astype(np.float32)
