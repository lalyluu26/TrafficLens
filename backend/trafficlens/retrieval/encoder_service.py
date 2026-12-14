"""OpenCLIP server using the retrievalBaseline encoder protocol on CPU or CUDA."""
from __future__ import annotations

import base64
import hashlib
import io
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

from .identity import EXPECTED_SHA256, CHECKPOINT, DIMENSION, MODEL, validate_vector

def weights():
    path = os.getenv("ENCODER_CHECKPOINT_PATH")
    if not path:
        raise RuntimeError("ENCODER_CHECKPOINT_PATH must point to verified DFN5B weights")
    with Path(path).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != EXPECTED_SHA256:
            raise RuntimeError("Checkpoint SHA-256 differs from the DFN5B ingest receipt")
    return path


class Encoder:
    def __init__(self):
        import open_clip
        import torch

        self.device = os.getenv("TL_RETRIEVAL_DEVICE", "cpu")
        self.torch = torch
        self.lock = threading.Lock()
        path = weights()
        if self.device == "cpu":
            # Construct without allocating a second 3.95 GB copy. The official
            # checkpoint is a native OpenCLIP state dict, never use strict=False.
            torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
            with torch.device("meta"):
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    MODEL, pretrained=None, device="meta", precision="fp32")
            state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            self.model.load_state_dict(state, strict=True, assign=True)
            # Non-persistent causal mask isn't stored in the state dict.
            from types import SimpleNamespace
            from open_clip.transformer import TextTransformer
            self.model.attn_mask = TextTransformer.build_causal_mask(SimpleNamespace(num_pos=state["positional_embedding"].shape[0]))
            if any(x.is_meta for x in (*self.model.parameters(), *self.model.buffers())):
                raise RuntimeError("Uninitialized model tensor")
        else:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                MODEL, pretrained=path, device=self.device, precision="fp16")
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL)

    def encode(self, *, text=None, images=None):
        torch = self.torch
        with self.lock, torch.inference_mode(), torch.autocast("cuda", enabled=self.device.startswith("cuda"), dtype=torch.float16):
            if text is not None:
                features = self.model.encode_text(self.tokenizer([text]).to(self.device)).float()
            else:
                vectors = []
                for value in images:
                    try:
                        with Image.open(io.BytesIO(base64.b64decode(value, validate=True)),
                                        formats=["JPEG", "PNG", "WEBP"]) as image:
                            if image.width * image.height > 32_000_000:
                                raise ValueError("Image too large")
                            batch = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
                    except (ValueError, OSError, Image.DecompressionBombError) as exc:
                        raise HTTPException(422, "Invalid image") from exc
                    feature = self.model.encode_image(batch).float()
                    vectors.append(torch.nn.functional.normalize(feature, dim=-1))
                features = torch.cat(vectors, dim=0).mean(dim=0, keepdim=True)
            values = torch.nn.functional.normalize(features, dim=-1)[0].cpu().tolist()
            return validate_vector(values, DIMENSION)


@asynccontextmanager
async def lifespan(app):
    app.state.encoder = Encoder()
    app.state.encoder.encode(text="encoder readiness check")
    yield


app = FastAPI(title="TrafficLens OpenCLIP", lifespan=lifespan)
identity = {"model": MODEL, "checkpoint_sha256": EXPECTED_SHA256, "checkpoint": CHECKPOINT, "dimension": DIMENSION}


class TextBody(BaseModel):
    text: str = Field(pattern=r"\S", max_length=4096)
    request_id: str | None = None


class ImagesBody(BaseModel):
    images: list[str] = Field(min_length=1, max_length=6)
    request_id: str | None = None


@app.get("/health")
def health(request: Request):
    return {**identity, "status": "ready", "model_loaded": True, "device": request.app.state.encoder.device}


@app.post("/encode/text")
def encode_text(body: TextBody, request: Request):
    return {**identity, "request_id": body.request_id, "normalized": True,
            "embedding": request.app.state.encoder.encode(text=body.text)}


@app.post("/encode/images")
def encode_images(body: ImagesBody, request: Request):
    if sum(map(len, body.images)) > 16 * 1024 * 1024:
        raise HTTPException(413, "Image batch too large")
    return {**identity, "request_id": body.request_id, "normalized": True, "frames": len(body.images),
            "embedding": request.app.state.encoder.encode(images=body.images)}
