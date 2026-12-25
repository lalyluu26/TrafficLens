"""The two networks. Shared by ../training (Kaggle) and by the AI worker, so both build and feed them the same way.

CarEncoder   dual-stream CLIP after HCMIU-CVIP (CVPRW 2023): the whole frame ("scene", global) and the vehicle ("crop",
             local) go through one CLIP image encoder; three pairs of heads compare scene, crop and both merged
             ("joint") with the text. Differences from the released code: 512-D heads instead of 2048-D (the vectors
             live in Qdrant), CLIP's own normalisation.
MotoEncoder  after AANet (MAPR 2023): EfficientNetV2-S, parallel atrous convolutions and self-attention. The full text
             of AANet is not public: the block sizes below are choices of this project.

Both checkpoints are plain dictionaries that load with ``weights_only=True`` and need no download.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FORMAT = 1
CLIP_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
IMAGENET_NORM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP_NAME = "openai/clip-vit-base-patch32"
TEXT_LENGTH = 77


def to_batch(images: Sequence[np.ndarray], size: int, norm: tuple[tuple[float, ...], tuple[float, ...]]) -> torch.Tensor:
    """RGB uint8 images of any size → normalised (n, 3, size, size). The aspect ratio is not kept, as in both papers."""
    batch = [
        F.interpolate(torch.from_numpy(np.ascontiguousarray(i)).permute(2, 0, 1)[None].float(), size=(size, size),
                      mode="bilinear", antialias=True, align_corners=False)
        for i in images
    ]
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in norm)
    return (torch.cat(batch) / 255 - mean) / std


# ------------------------------------------------------------------------------------------------------------- cars
class CarEncoder(nn.Module):
    kind = "car"
    size, norm = 224, CLIP_NORM

    def __init__(self, clip: nn.Module, dim: int = 512) -> None:
        super().__init__()
        width = clip.config.projection_dim
        self.clip = clip
        self.image_scene, self.image_crop = nn.Linear(width, dim), nn.Linear(width, dim)
        self.text_scene, self.text_crop = (nn.Sequential(nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, dim)) for _ in range(2))
        self.image_joint = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.BatchNorm1d(2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.text_joint = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.LayerNorm(2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        """CLIP features; the worker computes those of a frame once for all its vehicles."""
        return self.clip.visual_projection(self.clip.vision_model(pixel_values=pixels).pooler_output)

    def encode_images(self, scene: torch.Tensor, crop: torch.Tensor) -> dict[str, torch.Tensor]:
        """From :meth:`features` of the frame and of the crop to unit vectors."""
        s, c = self.image_scene(scene), self.image_crop(crop)
        joint = self.image_joint(torch.cat([s, c], dim=1))
        return {"scene": F.normalize(s, dim=1), "crop": F.normalize(c, dim=1), "joint": F.normalize(joint, dim=1)}

    def encode_texts(self, ids: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        t = self.clip.text_projection(self.clip.text_model(input_ids=ids, attention_mask=mask).pooler_output)
        s, c = self.text_scene(t), self.text_crop(t)
        joint = self.text_joint(torch.cat([s, c], dim=1))
        return {"scene": F.normalize(s, dim=1), "crop": F.normalize(c, dim=1), "joint": F.normalize(joint, dim=1)}

    def forward(self, scene: torch.Tensor, crop: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor):
        both = self.features(torch.cat([scene, crop]))
        return self.encode_images(*both.chunk(2)), self.encode_texts(ids, mask)

    def config(self) -> dict[str, Any]:
        return {"dim": self.image_crop.out_features, "clip": self.clip.config.to_dict()}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> CarEncoder:
        from transformers import CLIPConfig, CLIPModel

        return cls(CLIPModel(CLIPConfig.from_dict(config["clip"])), config["dim"])


def tokenize(tokenizer: Any, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """``tokenizer``: a ``tokenizers.Tokenizer`` (its JSON travels in the checkpoint)."""
    end = tokenizer.token_to_id("<|endoftext|>")
    rows = [tokenizer.encode(t).ids for t in texts]
    rows = [r if len(r) <= TEXT_LENGTH else [*r[: TEXT_LENGTH - 1], end] for r in rows]
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [end] * (width - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
    return ids, mask


# -------------------------------------------------------------------------------------------------------- motorbikes
class MultiAtrous(nn.Module):
    """The same features seen with several receptive fields: 3×3 convolutions with growing dilation, added to the input."""

    def __init__(self, channels: int, hidden: int, rates: Sequence[int]) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=r, dilation=r, bias=False), nn.BatchNorm2d(hidden), nn.SiLU())
            for r in rates
        )
        self.merge = nn.Sequential(nn.Conv2d(hidden * len(rates), channels, 1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.merge(torch.cat([b(x) for b in self.branches], dim=1)))


class SelfAttention(nn.Module):
    """Every position of the feature map looks at all others (helmet ↔ wheel ↔ rider's clothes)."""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        out, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return x + out.transpose(1, 2).reshape(n, c, h, w)


class MotoEncoder(nn.Module):
    kind = "moto"
    size, norm = 256, IMAGENET_NORM

    def __init__(self, dim: int = 512, channels: int = 512, rates: Sequence[int] = (1, 2, 3), heads: int = 8, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

        self._config = {"dim": dim, "channels": channels, "rates": list(rates), "heads": heads}
        # Without the last 1×1 expansion: 256 channels at stride 32, 8×8 for a 256×256 crop.
        self.backbone = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None).features[:-1]
        self.expand = nn.Sequential(nn.Conv2d(256, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.SiLU())
        self.atrous = MultiAtrous(channels, channels // 4, rates)
        self.attention = SelfAttention(channels, heads)
        self.power = nn.Parameter(torch.tensor(3.0))  # GeM pooling
        self.neck = nn.BatchNorm1d(channels)
        self.project = nn.Linear(channels, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.attention(self.atrous(self.expand(self.backbone(x))))
        with torch.autocast(x.device.type, enabled=False):  # powers of small numbers underflow in fp16
            p = self.power.clamp(1.0, 8.0)
            pooled = f.float().clamp(min=1e-6).pow(p).mean(dim=(2, 3)).pow(1 / p)
        return F.normalize(self.project(self.neck(pooled)).float(), dim=1)

    def config(self) -> dict[str, Any]:
        return dict(self._config)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> MotoEncoder:
        return cls(**config)


# ------------------------------------------------------------------------------------------------------- checkpoints
KINDS = {"car": CarEncoder, "moto": MotoEncoder}


def save(path: Path, model: nn.Module, calibration: dict[str, float], metrics: dict[str, Any], **extra: Any) -> None:
    """``calibration``: text_low / text_high (cosine that counts as 0 / as 1) and reid_tau (KSE voting threshold)."""
    state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": FORMAT, "kind": model.kind, "config": model.config(), "state_dict": state,
                "calibration": {k: float(v) for k, v in calibration.items()}, "metrics": metrics, **extra}, path)


def load(path: Path, device: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """(model in eval mode, the rest of the checkpoint plus its ``id``)."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT or data.get("kind") not in KINDS:
        raise ValueError(f"{path} is not a checkpoint of scripts/dualbranch/training (format {FORMAT})")
    model = KINDS[data["kind"]].from_config(data["config"])
    state = data.pop("state_dict")
    missing, unexpected = model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()}, strict=False)
    wrong = [k for k in (*missing, *unexpected) if not k.endswith("position_ids")]  # a buffer in some transformers versions
    if wrong:
        raise ValueError(f"{path} does not fit the network: {wrong[:5]}")
    with open(path, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(fh.read()).hexdigest()
    data["id"] = f"{data['kind']}-{digest[:12]}"
    return model.to(device).eval(), data
