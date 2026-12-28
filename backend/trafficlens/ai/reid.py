"""Fine-tuned vehicle re-identification backbones integrated from ``another project/master``.

The checkpoints in ``backend/models`` use torchreid's ``osnet_x1_0`` / ``mobilenetv2_x1_0``
definitions and DeepSORT-realtime's ``MobileNetV2_bottle`` definition.  The architectures are
kept here (without a runtime dependency on the old ``torchreid`` package) so the exact weights
stored in this repository can be loaded on PyTorch 2.x and on Kaggle/offline machines.

All models expose a L2-normalised appearance vector:
  * ``osnet_x1_0``          → 512 dims
  * ``mobilenetv2_x1_0``    → 1280 dims
  * ``mobilenetv2_bottle``  → 1280 dims (``embedding_model.pth`` / bottleneck weights)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

REID_FEATURE_DIMS: dict[str, int] = {
    "osnet_x1_0": 512,
    "mobilenetv2_x1_0": 1280,
    "mobilenetv2_bottle": 1280,
}
REID_DEFAULT_WEIGHTS: dict[str, str] = {
    "osnet_x1_0": "models/osnet_x1_0_mytrained.pth",
    "mobilenetv2_x1_0": "models/mobilenetv2_x1_0_mytrained.pth",
    "mobilenetv2_bottle": "models/embedding_model.pth",
}


def canonical_reid_model(model_name: str, weights_path: str = "") -> str:
    """Normalise a model name; infer it from the checkpoint filename when omitted."""
    text = (model_name or "").strip().lower().replace("-", "_")
    if text in REID_FEATURE_DIMS:
        return text
    if "osnet" in text or "osnet" in weights_path.lower():
        return "osnet_x1_0"
    if "bottle" in text or "embedding_model" in weights_path.lower() or "bottleneck" in weights_path.lower():
        return "mobilenetv2_bottle"
    if "mobilenet" in text or "mobilenet" in weights_path.lower():
        return "mobilenetv2_x1_0"
    raise ValueError(
        f"Unknown Re-ID model {model_name!r}. Choose osnet_x1_0, mobilenetv2_x1_0 or mobilenetv2_bottle."
    )


def reid_feature_dim(model_name: str, weights_path: str = "") -> int:
    return REID_FEATURE_DIMS[canonical_reid_model(model_name, weights_path)]


def _build_model_classes():
    """Import torch lazily so non-AI API/simulator processes do not need torch installed."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ConvLayer(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1, IN=False):
            super().__init__()
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False, groups=groups
            )
            self.bn = nn.InstanceNorm2d(out_channels, affine=True) if IN else nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1(nn.Module):
        def __init__(self, in_channels, out_channels, stride=1, groups=1):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False, groups=groups)
            self.bn = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):
        def __init__(self, in_channels, out_channels, stride=1):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(out_channels)

        def forward(self, x):
            return self.bn(self.conv(x))

    class LightConv3x3(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
            self.conv2 = nn.Conv2d(
                out_channels, out_channels, 3, stride=1, padding=1, bias=False, groups=out_channels
            )
            self.bn = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class ChannelGate(nn.Module):
        def __init__(self, in_channels, num_gates=None, return_gates=False, gate_activation="sigmoid", reduction=16, layer_norm=False):
            super().__init__()
            num_gates = in_channels if num_gates is None else num_gates
            self.return_gates = return_gates
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, 1, bias=True, padding=0)
            self.norm1 = nn.LayerNorm((in_channels // reduction, 1, 1)) if layer_norm else None
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Conv2d(in_channels // reduction, num_gates, 1, bias=True, padding=0)
            if gate_activation == "sigmoid":
                self.gate_activation = nn.Sigmoid()
            elif gate_activation == "relu":
                self.gate_activation = nn.ReLU(inplace=True)
            elif gate_activation == "linear":
                self.gate_activation = None
            else:
                raise RuntimeError(f"Unknown gate activation: {gate_activation}")

        def forward(self, x):
            gates = self.global_avgpool(x)
            gates = self.fc1(gates)
            if self.norm1 is not None:
                gates = self.norm1(gates)
            gates = self.fc2(self.relu(gates))
            if self.gate_activation is not None:
                gates = self.gate_activation(gates)
            return gates if self.return_gates else x * gates

    class OSBlock(nn.Module):
        def __init__(self, in_channels, out_channels, IN=False, bottleneck_reduction=4, **kwargs):
            super().__init__()
            mid_channels = out_channels // bottleneck_reduction
            self.conv1 = Conv1x1(in_channels, mid_channels)
            self.conv2a = LightConv3x3(mid_channels, mid_channels)
            self.conv2b = nn.Sequential(
                LightConv3x3(mid_channels, mid_channels), LightConv3x3(mid_channels, mid_channels)
            )
            self.conv2c = nn.Sequential(
                LightConv3x3(mid_channels, mid_channels),
                LightConv3x3(mid_channels, mid_channels),
                LightConv3x3(mid_channels, mid_channels),
            )
            self.conv2d = nn.Sequential(
                LightConv3x3(mid_channels, mid_channels),
                LightConv3x3(mid_channels, mid_channels),
                LightConv3x3(mid_channels, mid_channels),
                LightConv3x3(mid_channels, mid_channels),
            )
            self.gate = ChannelGate(mid_channels)
            self.conv3 = Conv1x1Linear(mid_channels, out_channels)
            self.downsample = Conv1x1Linear(in_channels, out_channels) if in_channels != out_channels else None
            self.IN = nn.InstanceNorm2d(out_channels, affine=True) if IN else None

        def forward(self, x):
            identity = x
            x1 = self.conv1(x)
            x2 = self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1)) + self.gate(self.conv2c(x1)) + self.gate(self.conv2d(x1))
            x3 = self.conv3(x2)
            if self.downsample is not None:
                identity = self.downsample(identity)
            return F.relu(self.IN(x3 + identity) if self.IN is not None else x3 + identity)

    class OSNet(nn.Module):
        def __init__(self, num_classes, blocks, layers, channels, feature_dim=512, IN=False, **kwargs):
            super().__init__()
            self.feature_dim = feature_dim
            self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3, IN=IN)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = self._make_layer(blocks[0], layers[0], channels[0], channels[1], True, IN)
            self.conv3 = self._make_layer(blocks[1], layers[1], channels[1], channels[2], True)
            self.conv4 = self._make_layer(blocks[2], layers[2], channels[2], channels[3], False)
            self.conv5 = Conv1x1(channels[3], channels[3])
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = self._construct_fc_layer(feature_dim, channels[3])
            self.classifier = nn.Linear(self.feature_dim, num_classes)

        @staticmethod
        def _make_layer(block, layer, in_channels, out_channels, reduce_spatial_size, IN=False):
            layers = [block(in_channels, out_channels, IN=IN)]
            layers.extend(block(out_channels, out_channels, IN=IN) for _ in range(1, layer))
            if reduce_spatial_size:
                layers.append(nn.Sequential(Conv1x1(out_channels, out_channels), nn.AvgPool2d(2, stride=2)))
            return nn.Sequential(*layers)

        def _construct_fc_layer(self, fc_dims, input_dim):
            layers = [nn.Linear(input_dim, fc_dims), nn.BatchNorm1d(fc_dims), nn.ReLU(inplace=True)]
            self.feature_dim = fc_dims
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.conv1(x))
            x = self.conv5(self.conv4(self.conv3(self.conv2(x))))
            x = self.global_avgpool(x).flatten(1)
            return self.fc(x) if self.fc is not None else x

    class ConvBlock(nn.Module):
        def __init__(self, in_c, out_c, k, s=1, p=0, g=1):
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False, groups=g)
            self.bn = nn.BatchNorm2d(out_c)

        def forward(self, x):
            return F.relu6(self.bn(self.conv(x)))

    class Bottleneck(nn.Module):
        def __init__(self, in_channels, out_channels, expansion_factor, stride=1):
            super().__init__()
            mid_channels = in_channels * expansion_factor
            self.use_residual = stride == 1 and in_channels == out_channels
            self.conv1 = ConvBlock(in_channels, mid_channels, 1)
            self.dwconv2 = ConvBlock(mid_channels, mid_channels, 3, stride, 1, g=mid_channels)
            self.conv3 = nn.Sequential(
                nn.Conv2d(mid_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels)
            )

        def forward(self, x):
            out = self.conv3(self.dwconv2(self.conv1(x)))
            return x + out if self.use_residual else out

    class MobileNetV2(nn.Module):
        def __init__(self, num_classes, width_mult=1, **kwargs):
            super().__init__()
            self.in_channels = int(32 * width_mult)
            self.feature_dim = int(1280 * width_mult) if width_mult > 1 else 1280
            self.conv1 = ConvBlock(3, self.in_channels, 3, s=2, p=1)
            self.conv2 = self._make_layer(Bottleneck, 1, int(16 * width_mult), 1, 1)
            self.conv3 = self._make_layer(Bottleneck, 6, int(24 * width_mult), 2, 2)
            self.conv4 = self._make_layer(Bottleneck, 6, int(32 * width_mult), 3, 2)
            self.conv5 = self._make_layer(Bottleneck, 6, int(64 * width_mult), 4, 2)
            self.conv6 = self._make_layer(Bottleneck, 6, int(96 * width_mult), 3, 1)
            self.conv7 = self._make_layer(Bottleneck, 6, int(160 * width_mult), 3, 2)
            self.conv8 = self._make_layer(Bottleneck, 6, int(320 * width_mult), 1, 1)
            self.conv9 = ConvBlock(self.in_channels, self.feature_dim, 1)
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = None
            self.classifier = nn.Linear(self.feature_dim, num_classes)

        def _make_layer(self, block, t, c, n, s):
            layers = [block(self.in_channels, c, t, s)]
            self.in_channels = c
            layers.extend(block(self.in_channels, c, t) for _ in range(1, n))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.conv9(self.conv8(self.conv7(self.conv6(self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x)))))))))
            return self.global_avgpool(x).flatten(1)

    class MobileNetV2Bottle(nn.Module):
        """DeepSORT-realtime ``mobilenetv2_bottle`` architecture (1280-d bottleneck)."""

        def __init__(self, input_size=224, width_mult=1.0, num_classes=43):
            super().__init__()
            assert input_size % 32 == 0
            input_channel = int(32 * width_mult)
            last_channel = int(1280 * width_mult) if width_mult > 1.0 else 1280
            def conv_bn(inp, oup, stride):
                return nn.Sequential(
                    nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(oup),
                    nn.ReLU6(inplace=True),
                )

            def conv_1x1_bn(inp, oup):
                return nn.Sequential(
                    nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                    nn.ReLU6(inplace=True),
                )

            features = [conv_bn(3, input_channel, 2)]
            settings = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]
            for t, c, n, s in settings:
                output_channel = int(c * width_mult)
                for i in range(n):
                    features.append(_BottleBlock(input_channel, output_channel, t, s if i == 0 else 1))
                    input_channel = output_channel
            features.append(conv_1x1_bn(input_channel, last_channel))
            self.features = nn.Sequential(*features)
            self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(last_channel, num_classes))

        def forward(self, x, return_feature=False):
            x = self.features(x).mean(3).mean(2)
            return x if return_feature else self.classifier(x)

    def _BottleBlock(inp, oup, expand_ratio, stride):
        hidden_dim = round(inp * expand_ratio)
        use_res = stride == 1 and inp == oup
        if expand_ratio == 1:
            conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup),
            )
        else:
            conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup),
            )

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = conv

            def forward(self, x):
                return x + self.conv(x) if use_res else self.conv(x)

        return Block()

    return OSNet, MobileNetV2, MobileNetV2Bottle, OSBlock


def _load_checkpoint(path: Path):
    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        logger.info("Checkpoint %s uses legacy pickle format; loading with weights_only=False", path.name)
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise ValueError(f"Unsupported Re-ID checkpoint format: {path}")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in obj.items()}


def load_reid_backbone(model_name: str, weights_path: str | Path):
    """Build the torchreid-compatible backbone and load the fine-tuned checkpoint."""
    import torch

    model_name = canonical_reid_model(model_name, str(weights_path))
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Re-ID weights not found: {path}")
    state = _load_checkpoint(path)
    OSNet, MobileNetV2, MobileNetV2Bottle, OSBlock = _build_model_classes()

    if model_name == "osnet_x1_0":
        classifier_key = "classifier.weight"
        num_classes = int(state[classifier_key].shape[0]) if classifier_key in state else 1
        model = OSNet(num_classes, blocks=[OSBlock, OSBlock, OSBlock], layers=[2, 2, 2], channels=[64, 256, 384, 512], feature_dim=512)
    elif model_name == "mobilenetv2_x1_0":
        classifier_key = "classifier.weight"
        num_classes = int(state[classifier_key].shape[0]) if classifier_key in state else 1
        model = MobileNetV2(num_classes, width_mult=1)
    else:
        classifier_key = "classifier.1.weight"
        num_classes = int(state[classifier_key].shape[0]) if classifier_key in state else 1
        model = MobileNetV2Bottle(input_size=224, width_mult=1.0, num_classes=num_classes)

    expected = model.state_dict()
    filtered = {
        key: value for key, value in state.items()
        if key in expected and tuple(expected[key].shape) == tuple(value.shape)
    }
    missing = [
        key for key in expected
        if key not in filtered and not key.startswith("classifier.") and ".classifier." not in key
    ]
    if missing:
        raise ValueError(f"Re-ID checkpoint {path.name} does not match {model_name}; missing {missing[:5]}")
    model.load_state_dict(filtered, strict=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    logger.info("Loaded Re-ID %s weights from %s (%s dims, %s/%s tensors)", model_name, path, REID_FEATURE_DIMS[model_name], len(filtered), len(expected))
    return model, REID_FEATURE_DIMS[model_name], model_name


class ReIDEmbedder:
    """Batch image embedder backed by one of the fine-tuned vehicle Re-ID backbones."""

    def __init__(self, model_name: str, weights_path: str, device: str = "cpu") -> None:
        import torch

        self.device = torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
        self.model, self.dim, self.model_name = load_reid_backbone(model_name, weights_path)
        self._is_bottle = self.model_name == "mobilenetv2_bottle"
        self.model.to(self.device)
        from torchvision import transforms as T

        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def embed_images(self, images: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Embed BGR numpy crops → L2-normalised ``(N, dim)`` float32 matrix."""
        import torch
        from PIL import Image

        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        tensors = []
        for image in images:
            if image is None or getattr(image, "size", 0) == 0:
                image = np.zeros((32, 16, 3), dtype=np.uint8)
            rgb = image[:, :, ::-1]  # OpenCV BGR → RGB (torchreid FeatureExtractor expects RGB PIL)
            tensors.append(self.transform(Image.fromarray(np.ascontiguousarray(rgb))))
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(tensors), max(1, batch_size)):
                batch = torch.stack(tensors[start : start + batch_size]).to(self.device)
                features = self.model(batch, return_feature=True) if self._is_bottle else self.model(batch)
                features = torch.nn.functional.normalize(features.float(), dim=1)
                outputs.append(features.cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)

    def embed_prompts(self, prompts: list[str]) -> np.ndarray:
        raise NotImplementedError("A Re-ID model only embeds vehicle crops; colour prompts use CLIP.")
