"""Runs both trainers on a CPU with small painted data, without any download: does the car branch learn, do
they continue, use two processes, and write files that the AI worker can load? Says nothing about quality on real data.

Needs torch, torchvision, transformers, tokenizers (not part of backend/.venv). The parts can run at the same time:

    python tests/smoke_training.py losses|car|moto|two

"two" needs Linux (PyTorch for Windows has no working gloo). The image of the AI worker has everything, from the root of the repo:

    MSYS_NO_PATHCONV=1 docker run --rm --network none --memory 3g --cpus 4 -v "$PWD/backend/scripts/dualbranch:/dual:ro" \\
        --entrypoint python trafficlens-ai -B /dual/tests/smoke_training.py two
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
import common  # noqa: E402
import train_car  # noqa: E402
import train_moto  # noqa: E402

from dualbranch_overlay import nets  # noqa: E402

COLOURS = {"red": (200, 30, 30), "blue": (30, 40, 200), "green": (20, 160, 40), "white": (240, 240, 240), "black": (15, 15, 15), "yellow": (230, 210, 30)}
KINDS = {"sedan": (40, 20), "bus": (90, 45), "van": (45, 40)}


def tiny_clip(folder: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import CLIPConfig, CLIPModel

    words = ["<unk>", *COLOURS, *KINDS, "go", "goes", "straight", "turn", "turns", "left", "right", "vehicle", "a", "stop", "<|startoftext|>", "<|endoftext|>"]
    vocabulary = {w: i for i, w in enumerate(words)}
    start, end = vocabulary["<|startoftext|>"], vocabulary["<|endoftext|>"]
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(single="<|startoftext|> $A <|endoftext|>", special_tokens=[("<|startoftext|>", start), ("<|endoftext|>", end)])
    size = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4}
    CLIPModel(CLIPConfig(text_config={**size, "vocab_size": len(words), "bos_token_id": start, "eos_token_id": end, "pad_token_id": end},
                         vision_config={**size, "image_size": 224, "patch_size": 32}, projection_dim=64)).save_pretrained(folder)
    tokenizer.save(str(folder / "tokenizer.json"))


def cityflow(root: Path, repeats: int = 4) -> None:
    """72 tracks: every colour × kind, ``repeats`` times, half of them turning left."""
    tracks = {}
    for colour, rgb in COLOURS.items():
        for kind, (w, h) in KINDS.items():
            for n in range(repeats):
                key, left = f"{colour}-{kind}-{n}", n % 2 == 1
                boxes, frames = [], []
                for k in range(40):
                    x, y = (20 + 5 * k, 100) if not left or k < 20 else (120, 100 - 4 * (k - 20))
                    boxes.append([x, y, w, h])
                    frames.append(f"./train/{key}/{k // 8 * 8:06d}.jpg")
                    if k % 8 == 0:
                        image = Image.new("RGB", (320, 180), (110 + 5 * n, 110, 110))
                        ImageDraw.Draw(image).rectangle((x, y, x + w, y + h), fill=rgb)
                        (root / frames[-1]).parent.mkdir(parents=True, exist_ok=True)
                        image.save(root / frames[-1], quality=95)
                action = "turns left" if left else "goes straight"
                tracks[key] = {"frames": frames, "boxes": boxes, "nl": [f"A {colour} {kind} {action}"] * 3}
    (root / "train_tracks.json").write_text(json.dumps(tracks))


def more(root: Path, vehicles: int = 12) -> None:
    rng = np.random.default_rng(0)
    for v in range(vehicles):
        low = rng.integers(0, 255, (4, 4, 3), dtype=np.uint8)
        for camera in (1, 2):
            for k in range(3):
                noisy = np.clip(low.astype(int) + rng.integers(-15, 15, low.shape), 0, 255).astype(np.uint8)
                path = root / ("train" if v < vehicles - 4 else "test") / f"{v:04d}" / f"c{camera}_{k}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(noisy).resize((96, 128), Image.Resampling.BICUBIC).save(path)


def run(*command: object, fails: bool = False, processes: int = 1) -> str:
    env = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "3", "HF_HUB_OFFLINE": "1"}
    launcher = ["-m", "torch.distributed.run", f"--nproc_per_node={processes}", "--master_addr=127.0.0.1", "--master_port=29511"] if processes > 1 else []
    done = subprocess.run([sys.executable, *launcher, *map(str, command)], cwd=TRAINING, env=env, capture_output=True, text=True, encoding="utf-8")
    if (done.returncode != 0) != fails:
        raise SystemExit(f"exit code {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-5000:]}")
    return done.stdout + done.stderr


def losses(_: Path) -> None:
    ids = torch.tensor([0, 0, 1, 1, 2, 2])
    good = torch.nn.functional.one_hot(ids, 8).float()
    bad = torch.nn.functional.normalize(torch.ones(6, 8), dim=1)
    nothing = torch.zeros(6, 6, dtype=torch.bool)
    scale = torch.tensor(20.0)
    assert common.info_nce(good, good, ids, nothing, scale) < common.info_nce(bad, bad, ids, nothing, scale)
    assert common.circle(good, ids, nothing) < 1e-3 < common.circle(bad, ids, nothing)
    assert common.sup_con(good, ids) < 1e-3 < common.sup_con(bad, ids)
    assert common.sup_con(good, torch.arange(6)) == 0  # nobody has a partner
    # by hand: two pairs, similarities 1 / 0.5
    x = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.5, 0.75**0.5], [0.5, 0.75**0.5]])
    expected = -np.log(np.exp(10) / (np.exp(10) + 2 * np.exp(5)))
    assert abs(float(common.sup_con(x, torch.tensor([0, 0, 1, 1]))) - expected) < 1e-5
    # an ignored pair changes nothing, whatever its similarity
    ignore = nothing.clone()
    ignore[0, 2] = ignore[2, 0] = True
    other = good.clone()
    other[2] = torch.nn.functional.normalize(good[0] * 5 + good[2], dim=0)
    assert torch.isfinite(common.info_nce(other, other, ids, ignore, scale))
    assert common.circle(other[[0, 1, 2]], torch.tensor([0, 0, 1]), ignore[:3, :3] | torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.bool)) == 0
    arc = common.ArcFace(8, 3)
    v = torch.nn.functional.normalize(torch.randn(6, 8), dim=1)
    plain = 30 * v @ torch.nn.functional.normalize(arc.weight, dim=1).T
    out = arc(v, ids)
    wrong = torch.ones(6, 3, dtype=torch.bool).scatter(1, ids[:, None], False)
    assert torch.allclose(out[wrong], plain[wrong], atol=1e-3) and (out[~wrong] < plain[~wrong]).all()
    first, ap = train_moto.rank_metrics(np.array([[0.9, 0.8, 0.7]]), np.array([[False, True, True]]))
    assert first[0] == 0 and abs(ap[0] - (1 / 2 + 2 / 3) / 2) < 1e-9
    tracks = {"a": {"nl": ["x", "y"], "nl_other_views": ["p", "q"]}, "b": {"nl": ["p", "q"], "nl_other_views": ["x", "y"]}, "c": {"nl": ["p", "z"], "nl_other_views": []}}
    number = train_car.vehicles_of(tracks)
    assert number["a"] == number["b"] != number["c"]
    train, held = train_car.split(tracks, number, 2, 0)
    assert set(train) | set(held) == set(tracks) and ("a" in held) == ("b" in held)


def car(folder: Path) -> None:
    tiny_clip(folder / "clip")
    cityflow(folder / "data")
    command = ["train_car.py", "--root", folder / "data", "--clip", folder / "clip", "--out", folder / "out", "--dim", 64, "--holdout", 18,
               "--epochs", 6, "--repeat", 8, "--batch", 27, "--lr", 2e-3, "--workers", 0, "--eval-frames", 3]
    first = run(*command, "--max-hours", 1e-6)
    assert "run the same command again" in first and "epoch 2/6" not in first, first
    second = run(*command)
    assert "continue after epoch 1 of 6" in second, second
    print(second)
    assert "other settings" in run(*[8 if v == 27 else v for v in command], fails=True)
    model, meta = nets.load(folder / "out/car_encoder.pt")
    metrics = meta["metrics"]
    chance = sum(1 / k for k in range(1, 19)) / 18
    assert metrics["Eq. 6"]["MRR"] > 2 * chance, (metrics, chance)
    assert metrics["+ Eq. 7"]["MRR"] >= metrics["Eq. 6"]["MRR"], metrics
    assert meta["calibration"]["text_low"] < meta["calibration"]["text_high"]
    from tokenizers import Tokenizer

    with torch.inference_mode():
        out = model.encode_texts(*nets.tokenize(Tokenizer.from_str(meta["tokenizer"]), ["red bus", "blue sedan turn left"]))
    assert out["joint"].shape == (2, 64)


def moto(folder: Path) -> None:
    more(folder / "data")
    print(run("train_moto.py", "index", "--root", folder / "data", "--csv", folder / "more.csv", "--pattern", r"(?P<split>train|test)/(?P<id>[^/]+)/(?P<camera>c\d+)_"))
    with open(folder / "more.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 72
    print(run("train_moto.py", "train", "--root", folder / "data", "--csv", folder / "more.csv", "--out", folder / "out", "--dim", 64,
              "--epochs", 2, "--p", 4, "--k", 2, "--scratch", "--workers", 0, "--eval-every", 1))
    model, meta = nets.load(folder / "out/moto_encoder.pt")
    assert {"R@1", "mAP", "camera_pairs", "reid"} <= set(meta["metrics"]) and set(meta["metrics"]["camera_pairs"]) == {"c1>c2", "c2>c1"}
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 256, 256)).shape == (1, 64)


def gradient_worker() -> None:
    """Two processes with half a batch each must get the gradient of one process with the whole batch."""
    run_ = common.Run()
    torch.manual_seed(0)
    layer, x, ids = torch.nn.Linear(6, 4), torch.randn(8, 6), torch.tensor([0, 0, 1, 1, 0, 1, 2, 2])

    def loss(v: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        v = torch.nn.functional.normalize(v, dim=1)
        nothing = torch.zeros(len(v), len(v), dtype=torch.bool)
        return common.sup_con(v, labels) + common.circle(v, labels, nothing) + common.info_nce(v, v.flip(1), labels, nothing, torch.tensor(5.0))

    whole = torch.autograd.grad(loss(layer(x), ids), layer.weight)[0]
    model, mine = torch.nn.parallel.DistributedDataParallel(layer), slice(4 * run_.rank, 4 * run_.rank + 4)
    loss(run_.gather(model(x[mine])), run_.gather(ids[mine])).backward()
    assert torch.allclose(layer.weight.grad, whole, atol=1e-5), (layer.weight.grad, whole)
    print("gradient equal")
    run_.close()


def two(folder: Path) -> None:
    assert run(Path(__file__).resolve(), "gradient", processes=2).count("gradient equal") == 2
    tiny_clip(folder / "clip")
    cityflow(folder / "data", repeats=2)
    print(run("train_car.py", "--root", folder / "data", "--clip", folder / "clip", "--out", folder / "out", "--dim", 32, "--holdout", 6,
              "--epochs", 2, "--repeat", 2, "--batch", 8, "--workers", 0, "--eval-frames", 2, processes=2))
    assert nets.load(folder / "out/car_encoder.pt")[1]["metrics"]["tracks"] == 6


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "gradient":
        gradient_worker()
    else:
        work = Path(tempfile.mkdtemp(prefix=f"dual_{part}_"))
        try:
            {"losses": losses, "car": car, "moto": moto, "two": two}[part](work)
            print(f"{part}: ok")
        finally:
            shutil.rmtree(work, ignore_errors=True)
