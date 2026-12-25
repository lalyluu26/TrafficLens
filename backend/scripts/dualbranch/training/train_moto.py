"""moto_encoder.pt: motorbike + rider crops, EfficientNetV2-S + multi-atrous convolutions + self-attention, SupCon + ArcFace,
trained on MoRe.

The folder names of MoRe could not be checked here, so the images are listed in a CSV file (path,id,camera,split). It can
be made from the paths with a regular expression, for example for train/0012/c3_000123.jpg:

    python train_moto.py index --root /kaggle/input/more --csv more.csv \\
        --pattern "(?P<split>train|test)/(?P<id>[^/]+)/(?P<camera>c\\d+)_"
    torchrun --nproc_per_node=2 train_moto.py train --root /kaggle/input/more --csv more.csv --out /kaggle/working/moto

The same command continues an interrupted training. Result: <out>/moto_encoder.pt → backend/data/dualbranch/.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from common import ArcFace, Run, fit, reid_tau, sup_con
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from dualbranch_overlay import nets

IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------------------------------------------------------------------- data
def make_index(root: Path, pattern: str, out: Path) -> None:
    rule, rows, unmatched = re.compile(pattern), [], []
    for path in sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() in IMAGES):
        m = rule.search(path)
        if m:
            rows.append((path, m["id"], m["camera"], "train" if m["split"].lower().startswith("train") else "test"))
        else:
            unmatched.append(path)
    if not rows:
        raise SystemExit(f"no image matches {pattern!r}; first paths: {unmatched[:3]}")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("path", "id", "camera", "split"), *rows])
    ids = {s: len({r[1] for r in rows if r[3] == s}) for s in ("train", "test")}
    print(f"{len(rows)} images, vehicles {ids} (MoRe: 1913 / 1914), cameras {sorted({r[2] for r in rows})}, {len(unmatched)} not matched {unmatched[:3]}")


def augment(image: np.ndarray, size: int) -> torch.Tensor:
    """MoRe, each with p = 0.5: brightness, flip, rotation, translation, zoom, random erasing. The strengths are choices of
    this project."""
    def chance() -> bool:
        return random.random() < 0.5

    if chance():
        image = np.clip(image * random.uniform(0.6, 1.4), 0, 255).astype(np.uint8)
    x = nets.to_batch([image], size, nets.MotoEncoder.norm)[0]
    if chance():
        x = x.flip(-1)
    angle = random.uniform(-10, 10) if chance() else 0.0
    shift = [int(random.uniform(-0.1, 0.1) * size) for _ in range(2)] if chance() else [0, 0]
    zoom = random.uniform(0.9, 1.1) if chance() else 1.0
    if angle or any(shift) or zoom != 1.0:
        x = TF.affine(x, angle, shift, zoom, [0.0, 0.0], interpolation=TF.InterpolationMode.BILINEAR)
    if chance():
        h, w = (int(size * random.uniform(0.1, 0.4)) for _ in range(2))
        top, left = random.randint(0, size - h), random.randint(0, size - w)
        x[:, top : top + h, left : left + w] = torch.randn(3, h, w)
    return x


class Crops(Dataset):
    def __init__(self, root: Path, rows: list[dict[str, str]], labels: list[int], train: bool) -> None:
        self.root, self.rows, self.labels, self.train = root, rows, labels, train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        with Image.open(self.root / self.rows[i]["path"]) as im:
            image = np.array(im.convert("RGB"))
        size = nets.MotoEncoder.size
        return augment(image, size) if self.train else nets.to_batch([image], size, nets.MotoEncoder.norm)[0], self.labels[i]


class PK:
    """Batches of P vehicles × K images. All processes shuffle alike and take different vehicles, so the gathered batch
    has world × P vehicles. K images of a vehicle come from as many cameras as possible."""

    def __init__(self, labels: list[int], cameras: list[str], p: int, k: int, run: Run, seed: int) -> None:
        self.p, self.k, self.run, self.seed, self.epoch = p, k, run, seed, 0
        self.images: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i, (label, camera) in enumerate(zip(labels, cameras, strict=True)):
            self.images[label][camera].append(i)

    def __len__(self) -> int:
        return len(self.images) // (self.p * self.run.world)

    def __iter__(self):
        rng = random.Random(f"{self.seed}/{self.epoch}")
        order = sorted(self.images)
        rng.shuffle(order)
        step = self.p * self.run.world
        for b in range(len(self)):
            mine = order[b * step : (b + 1) * step][self.run.rank :: self.run.world]
            yield [i for label in mine for i in self._pick(label, rng)]

    def _pick(self, label: int, rng: random.Random) -> list[int]:
        piles = [rng.sample(v, len(v)) for _, v in sorted(self.images[label].items())]
        rng.shuffle(piles)
        turns = [pile[n] for n in range(max(map(len, piles))) for pile in piles if n < len(pile)]
        return [turns[n % len(turns)] for n in range(self.k)]


# -------------------------------------------------------------------------------------------------- model, evaluation
class Trainer(nn.Module):
    def __init__(self, encoder: nets.MotoEncoder, classes: int) -> None:
        super().__init__()
        self.encoder, self.arc = encoder, ArcFace(encoder.project.out_features, classes)

    def forward(self, x: torch.Tensor, labels: torch.Tensor):
        v = self.encoder(x)
        with torch.autocast(x.device.type, enabled=False):
            return v, self.arc(v.float(), labels)


def loss_with(run: Run):
    def loss_of(model: nn.Module, batch: Any) -> torch.Tensor:
        x, labels = (v.to(run.device) for v in batch)
        v, logits = model(x, labels)
        with torch.autocast(run.device.type, enabled=False):
            return sup_con(run.gather(v.float()), run.gather(labels)) + F.cross_entropy(logits, labels)

    return loss_of


def rank_metrics(sim: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(is the best match right, average precision) per query; every query has a right image in the gallery."""
    hits = np.take_along_axis(right, np.argsort(-sim, axis=1, kind="stable"), axis=1)
    precision = hits.cumsum(axis=1) / np.arange(1, hits.shape[1] + 1)
    return hits[:, 0].astype(float), (precision * hits).sum(axis=1) / hits.sum(axis=1)


def evaluate_pairs(vectors: np.ndarray, ids: np.ndarray, cameras: np.ndarray) -> tuple[dict[str, Any], dict[str, float]]:
    """Every ordered pair of cameras that share vehicles: queries of one, all images of the other as gallery."""
    first, ap, pairs = [], [], {}
    same, different, rng = [], [], np.random.default_rng(0)
    for a in sorted(set(cameras)):
        for b in sorted(set(cameras) - {a}):
            q, g = np.flatnonzero((cameras == a) & np.isin(ids, ids[cameras == b])), np.flatnonzero(cameras == b)
            if not len(q):
                continue
            sim, right = vectors[q] @ vectors[g].T, ids[q][:, None] == ids[g][None]
            r1, precision = rank_metrics(sim, right)
            first.append(r1)
            ap.append(precision)
            pairs[f"{a}>{b}"] = {"R@1": round(float(r1.mean()), 4), "mAP": round(float(precision.mean()), 4), "queries": len(q)}
            same.append(sim[right])
            different.append(rng.choice(sim[~right], min(200_000, int((~right).sum())), replace=False))
    if not first:
        raise SystemExit("no vehicle of the test split is seen by two cameras: check the camera column of the CSV file")
    tau, detail = reid_tau(np.concatenate(same), np.concatenate(different))
    return {"R@1": float(np.concatenate(first).mean()), "mAP": float(np.concatenate(ap).mean()), "camera_pairs": pairs, "reid": detail}, {"reid_tau": tau}


# --------------------------------------------------------------------------------------------------------------- main
def train(args: argparse.Namespace) -> None:
    run = Run()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "test")}
    shared = {r["id"] for r in parts["train"]} & {r["id"] for r in parts["test"]}
    if shared:
        raise SystemExit(f"{len(shared)} vehicles are in both train and test, e.g. {sorted(shared)[:3]}")
    number: dict[str, int] = {}
    labels = [number.setdefault(r["id"], len(number)) for r in parts["train"]]
    run.log(f"{len(labels)} images of {len(number)} vehicles to train, {len(parts['test'])} test images, "
            f"images per camera {dict(Counter(r['camera'] for r in rows))}")

    encoder = run.main_first(lambda: nets.MotoEncoder(dim=args.dim, pretrained=not args.scratch))
    net = Trainer(encoder, len(number))
    if run.world > 1:  # main_first drew other random numbers in each process; DDP sends the weights of process 0
        torch.manual_seed(args.seed + 1 + run.rank)
    random.seed(args.seed + run.rank)

    sampler = PK(labels, [r["camera"] for r in parts["train"]], args.p, args.k, run, args.seed)
    if not len(sampler):
        raise SystemExit(f"{len(number)} vehicles are fewer than one batch of {args.p * run.world}")
    loader = DataLoader(Crops(args.root, parts["train"], labels, True), batch_sampler=sampler, num_workers=args.workers,
                        worker_init_fn=seed_worker, pin_memory=run.device.type == "cuda")
    test = Crops(args.root, parts["test"], [0] * len(parts["test"]), False)
    ids, cameras = (np.array([r[c] for r in parts["test"]]) for c in ("id", "camera"))

    def batches(epoch: int):
        sampler.epoch = epoch
        return loader

    def evaluate():
        vectors = np.concatenate([encoder(x.to(run.device)).cpu().numpy() for x, _ in DataLoader(test, args.p * args.k, num_workers=args.workers)])
        metrics, calibration = evaluate_pairs(vectors, ids, cameras)
        return metrics["mAP"], metrics, calibration

    fit(
        run, args.out, net, batches=batches, steps=len(sampler), loss_of=loss_with(run), evaluate=evaluate,
        export=lambda metrics, calibration: nets.save(args.out / "moto_encoder.pt", encoder, calibration, metrics),
        settings={k: getattr(args, k) for k in ("dim", "epochs", "p", "k", "lr", "scratch", "seed")} | {"gpus": run.world},
        epochs=args.epochs, lr=args.lr, warmup=0.05, weight_decay=5e-4, eval_every=args.eval_every, max_hours=args.max_hours,
    )
    run.close()


def seed_worker(_: int) -> None:
    random.seed(torch.initial_seed())  # differs per worker, epoch and process


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    i, t = sub.add_parser("index", help="list the images in a CSV file"), sub.add_parser("train")
    for s in (i, t):
        s.add_argument("--root", type=Path, required=True)
        s.add_argument("--csv", type=Path, required=True)
    i.add_argument("--pattern", required=True, help="regular expression with the groups split, id and camera")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--dim", type=int, default=512, help="must equal TL_DUAL_ENCODER_DIM")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--p", type=int, default=16, help="vehicles per GPU and batch")
    t.add_argument("--k", type=int, default=4, help="images per vehicle")
    t.add_argument("--lr", type=float, default=3.5e-4)
    t.add_argument("--scratch", action="store_true", help="no ImageNet weights (needs no download)")
    t.add_argument("--eval-every", type=int, default=5)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--max-hours", type=float, default=0.0, help="stop after the epoch that passes this time")
    t.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    make_index(args.root, args.pattern, args.csv) if args.command == "index" else train(args)


if __name__ == "__main__":
    main()
