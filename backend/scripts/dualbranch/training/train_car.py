"""car_encoder.pt: whole frame + vehicle crop + English description (HCMIU-CVIP, CVPRW 2023), trained on CityFlow-NL.

    torchrun --nproc_per_node=2 train_car.py --root /kaggle/input/cityflow-nl --out /kaggle/working/car

``--root`` holds train_tracks.json ({uuid: {frames, boxes (x y w h), nl, nl_other_views}}) and the images it names. The
truth of the official test set is not public, so ``--holdout`` tracks of the training file are kept for evaluation. The
same command continues an interrupted training. Result: <out>/car_encoder.pt → backend/data/dualbranch/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from common import Run, circle, fit, info_nce, reid_tau
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from dualbranch_overlay import matching, motion, nets, text
from dualbranch_overlay.branches import cut

PAIRS = ("scene", "crop", "joint")
FPS = 10.0  # CityFlow


# --------------------------------------------------------------------------------------------------------------- data
def vehicles_of(tracks: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Track → vehicle number. The file names no vehicles, but ``nl_other_views`` repeats the captions of the same vehicle
    under other cameras: a track whose captions all appear there is the same vehicle."""
    parent = {k: k for k in tracks}

    def root(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    by_caption = defaultdict(list)
    for k, t in tracks.items():
        by_caption[t["nl"][0]].append(k)
    for k, t in tracks.items():
        other = set(t.get("nl_other_views") or ())
        for caption in other:
            for candidate in by_caption.get(caption, ()):
                if candidate != k and set(tracks[candidate]["nl"]) <= other:
                    parent[root(candidate)] = root(k)
    number: dict[str, int] = {}
    return {k: number.setdefault(root(k), len(number)) for k in tracks}


def split(tracks: dict[str, dict[str, Any]], vehicles: dict[str, int], holdout: int, seed: int) -> tuple[list[str], list[str]]:
    """(training, held out); no vehicle is on both sides."""
    groups = defaultdict(list)
    for k in sorted(tracks):
        groups[vehicles[k]].append(k)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    held: list[str] = []
    for g in order:
        if len(held) + len(groups[g]) <= holdout:
            held += groups[g]
    inside = set(held)
    return [k for k in sorted(tracks) if k not in inside], held


def views(root: Path, track: dict[str, Any], k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(whole frame, crop), prepared exactly as in the AI worker."""
    with Image.open(root / track["frames"][k]) as im:
        frame = np.array(im.convert("RGB"))
    x, y, w, h = track["boxes"][k]
    both = nets.to_batch([frame, cut(frame, (x, y, x + w, y + h))], nets.CarEncoder.size, nets.CarEncoder.norm)
    return both[0], both[1]


class Pairs(Dataset):
    """A random frame and a random caption of each track, ``repeat`` times per epoch. No mirroring and no colour changes:
    captions speak of left, right and colours."""

    def __init__(self, root: Path, tracks: dict[str, Any], keys: list[str], classes: dict[str, int], repeat: int, standard: float) -> None:
        self.root, self.tracks, self.keys, self.classes, self.repeat, self.standard = root, tracks, keys, classes, repeat, standard

    def __len__(self) -> int:
        return len(self.keys) * self.repeat

    def __getitem__(self, i: int):
        key = self.keys[i % len(self.keys)]
        track = self.tracks[key]
        # torch's generator: every worker of every epoch has its own seed
        frame, caption, form = (int(v) for v in torch.randint(0, 1 << 30, (3,)))
        words = track["nl"][caption % len(track["nl"])]
        words = text.standardise(words) if form / (1 << 30) < self.standard else words.lower()
        return *views(self.root, track, frame % len(track["frames"])), words, self.classes[key]


class Frames(Dataset):
    """``count`` frames spread over each held-out track."""

    def __init__(self, root: Path, tracks: dict[str, Any], keys: list[str], count: int) -> None:
        self.root, self.tracks = root, tracks
        self.items = [(n, int(k)) for n, key in enumerate(keys) for k in np.linspace(0, len(tracks[key]["frames"]) - 1, count).round()]
        self.keys = keys

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        n, k = self.items[i]
        return *views(self.root, self.tracks[self.keys[n]], k), n


# -------------------------------------------------------------------------------------------------------------- model
class Trainer(nn.Module):
    """The encoder and what only the training needs: a temperature per pair and one identity classifier."""

    def __init__(self, encoder: nets.CarEncoder, classes: int) -> None:
        super().__init__()
        dim = encoder.image_crop.out_features
        self.encoder = encoder
        encoder.clip.logit_scale.requires_grad_(False)  # CLIP's own temperature is not used
        self.scales = nn.Parameter(torch.ones(len(PAIRS)))
        self.classify = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Linear(dim, classes))

    def forward(self, scene: torch.Tensor, crop: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor):
        image, words = self.encoder(scene, crop, ids, mask)
        n = len(scene)
        logits = self.classify(torch.cat([d[p] for d in (image, words) for p in PAIRS])).split(n)
        return image, words, logits, self.scales.clamp(max=math.log(100)).exp()


def loss_with(run: Run, tokenizer: Any):
    def loss_of(model: nn.Module, batch: Any) -> torch.Tensor:
        scene, crop, words, classes = batch
        ids, mask = nets.tokenize(tokenizer, words)
        classes = classes.to(run.device)
        # Two white cars going straight share one standard description: such a pair is neither right nor wrong.
        codes = torch.tensor([int.from_bytes(hashlib.sha1(w.encode()).digest()[:7], "big") for w in words], device=run.device)
        image, words_, logits, scales = model(scene.to(run.device), crop.to(run.device), ids.to(run.device), mask.to(run.device))
        with torch.autocast(run.device.type, enabled=False):
            every, codes = run.gather(classes), run.gather(codes)
            ignore = (codes[:, None] == codes[None]) & (every[:, None] != every[None])
            total = sum(0.5 * F.cross_entropy(part.float(), classes) for part in logits)
            for k, pair in enumerate(PAIRS):
                a, b = run.gather(image[pair].float()), run.gather(words_[pair].float())
                total = total + info_nce(a, b, every, ignore, scales[k].float())
                total = total + circle(torch.cat([a, b]), every.repeat(2), ignore.repeat(2, 2))
        return total

    return loss_of


# --------------------------------------------------------------------------------------------------------- evaluation
def turn(track: dict[str, Any]) -> str | None:
    """Straight / left / right / stop from the boxes (VMM of MVR). Stop as in the MLVR code: more than 80 frames without
    movement, and more than 80 % of the track; "without movement" (1 % of the object's size) is a choice of this project."""
    x, y, w, h = np.asarray(track["boxes"], dtype=float).T
    xy, size = np.stack([x + w / 2, y + h / 2], axis=1), float(np.median(np.sqrt(w * h)))
    still = np.linalg.norm(np.diff(xy, axis=0), axis=1) < 0.01 * size
    if still.sum() > 80 and still.mean() > 0.8:
        return motion.STOP
    return motion.turn_of(motion.turn_angle(np.arange(len(xy)) / FPS, xy, size), None)


def most(values: list[str | None]) -> str | None:
    known = Counter(v for v in values if v)
    return known.most_common(1)[0][0] if known else None


def evaluator(args: argparse.Namespace, run: Run, encoder: nets.CarEncoder, tokenizer: Any, tracks: dict[str, Any], held: list[str], vehicles: dict[str, int]):
    data = Frames(args.root, tracks, held, args.eval_frames)
    said = [[text.attributes(c) for c in tracks[k]["nl"][:3]] for k in held]  # (colour, type, motion) of each caption
    turns = [turn(tracks[k]) for k in held]
    known = ("straight", "left", "right", "stop")
    # Eq. 7 has a 0/1 matrix; an unknown direction on either side is 0.5 here
    agree = np.array([[[0.5 if not s[2] or not t else float(s[2] == t) for t in turns] for s in (row[min(i, len(row) - 1)] for row in said)] for i in range(3)])
    vehicle = np.array([vehicles[k] for k in held])

    def embed(words: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(words), 256):
            ids, mask = nets.tokenize(tokenizer, words[i : i + 256])
            out.append(encoder.encode_texts(ids.to(run.device), mask.to(run.device))["joint"].float().cpu().numpy())
        return np.concatenate(out)

    def evaluate() -> tuple[float, dict[str, Any], dict[str, float]]:
        joint, crop, owner = [], [], []
        for scene, box, n in DataLoader(data, args.batch, num_workers=args.workers):
            f = encoder.features(torch.cat([scene, box]).to(run.device)).chunk(2)
            image = encoder.encode_images(*f)
            joint.append(image["joint"].float().cpu().numpy())
            crop.append(image["crop"].float().cpu().numpy())
            owner.append(n.numpy())
        joint, crop, owner = np.concatenate(joint), np.concatenate(crop), np.concatenate(owner)
        video = np.stack([joint[owner == n].mean(axis=0) for n in range(len(held))])
        video /= np.linalg.norm(video, axis=1, keepdims=True)

        def by_caption(standard: bool) -> np.ndarray:  # (3 captions, queries, tracks)
            rows = []
            for i in range(3):
                captions = [tracks[k]["nl"][min(i, len(tracks[k]["nl"]) - 1)] for k in held]
                rows.append(embed([text.standardise(c) if standard else c.lower() for c in captions]) @ video.T)
            return np.stack(rows)

        relevant = range(len(held))
        report: dict[str, Any] = {"tracks": len(held), "free text, Eq. 6": matching.retrieval_metrics(matching.fuse_descriptions(by_caption(False)), relevant)}
        standard = by_caption(True)
        report["Eq. 6"] = matching.retrieval_metrics(matching.fuse_descriptions(standard), relevant)
        # the steps of MVR, one after the other
        fused = matching.fuse_descriptions(matching.fuse_motion((standard + 1) / 2, agree))
        report["+ Eq. 7"] = matching.retrieval_metrics(fused, relevant)
        controlled = matching.match_control(fused, args.mcs)
        report["+ MCS"] = matching.retrieval_metrics(controlled, relevant)
        # Type and colour of a held-out track are read off by the encoder itself, never taken from its captions.
        colours, kinds = list(text.COLOUR_WORDS), [k for k in text.TYPE_WORDS if k != "car"]
        seen_colour = (video @ embed([text.compose(c, None, None) for c in colours]).T).argmax(axis=1)
        seen_kind = (video @ embed([text.compose(None, k, None) for k in kinds]).T).argmax(axis=1)
        final = np.empty_like(controlled)
        for q, row in enumerate(said):
            colour, kind, wanted = most([r[0] for r in row]), most([r[1] for r in row]), [r[2] for r in row if r[2] in known]
            levels = {t: matching.pruning_level(kind in (None, "car", kinds[seen_kind[t]]), colour in (None, colours[seen_colour[t]]),
                                                [turns[t]] if turns[t] else [], wanted) for t in relevant}
            order = matching.prune(list(np.argsort(-controlled[q], kind="stable")), levels)
            final[q, order] = -np.arange(len(order))
        report["+ pruning"] = matching.retrieval_metrics(final, relevant)

        # What the production search needs: the cosine of a wrong and of a right description, and the Re-ID threshold.
        single = embed([text.standardise(tracks[k]["nl"][0]) for k in held]) @ joint.T
        right = np.arange(len(held))[:, None] == owner[None]
        low, high = float(np.median(single[~right])), float(np.median(single[right]))
        pairs, upper = crop @ crop.T, np.triu(np.ones((len(crop), len(crop)), dtype=bool), 1)
        other = vehicle[owner][:, None] != vehicle[owner][None]
        views_differ = owner[:, None] != owner[None]
        across = pairs[upper & ~other & views_differ]  # the same vehicle under another camera
        tau, detail = reid_tau(across if len(across) else pairs[upper & ~other], pairs[upper & other])
        report["reid"] = {**detail, "same_vehicle_from": "other cameras" if len(across) else "the same track"}
        return report["Eq. 6"]["MRR"], report, {"text_low": low, "text_high": max(high, low + 0.01), "reid_tau": tau}

    return evaluate


# --------------------------------------------------------------------------------------------------------------- main
def collate(items):
    scene, crop, words, classes = zip(*items, strict=True)
    return torch.stack(scene), torch.stack(crop), list(words), torch.tensor(classes)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tracks", type=Path, help="default: <root>/train_tracks.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clip", default=nets.CLIP_NAME, help="name on Hugging Face, or a folder with the model and tokenizer.json")
    p.add_argument("--dim", type=int, default=512, help="must equal TL_DUAL_ENCODER_DIM")
    p.add_argument("--holdout", type=int, default=184, help="as many tracks as the official test set")
    p.add_argument("--epochs", type=int, default=11)
    p.add_argument("--repeat", type=int, default=30, help="passes over the tracks per epoch")
    p.add_argument("--batch", type=int, default=64, help="per GPU; negatives come from all GPUs")
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--standard", type=float, default=0.5, help="share of captions rewritten as 'colour type motion'")
    p.add_argument("--mcs", type=float, default=10.0, help="th of the match control; the value of the MLVR code")
    p.add_argument("--eval-frames", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-hours", type=float, default=0.0, help="stop after the epoch that passes this time")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run = Run()
    torch.manual_seed(args.seed)  # the same first weights everywhere
    args.out.mkdir(parents=True, exist_ok=True)
    tracks = json.loads((args.tracks or args.root / "train_tracks.json").read_text(encoding="utf-8"))
    vehicles = vehicles_of(tracks)
    train, held = split(tracks, vehicles, args.holdout, args.seed)
    number: dict[int, int] = {}
    classes = {k: number.setdefault(vehicles[k], len(number)) for k in train}
    run.log(f"{len(train)} tracks of {len(number)} vehicles to train, {len(held)} held out")

    from tokenizers import Tokenizer
    from transformers import CLIPModel

    def tokenizer_file() -> str:
        if (Path(args.clip) / "tokenizer.json").is_file():
            return str(Path(args.clip) / "tokenizer.json")
        from huggingface_hub import hf_hub_download

        return hf_hub_download(args.clip, "tokenizer.json")

    clip = run.main_first(lambda: CLIPModel.from_pretrained(args.clip).float())
    tokenizer = Tokenizer.from_str(Path(run.main_first(tokenizer_file)).read_text(encoding="utf-8"))
    tokenizer.no_padding()
    net = Trainer(nets.CarEncoder(clip, args.dim), len(number))
    torch.manual_seed(args.seed + 1 + run.rank)

    data = Pairs(args.root, tracks, train, classes, args.repeat, args.standard)
    sampler = DistributedSampler(data, run.world, run.rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(data, args.batch, sampler=sampler, num_workers=args.workers, collate_fn=collate, drop_last=True, pin_memory=run.device.type == "cuda")
    if not len(loader):
        raise SystemExit(f"{len(data)} samples are fewer than one batch of {args.batch} per GPU")

    def batches(epoch: int):
        sampler.set_epoch(epoch)
        return loader

    fit(
        run, args.out, net, batches=batches, steps=len(loader), loss_of=loss_with(run, tokenizer),
        evaluate=evaluator(args, run, net.encoder, tokenizer, tracks, held, vehicles),
        export=lambda metrics, calibration: nets.save(args.out / "car_encoder.pt", net.encoder, calibration, metrics, tokenizer=tokenizer.to_str()),
        settings={k: getattr(args, k) for k in ("clip", "dim", "holdout", "epochs", "repeat", "batch", "lr", "standard", "seed")} | {"gpus": run.world},
        epochs=args.epochs, lr=args.lr, warmup=0.1, weight_decay=1e-2, max_hours=args.max_hours,
    )
    run.close()


if __name__ == "__main__":
    main()
