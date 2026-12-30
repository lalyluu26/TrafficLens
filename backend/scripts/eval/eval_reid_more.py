"""Cross-camera Re-ID comparison on the MoRe motorcycle test set (Figueiredo et al., WACV 2021).

Every method gets the same images and the same protocol, so the numbers can be read side by side:
  query    every test image of camera A (3,659)
  gallery  every test image of camera B, all six camera pairs together (3,450)
  answer   the 10 gallery images with the highest cosine similarity
Train and test share no vehicle (1,913 / 1,914 identities).

Methods
  hist         HSV colour histogram, no learning
  hog          histogram of oriented gradients (shape), no learning
  clip         CLIP ViT-B/32, zero-shot: the app's TL_IMAGE_EMBED_MODEL
  osnet        backend/models/osnet_x1_0_mytrained.pth, through the app's own ReIDEmbedder
  mobilenetv2  backend/models/mobilenetv2_x1_0_mytrained.pth, through the app's own ReIDEmbedder
  resnet50     ResNet50 + BNNeck trained on the MoRe training split (MoRe_Kaggle_Reproduce.ipynb)

Metrics (R = number of correct images in the gallery for the query, rel(k) = 1 if the k-th image is correct)
  rank1, rank5, rank10   share of queries with a correct image in the first 1 / 5 / 10
  map10     mean of AP@10 = sum_{k<=10} P@k * rel(k) / min(R, 10)
  map_full  mean of AP over the whole ranking = sum_k P@k * rel(k) / R (what Re-ID papers call mAP)
  mean_pk   plain mean of P@1..P@10 over ALL k; bounded by R, so its best possible value is reported too

Run from the repository root (needs torch, torchvision, opencv, pillow; CPU is enough):
  python -X utf8 backend/scripts/eval/eval_reid_more.py pack-resnet
  python -X utf8 backend/scripts/eval/eval_reid_more.py extract --method osnet [--shard 0/2] [--threads 4]
  python -X utf8 backend/scripts/eval/eval_reid_more.py score
  python -X utf8 backend/scripts/eval/eval_reid_more.py demo --count 6
Data and results: backend/data/eval/reid_more/ (git-ignored); see backend/docs/reid-train-va-so-sanh.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[2]
WORK = BACKEND / "data" / "eval" / "reid_more"
MORE_ROOT = WORK / "src" / "another project" / "MoRe" / "MoRe - Final Version"
RESNET_DIR = (WORK / "ckpt" / "another project" / "MoRe" / "Results_MoRe_Kaggle_Reproduce" / "checkpoints"
              / "best_model" / "paper_quadruplet_center_final")
RESNET_PT = WORK / "ckpt" / "resnet50_more_final.pt"
METHODS = ("hist", "hog", "clip", "osnet", "mobilenetv2", "resnet50")
CLIP_MODEL = "openai/clip-vit-base-patch32"  # the weights inside sentence-transformers' clip-ViT-B-32
TOP_K = 10
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------- data

def read_split(root: Path, name: str) -> list[tuple[str, str, str, int]]:
    """(relative path, camera pair, camera, identity) for each line of train_files.txt / test_files.txt."""
    rows = []
    for line in (root / name).read_text(encoding="utf-8").splitlines():
        rel = line.strip().replace("\\", "/")
        if rel:
            pair, cam, file = rel.split("/")
            rows.append((rel, pair, cam, int(file.split("_id_")[1].split("_")[0])))
    return rows


def read_bgr(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


# ---------------------------------------------------------------- features

def hist_features(images: list[np.ndarray]) -> np.ndarray:
    """16 x 4 x 4 HSV histogram; the square root makes cosine similarity the Bhattacharyya coefficient."""
    import cv2

    out = []
    for image in images:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        out.append(np.sqrt(h / h.sum()))
    return np.stack(out).astype(np.float32)


def hog_features(images: list[np.ndarray]) -> np.ndarray:
    """Dalal-Triggs HOG on a 64 x 128 image: 9 unsigned bins, 8 px cells, 2 x 2 blocks, L2-Hys (3,780 values).

    Written here because OpenCV 5 no longer ships HOGDescriptor in the main module."""
    import cv2

    x = np.stack([cv2.resize(i, (64, 128), interpolation=cv2.INTER_AREA) for i in images]).astype(np.float32)
    gx, gy = np.zeros_like(x), np.zeros_like(x)
    gx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
    gy[:, 1:-1] = x[:, 2:] - x[:, :-2]
    mag = np.sqrt(gx**2 + gy**2)
    best = mag.argmax(axis=3)[..., None]  # strongest colour channel per pixel
    mag, gx, gy = (np.take_along_axis(a, best, axis=3)[..., 0] for a in (mag, gx, gy))
    pos = (np.degrees(np.arctan2(gy, gx)) % 180.0) / 20.0 - 0.5
    low = np.floor(pos)
    high_share = pos - low
    n = len(x)
    cells = np.zeros((n, 16, 8, 9), dtype=np.float32)
    for bins, weight in ((low % 9, 1 - high_share), ((low + 1) % 9, high_share)):
        for b in range(9):
            cells[..., b] += (mag * weight * (bins == b)).reshape(n, 16, 8, 8, 8).sum(axis=(2, 4))
    blocks = np.concatenate([cells[:, :-1, :-1], cells[:, :-1, 1:], cells[:, 1:, :-1], cells[:, 1:, 1:]], axis=3)
    blocks /= np.sqrt((blocks**2).sum(axis=3, keepdims=True) + 1e-3)
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.sqrt((blocks**2).sum(axis=3, keepdims=True) + 1e-3)
    return blocks.reshape(n, -1)


def load_clip():
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    from PIL import Image

    processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL).eval()

    def run(images):
        pil = [Image.fromarray(i[:, :, ::-1]) for i in images]
        with torch.inference_mode():
            return model(**processor(images=pil, return_tensors="pt")).image_embeds.numpy()

    return run


def load_app_reid(name: str):
    sys.path.insert(0, str(BACKEND))
    from trafficlens.ai.reid import REID_DEFAULT_WEIGHTS, ReIDEmbedder

    model = {"osnet": "osnet_x1_0", "mobilenetv2": "mobilenetv2_x1_0"}[name]
    return ReIDEmbedder(model, str(BACKEND / REID_DEFAULT_WEIGHTS[model])).embed_images


def pack_resnet() -> None:
    """The checkpoint is stored in git as an unpacked torch zip; put it back into one .pt file."""
    with zipfile.ZipFile(RESNET_PT, "w", zipfile.ZIP_STORED) as z:
        z.writestr("model/data.pkl", (RESNET_DIR / "data.pkl").read_bytes())
        for file in sorted((RESNET_DIR / "data").iterdir()):
            z.write(file, f"model/data/{file.name}")
        z.writestr("model/byteorder", "little")
        z.writestr("model/version", "3\n")
    print("Wrote", RESNET_PT)


def load_resnet50():
    import cv2
    import torch
    from PIL import Image
    from torchvision import models

    state = torch.load(RESNET_PT, map_location="cpu", weights_only=True)["model"]
    net = models.resnet50(weights=None)
    net.layer4[0].conv2.stride = (1, 1)
    net.layer4[0].downsample[0].stride = (1, 1)
    net.fc = torch.nn.Identity()
    neck = torch.nn.BatchNorm1d(2048)
    prefix = "backbone.backbone."
    net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
    neck.load_state_dict({k[len("bnneck."):]: v for k, v in state.items() if k.startswith("bnneck.")}, strict=True)
    net.eval().to(memory_format=torch.channels_last)
    neck.eval()

    def run(images):
        x = [np.asarray(Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)).resize((256, 256), Image.Resampling.BICUBIC),
                        dtype=np.float32) for i in images]
        x = ((np.stack(x) / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2)
        with torch.inference_mode():
            batch = torch.from_numpy(np.ascontiguousarray(x)).to(memory_format=torch.channels_last)
            return neck(net(batch).flatten(1)).numpy()

    return run


def extract(method: str, shard: str, threads: int, batch: int, limit: int) -> None:
    index, count = (int(v) for v in shard.split("/"))
    if method not in ("hist", "hog"):
        import torch

        torch.set_num_threads(threads)
    run = {"hist": lambda: hist_features, "hog": lambda: hog_features, "clip": load_clip,
           "osnet": lambda: load_app_reid("osnet"), "mobilenetv2": lambda: load_app_reid("mobilenetv2"),
           "resnet50": load_resnet50}[method]()
    rows = read_split(MORE_ROOT, "test_files.txt")[index::count][: limit or None]
    parts, start = [], time.perf_counter()
    for i in range(0, len(rows), batch):
        parts.append(run([read_bgr(MORE_ROOT / r[0]) for r in rows[i:i + batch]]))
        if (i // batch) % 20 == 0:
            print(f"{method} {shard}: {i + len(parts[-1])}/{len(rows)} {time.perf_counter() - start:.0f}s", flush=True)
    seconds = time.perf_counter() - start
    features = np.concatenate(parts).astype(np.float32)
    print(f"{method} {shard}: {features.shape} in {seconds:.1f}s = {len(rows) / seconds:.1f} images/s")
    if limit:
        return
    out = WORK / "features"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{method}.{index}of{count}.npz", features=features, paths=np.array([r[0] for r in rows]),
             seconds=seconds, threads=threads)


def load_features(method: str, rows) -> np.ndarray | None:
    """L2-normalised features in the order of the test list; the shards of one split must be complete."""
    files = sorted((WORK / "features").glob(f"{method}.*of*.npz"))
    if not files:
        return None
    found: dict[str, np.ndarray] = {}
    for file in files:
        data = np.load(file)
        found.update(zip(data["paths"].tolist(), data["features"]))
    missing = [r[0] for r in rows if r[0] not in found]
    if missing:
        raise SystemExit(f"{method}: {len(missing)} test images have no feature yet, first {missing[0]}")
    x = np.stack([found[r[0]] for r in rows])
    if not np.isfinite(x).all():
        raise SystemExit(f"{method}: features contain NaN or infinity")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ---------------------------------------------------------------- metrics

def ranking_metrics(similarity: np.ndarray, query_ids: np.ndarray, gallery_ids: np.ndarray) -> dict[str, np.ndarray]:
    """One value per query for each metric. Every query needs at least one correct gallery image."""
    order = np.argsort(-similarity, axis=1, kind="stable")
    rel = gallery_ids[order] == query_ids[:, None]
    total = rel.sum(axis=1)
    if (total == 0).any():
        raise ValueError("A query has no correct image in the gallery")
    k = np.arange(1, rel.shape[1] + 1)
    precision = np.cumsum(rel, axis=1) / k
    top, p_top = rel[:, :TOP_K], precision[:, :TOP_K]
    best_pk = np.minimum(total[:, None], k[:TOP_K]) / k[:TOP_K]
    return {
        "rank1": top[:, 0].astype(float),
        "rank5": top[:, :5].any(axis=1).astype(float),
        "rank10": top.any(axis=1).astype(float),
        "map10": (p_top * top).sum(axis=1) / np.minimum(total, TOP_K),
        "map_full": (precision * rel).sum(axis=1) / total,
        "p10": p_top[:, -1],
        "mean_pk": p_top.mean(axis=1),
        "mean_pk_best_possible": best_pk.mean(axis=1),
    }


def bootstrap_ci(values: np.ndarray, ids: np.ndarray, rounds: int = 2000, seed: int = 363) -> tuple[float, float]:
    """95 % interval, resampling vehicles (not images: photos of one vehicle are not independent)."""
    _, group = np.unique(ids, return_inverse=True)
    sums, counts = np.bincount(group, weights=values), np.bincount(group)
    pick = np.random.default_rng(seed).integers(0, len(sums), size=(rounds, len(sums)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def score() -> None:
    rows = read_split(MORE_ROOT, "test_files.txt")
    ids = np.array([r[3] for r in rows])
    pairs = np.array([r[1] for r in rows])
    query = np.array([r[2] == "camA" for r in rows])
    gallery = ~query
    result = {"commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BACKEND, capture_output=True, text=True).stdout.strip(),
              "command": "python -X utf8 " + " ".join(sys.argv), "queries": int(query.sum()), "gallery": int(gallery.sum()),
              "identities": len(set(ids.tolist())), "top_k": TOP_K, "methods": {}}
    table, per_query = [], {}
    for method in METHODS:
        x = load_features(method, rows)
        if x is None:
            print(f"{method}: no features, skipped")
            continue
        values = ranking_metrics(x[query] @ x[gallery].T, ids[query], ids[gallery])
        entry = {name: float(v.mean()) for name, v in values.items()}
        for name in ("rank1", "map10", "map_full"):
            entry[f"{name}_ci95"] = bootstrap_ci(values[name], ids[query])
        entry["per_pair"] = {}
        for pair in sorted(set(pairs.tolist())):
            q, g = query & (pairs == pair), gallery & (pairs == pair)
            v = ranking_metrics(x[q] @ x[g].T, ids[q], ids[g])
            entry["per_pair"][pair] = {"queries": int(q.sum()), "gallery": int(g.sum()),
                                       **{name: float(v[name].mean()) for name in ("rank1", "map10", "map_full")}}
        entry["dim"] = int(x.shape[1])
        result["methods"][method] = entry
        per_query[method] = values
        table.append({"method": method, "dim": x.shape[1],
                      **{name: round(entry[name] * 100, 2) for name in values}})
        print(f"{method:12s}" + "  ".join(f"{name}={entry[name] * 100:6.2f}" for name in values))
    if not table:
        raise SystemExit("Nothing to score: run 'extract' first")
    (WORK / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (WORK / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    np.savez_compressed(WORK / "per_query.npz", **{f"{m}__{n}": v for m, d in per_query.items() for n, v in d.items()})
    print("Wrote", WORK / "results.json")


def demo(count: int, seed: int, probe: str | None) -> None:
    """One picture per camera A query: a row per method with the 10 returned images, green = same vehicle."""
    import cv2

    rows = read_split(MORE_ROOT, "test_files.txt")
    ids = np.array([r[3] for r in rows])
    query = np.array([i for i, r in enumerate(rows) if r[2] == "camA"])
    gallery = np.array([i for i, r in enumerate(rows) if r[2] == "camB"])
    if probe:
        chosen = [i for i in query if rows[i][0] == probe]
        if not chosen:
            raise SystemExit(f"{probe} is not a camera A test image")
    else:
        chosen = np.random.default_rng(seed).choice(query, size=count, replace=False)
    features = {m: x for m in METHODS if (x := load_features(m, rows)) is not None}

    def tile(index: int, colour) -> np.ndarray:
        image = read_bgr(MORE_ROOT / rows[index][0])
        scale = min(84 / image.shape[1], 144 / image.shape[0])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = np.full((156, 96, 3), 255, np.uint8)
        y, x = (156 - image.shape[0]) // 2, (96 - image.shape[1]) // 2
        canvas[y:y + image.shape[0], x:x + image.shape[1]] = image
        cv2.rectangle(canvas, (1, 1), (94, 154), colour, 3)
        return canvas

    out = WORK / "demo"
    out.mkdir(exist_ok=True)
    for q in chosen:
        lines = []
        for method, x in features.items():
            top = gallery[np.argsort(-(x[gallery] @ x[q]), kind="stable")[:TOP_K]]
            hits = [bool(ids[i] == ids[q]) for i in top]
            print(f"{rows[q][0]} {method:12s} {''.join('x' if h else '.' for h in hits)}")
            label = np.full((156, 130, 3), 255, np.uint8)
            cv2.putText(label, method, (4, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            tiles = [tile(i, (60, 160, 40) if h else (50, 50, 210)) for i, h in zip(top, hits)]
            lines.append(np.hstack([label, tile(q, (160, 90, 20)), np.full((156, 14, 3), 255, np.uint8), *tiles]))
        name = rows[q][0].replace("/", "_").rsplit(".", 1)[0] + ".png"
        cv2.imencode(".png", np.vstack(lines))[1].tofile(out / name)
    print("Wrote", len(chosen), "pictures to", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pack-resnet")
    p = sub.add_parser("extract")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--shard", default="0/1", help="i/n: only every n-th test image, to run parts side by side")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="speed test on the first images; saves nothing")
    sub.add_parser("score")
    p = sub.add_parser("demo")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--seed", type=int, default=363)
    p.add_argument("--probe", help="one camera A test image, e.g. pair05/camA/<file>.png")
    args = parser.parse_args()
    if args.command == "pack-resnet":
        pack_resnet()
    elif args.command == "extract":
        extract(args.method, args.shard, args.threads, args.batch, args.limit)
    elif args.command == "score":
        score()
    else:
        demo(args.count, args.seed, args.probe)


if __name__ == "__main__":
    main()
