"""Việc 3 / 5.1: image-text retrieval of a ViCLIP-OT checkpoint on the UIT-OpenViIC test split.

Same protocol as ViCLIP-OT (viclip_ot/utils/training.py ``get_retrieval_metrics``):
  * i2t: query = each unique image, gallery = all captions; a hit when ANY caption of that image is in the top k;
  * t2i: query = each caption, gallery = unique images; a hit when its own image is in the top k.
Embeddings are L2-normalised, so the score is the cosine similarity (logit scale does not change the ranking).

Run it with the ViCLIP-OT venv (torch 2.9.1, transformers 4.57.3, timm 1.0.24), NOT the TrafficLens venv:

  E:/ViCLIP-OT-main/.venv/Scripts/python.exe backend/scripts/viclip/eval_openviic.py \
      --data-dir E:/ViCLIP-OT-main/notebooks/UIT-OpenViIC --split test \
      --revision 5a4b59089007fc4943811c368dd44c12cf780988 --out-dir backend/data/eval/viec3

``--limit N`` keeps the first N images (and their captions) for a smoke test; the numbers are then not
comparable with the paper. The model code is downloaded from the Hub (trust_remote_code) at the pinned
revision; it was read before the first run (no exec/subprocess/torch.load; network only for the text model
config and for image URLs, which this script never passes).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "minhnguyent546/ViCLIP-OT"
DEFAULT_REVISION = "5a4b59089007fc4943811c368dd44c12cf780988"
K_VALUES = (1, 5, 10)


def load_split(data_dir: Path, split: str, limit: int | None) -> tuple[list[dict], list[dict]]:
    meta = json.loads((data_dir / f"{split}.json").read_text(encoding="utf-8"))
    images = sorted(meta["images"], key=lambda im: str(im["id"]))
    if limit:
        images = images[:limit]
    keep = {im["id"] for im in images}
    captions = [a for a in meta["annotations"] if a["image_id"] in keep]
    return images, captions


def retrieval_metrics(image_emb: np.ndarray, text_emb: np.ndarray, caption_image_idx: np.ndarray) -> dict[str, float]:
    """``image_emb`` [N_img, D] (one row per unique image), ``text_emb`` [N_txt, D], ``caption_image_idx`` [N_txt]
    = row of the caption's image in ``image_emb``. Returns R@1/5/10, mean and median rank in both directions."""
    sims = text_emb @ image_emb.T  # [N_txt, N_img]
    out: dict[str, float] = {}
    # t2i: rank of the caption's own image among all images (1 = best).
    own = sims[np.arange(len(sims)), caption_image_idx]
    t2i_rank = (sims > own[:, None]).sum(axis=1) + 1
    # i2t: best rank over the image's captions among all captions.
    sims_i = sims.T  # [N_img, N_txt]
    i2t_rank = np.empty(len(image_emb), dtype=np.int64)
    for i in range(len(image_emb)):
        mine = caption_image_idx == i
        if not mine.any():
            i2t_rank[i] = len(text_emb) + 1
            continue
        best = sims_i[i, mine].max()
        i2t_rank[i] = int((sims_i[i] > best).sum()) + 1
    for name, ranks in (("i2t", i2t_rank), ("t2i", t2i_rank)):
        for k in K_VALUES:
            out[f"{name}_R@{k}"] = float((ranks <= k).mean())
        out[f"{name}_mean_rank"] = float(ranks.mean())
        out[f"{name}_median_rank"] = float(np.median(ranks))
    out["rsum"] = float(sum(out[f"{d}_R@{k}"] for d in ("i2t", "t2i") for k in K_VALUES))
    out["random_t2i_R@1"] = 1.0 / len(image_emb)
    return out


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - informational only
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--out-dir", type=Path, default=Path("backend/data/eval/viec3"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--limit", type=int, default=0, help="first N images only (smoke test)")
    args = ap.parse_args(argv)

    import torch
    import transformers
    from PIL import Image, ImageFile
    from transformers import AutoModel

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    if args.threads:
        torch.set_num_threads(args.threads)

    images, captions = load_split(args.data_dir, args.split, args.limit or None)
    index = {im["id"]: i for i, im in enumerate(images)}
    caption_image_idx = np.array([index[a["image_id"]] for a in captions], dtype=np.int64)
    print(f"{args.split}: {len(images)} images, {len(captions)} captions", flush=True)

    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(args.model, revision=args.revision, trust_remote_code=True).eval()
    load_s = time.perf_counter() - t0
    print(f"model loaded in {load_s:.1f}s", flush=True)

    image_vecs: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(images), args.batch_size):
        chunk = images[start : start + args.batch_size]
        pil = [Image.open(args.data_dir / im["image_path"]).convert("RGB") for im in chunk]
        image_vecs.append(np.asarray(model.encode_image(pil, batch_size=args.batch_size, normalize=True), dtype=np.float32))
        done = start + len(chunk)
        if done % (args.batch_size * 10) == 0 or done == len(images):
            print(f"  images {done}/{len(images)}  {time.perf_counter() - t0:.0f}s", flush=True)
    image_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    text_emb = np.asarray(
        model.encode_text([a["caption"] for a in captions], batch_size=args.batch_size, normalize=True), dtype=np.float32
    )
    text_s = time.perf_counter() - t0
    image_emb = np.concatenate(image_vecs)
    print(f"text {len(captions)} in {text_s:.0f}s", flush=True)

    metrics = retrieval_metrics(image_emb, text_emb, caption_image_idx)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"openviic_{args.split}_{args.revision[:7]}" + (f"_limit{args.limit}" if args.limit else "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "created_utc": stamp,
        "command": " ".join([Path(sys.executable).as_posix(), *sys.argv]),
        "trafficlens_commit": git_head(),
        "model": args.model,
        "revision": args.revision,
        "split": args.split,
        "limit": args.limit or None,
        "n_images": len(images),
        "n_captions": len(captions),
        "embed_dim": int(image_emb.shape[1]),
        "metrics": metrics,
        "timing": {
            "model_load_s": round(load_s, 2),
            "image_total_s": round(image_s, 2),
            "image_ms_per_item": round(1000 * image_s / max(len(images), 1), 2),
            "text_total_s": round(text_s, 2),
            "text_ms_per_item": round(1000 * text_s / max(len(captions), 1), 2),
            "batch_size": args.batch_size,
            "torch_threads": torch.get_num_threads(),
            "device": "cpu",
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "processor": platform.processor(),
        },
    }
    (args.out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(args.out_dir / f"{tag}_embeddings.npz", image=image_emb, text=text_emb, caption_image_idx=caption_image_idx)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"wrote {args.out_dir / (tag + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
