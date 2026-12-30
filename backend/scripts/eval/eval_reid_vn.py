"""Cross-camera Re-ID baseline on two Vietnamese vehicle sets, before deciding whether OSNet is trained again.

Sets (nothing here was used to train by this repository)
  khoa        github.com/Khoa-Nguyen-Truong/Vehicle-Re-ID-Dataset (Apache-2.0), images/test: 60 vehicles, one image per
              camera. Every image is a query against all images of the OTHER camera (120 queries, 60 candidates each).
  truck_cam1  kaggle thurdayafternoon/vehicle-reid-mtmc-output (licence "Unknown"), test(cam1): query camera 1,
              gallery cameras 2 and 3 (171 vehicles: trucks, buses, cars)
  truck_cam2  same source, train_test(cam2): query camera 2, gallery cameras 1 and 3
In all three the gallery never contains an image of the query's own camera.
Cameras 1 and 3 see the front of the vehicles, camera 2 the rear and almost without colour, so the truck sets are also
scored per gallery camera: 1-3 is front to front, everything with camera 2 is front to rear.

Methods and metrics are those of eval_reid_more.py (hist, clip, osnet, mobilenetv2, resnet50; rank1/5/10, map_full),
plus osnet_sq: the same OSNet weights with a 256 x 256 input instead of the 256 x 128 the app uses.

Run from the repository root (CPU is enough; data in backend/data/eval/, git-ignored, see backend/scripts/nlsearch/README.md):
  python -X utf8 backend/scripts/eval/eval_reid_vn.py extract --method osnet [--threads 4]
  python -X utf8 backend/scripts/eval/eval_reid_vn.py score
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_reid_more as more  # noqa: E402

EVAL = more.BACKEND / "data" / "eval"
KHOA = EVAL / "khoa_reid" / "src"
TRUCK = EVAL / "truck3cam" / "src" / "Vehicle_ReID_MTMC" / "train_test_model_reid"
TRUCK_DIRS = {
    "truck_cam1": (TRUCK / "test(cam1)" / "my_vehicle_eval" / "query", TRUCK / "test(cam1)" / "my_vehicle_eval" / "bounding_box_test"),
    "truck_cam2": (TRUCK / "train_test(cam2)" / "vehicle_reid_dataset" / "query",
                   TRUCK / "train_test(cam2)" / "vehicle_reid_dataset" / "bounding_box_test"),
}
WORK = EVAL / "reid_vn"
METHODS = ("hist", "clip", "osnet", "osnet_sq", "mobilenetv2", "resnet50")
SETS = ("khoa", *TRUCK_DIRS)
Item = tuple[Path, str, str]  # file, vehicle, camera


def read_khoa(root: Path) -> list[Item]:
    """images/test/<type>_<number>_cam<k>.jpg; the number restarts for each type, so the vehicle is type + number."""
    out = []
    for name in (root / "test.txt").read_text(encoding="utf-8").split():
        kind, number, camera = Path(name).stem.split("_")
        out.append((root / "images" / "test" / name, f"{kind}_{number}", camera))
    return out


def read_market(folder: Path) -> list[Item]:
    """<vehicle>_c<camera>_f<frame>.jpg"""
    return [(p, p.name.split("_")[0], p.name.split("_")[1]) for p in sorted(folder.glob("*.jpg"))]


def splits(name: str) -> tuple[list[Item], list[Item]]:
    if name == "khoa":
        items = read_khoa(KHOA)
        return items, items
    query, gallery = (read_market(folder) for folder in TRUCK_DIRS[name])
    return query, gallery


def key(path: Path) -> str:
    """Images that occur in both truck splits have the same name and the same content (checked by all_images)."""
    return f"{'khoa' if KHOA in path.parents else 'truck'}/{path.name}"


def all_images() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in SETS:
        for part in splits(name):
            for path, _, _ in part:
                first = found.setdefault(key(path), path)
                if first != path and first.stat().st_size != path.stat().st_size:
                    raise SystemExit(f"{path.name}: two different images share this name")
    return found


def load_method(method: str):
    if method == "hist":
        return more.hist_features
    if method == "clip":
        return more.load_clip()
    if method == "resnet50":
        return more.load_resnet50()
    if method != "osnet_sq":
        return more.load_app_reid(method)
    run = more.load_app_reid("osnet")
    from torchvision import transforms as T

    embedder = run.__self__
    embedder.transform = T.Compose([T.Resize((256, 256)), *embedder.transform.transforms[1:]])
    return run


def extract(method: str, threads: int, batch: int, limit: int) -> None:
    if method != "hist":
        import torch

        torch.set_num_threads(threads)
        # The OSNet / MobileNetV2 checkpoints produce denormal floats, about 20 times slower on this CPU. The features
        # stay the same (checked on 4 images per model, see backend/scripts/nlsearch/README.md).
        torch.set_flush_denormal(True)
    images = list(all_images().items())[: limit or None]
    run = load_method(method)
    parts, start = [], time.perf_counter()
    for i in range(0, len(images), batch):
        parts.append(run([more.read_bgr(path) for _, path in images[i:i + batch]]))
    seconds = time.perf_counter() - start
    print(f"{method}: {len(images)} images in {seconds:.1f}s = {len(images) / seconds:.1f} images/s", flush=True)
    if limit:
        return
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"{method}.npz", keys=np.array([k for k, _ in images]), features=np.concatenate(parts).astype(np.float32))


def evaluate(features: dict[str, np.ndarray], query: list[Item], gallery: list[Item]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """One value per query and metric; a query is compared only with images of other cameras.

    Queries are processed per camera because each camera has its own candidates. Queries without a correct
    candidate cannot be scored and are left out, as Re-ID benchmarks do."""
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    kept: list[str] = []
    for camera in sorted({c for _, _, c in query}):
        g = [x for x in gallery if x[2] != camera]
        known = {v for _, v, _ in g}
        q = [x for x in query if x[2] == camera and x[1] in known]
        if not q:
            continue
        a, b = (np.stack([features[key(p)] for p, _, _ in part]) for part in (q, g))
        values = more.ranking_metrics(a @ b.T, np.array([v for _, v, _ in q]), np.array([v for _, v, _ in g]))
        for name in ("rank1", "rank5", "rank10", "map_full"):
            out[name].append(values[name])
        kept += [v for _, v, _ in q]
    return {k: np.concatenate(v) for k, v in out.items()}, np.array(kept)


def score() -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=more.BACKEND, capture_output=True, text=True).stdout.strip()
    result = {"commit": commit, "command": "python -X utf8 " + " ".join(sys.argv), "sets": {}}
    for name in SETS:
        query, gallery = splits(name)
        entry = {"query_images": len(query), "gallery_images": len(gallery), "methods": {}}
        for method in METHODS:
            file = WORK / f"{method}.npz"
            if not file.is_file():
                continue
            data = np.load(file)
            x = data["features"] / np.linalg.norm(data["features"], axis=1, keepdims=True)
            vectors = dict(zip(data["keys"].tolist(), x))
            values, vehicles = evaluate(vectors, query, gallery)
            row = {k: round(float(v.mean()) * 100, 2) for k, v in values.items()}
            row["rank1_ci95"] = [round(v * 100, 2) for v in more.bootstrap_ci(values["rank1"], vehicles)]
            row["map_full_ci95"] = [round(v * 100, 2) for v in more.bootstrap_ci(values["map_full"], vehicles)]
            if name == "khoa":
                kinds = np.array([v.split("_")[0] for v in vehicles])
                row["rank1_by_type"] = {k: [round(float(values["rank1"][kinds == k].mean()) * 100, 2), int((kinds == k).sum())]
                                        for k in sorted(set(kinds.tolist()))}
            else:
                row["by_gallery_camera"] = {}
                for camera in sorted({c for _, _, c in gallery}):
                    part, who = evaluate(vectors, query, [x for x in gallery if x[2] == camera])
                    row["by_gallery_camera"][camera] = {k: round(float(part[k].mean()) * 100, 2) for k in ("rank1", "map_full")} | {"queries": len(who)}
            entry["queries"], entry["vehicles"] = len(vehicles), len(set(vehicles.tolist()))
            entry["methods"][method] = row
            print(f"{name:11s}{method:12s}" + "  ".join(f"{k}={v}" for k, v in row.items()))
        result["sets"][name] = entry
    (WORK / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Wrote", WORK / "results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="only time the first N images; nothing is written")
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.method, args.threads, args.batch, args.limit)
    else:
        score()


if __name__ == "__main__":
    main()
