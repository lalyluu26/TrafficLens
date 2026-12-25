"""Shared helpers of the evaluation overlay (backend/scripts/eval). No original file is modified or copied.

- frame sampling: the rule of ``trafficlens.simulator.player.Player._play`` re-applied with OpenCV, so the
  evaluation sees exactly the frames the virtual camera sent (checked against PostgreSQL by export_tracks_mot.py);
- ground truth: MOT files written by the original scripts/detrac_xml_to_mot.py + the UA-DETRAC XML attributes
  (raw vehicle_type, speed) that the MOT file does not carry;
- geometry and metrics: IoU, ignored regions, VOC average precision, retrieval metrics.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

BACKEND = Path(__file__).resolve().parents[2]
REPO = BACKEND.parent
DATA = BACKEND / "data"
EVAL_ROOT = DATA / "eval"
GT_ROOT = DATA / "ground_truth" / "mot"
VIDEO_DIR = DATA / "processed" / "videos"
XML_DIR = DATA / "raw" / "detrac"

# Evaluation pair chosen in the brief: one dense and one sparse camera (MVI_20012 is the same camera as 20011).
SEQUENCES: dict[str, str] = {"MVI_20011": "DETRAC-20011", "MVI_20032": "DETRAC-20032"}
VIDEO_FPS = 25.0  # UA-DETRAC / detrac_to_mp4.py
GT_CLASS_NAMES = {3: "car", 6: "bus", 8: "truck"}  # CLASS_ID of scripts/detrac_xml_to_mot.py, inverted
VEHICLE_CLASSES = ("car", "bus", "truck")  # what UA-DETRAC labels (van → car, others → truck)
TRACK_CLASSES = (*VEHICLE_CLASSES, "other")  # + "other": a truck track the aifix overlay relabelled (lỗi 3)
NON_GT_CLASSES = ("motorcycle", "bicycle", "person")  # detected by TrafficLens, never labelled in UA-DETRAC

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


# --------------------------------------------------------------------------------------------- provenance
def git_head() -> str:
    """HEAD of the repository; inside a container (no git) the value passed by the host in TL_EVAL_GIT_HEAD."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("TL_EVAL_GIT_HEAD") or "unknown"


def log_command(out_dir: Path, note: str = "") -> None:
    """Append the exact command line, time and commit to <out_dir>/commands.log (every number needs one)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    line = " ".join(shlex.quote(a) for a in [Path(sys.executable).name, *sys.argv])
    with (out_dir / "commands.log").open("a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat()}  HEAD={git_head()}  $ {line}{'  # ' + note if note else ''}\n")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def experiment_dir(experiment_id: str) -> Path:
    if not experiment_id or "/" in experiment_id or "\\" in experiment_id:
        raise SystemExit("experiment id must be the folder name printed by performance.py prepare")
    return EVAL_ROOT / experiment_id


# --------------------------------------------------------------------------------------------- sampling
@dataclass
class SampledFrame:
    index: int  # 0-based decoded frame index; UA-DETRAC XML frame num = index + 1
    position: float  # seconds, cv2.CAP_PROP_POS_MSEC / 1000 as the simulator reads it
    frame_no: int  # sequence number the simulator gives the sampled frame (0, 1, 2, ...)

    @property
    def offset_ms(self) -> int:
        return int(self.position * 1000)  # FrameMessage.offset_ms in Player._encode

    @property
    def gt_frame(self) -> int:
        return self.index + 1


def video_duration_seconds(video: Path) -> int:
    """VideoService.probe_video: ceil(frame count / fps), at least 1 (the run's ``duration``)."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    finally:
        capture.release()
    return max(1, int(-(-frames // fps)))


def iter_sampled_frames(video: Path, sample_fps: int, with_images: bool = True) -> Iterator[tuple[SampledFrame, object]]:
    """Player._play from second 0: grab every frame, keep the first one at or after each 1/fps step."""
    import cv2

    duration = video_duration_seconds(video)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video}")
    try:
        step = 1.0 / max(sample_fps, 1)
        next_sample = 0.0
        capture.set(cv2.CAP_PROP_POS_MSEC, 0.0)
        frame_no = 0
        index = -1
        while capture.grab():
            index += 1
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if position >= duration:
                break
            if position + 1e-6 < next_sample:
                continue
            image = None
            if with_images:
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"decoder failed at frame {index} of {video}")
            yield SampledFrame(index, position, frame_no), image
            frame_no += 1
            next_sample += step
    finally:
        capture.release()


def encode_like_simulator(image, max_width: int = 960, quality: int = 80) -> tuple[str, int, int]:
    """Player._encode: resize to TL_FRAME_MAX_WIDTH, JPEG at TL_FRAME_JPEG_QUALITY, Base64."""
    import base64

    import cv2

    h, w = image.shape[:2]
    if w > max_width:
        image = cv2.resize(image, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode(), w, h


# --------------------------------------------------------------------------------------------- ground truth
@dataclass
class GtBox:
    gt_id: int
    cls: str  # car / bus / truck (after the van→car, others→truck mapping of detrac_xml_to_mot.py)
    box: Box
    raw_type: str = ""  # car / van / bus / others (UA-DETRAC)
    speed: float | None = None  # UA-DETRAC "speed" attribute


@dataclass
class SequenceGt:
    name: str
    frames: dict[int, list[GtBox]] = field(default_factory=dict)  # XML frame num → boxes
    ignored: list[Box] = field(default_factory=list)
    raw_type: dict[int, str] = field(default_factory=dict)
    speeds: dict[int, list[tuple[int, float]]] = field(default_factory=dict)  # gt id → [(frame, speed)]

    def vehicles(self) -> set[int]:
        return set(self.raw_type)


def load_gt(seq: str, gt_root: Path = GT_ROOT, xml_dir: Path = XML_DIR) -> SequenceGt:
    gt = SequenceGt(seq)
    attrs: dict[tuple[int, int], tuple[str, float | None]] = {}
    xml = xml_dir / seq / f"{seq}.xml"
    root = ET.parse(xml).getroot()
    for frame in root.iterfind("./frame"):
        num = int(frame.get("num", 0))
        for target in frame.iterfind("./target_list/target"):
            tid = int(target.get("id", 0))
            attr = target.find("attribute")
            raw = (attr.get("vehicle_type") if attr is not None else None) or "others"
            speed = float(attr.get("speed")) if attr is not None and attr.get("speed") is not None else None
            attrs[(num, tid)] = (raw, speed)
            gt.raw_type.setdefault(tid, raw)
            if speed is not None:
                gt.speeds.setdefault(tid, []).append((num, speed))
    with (gt_root / seq / "gt" / "gt.txt").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            f, tid, left, top, w, h, _conf, cls, _vis = line.strip().split(",")
            f, tid = int(f), int(tid)
            raw, speed = attrs.get((f, tid), ("", None))
            box = (float(left), float(top), float(left) + float(w), float(top) + float(h))
            gt.frames.setdefault(f, []).append(GtBox(tid, GT_CLASS_NAMES[int(cls)], box, raw, speed))
    ignored = gt_root / seq / "ignored_regions.txt"
    if ignored.exists():
        for line in ignored.read_text(encoding="utf-8").splitlines():
            if line.strip():
                left, top, w, h = (float(v) for v in line.split(","))
                gt.ignored.append((left, top, left + w, top + h))
    return gt


# GT motion state with the system's definitions (README, "Tra cứu đối tượng đang chuyển động"): still below
# 0.5 px/frame (the stopped_vehicle rule of scripts/detrac/ingest_detrac_events.py); "stopped" when still ≥ 80 %
# of the time; "stop_go" when one still stretch lasts ≥ 3 s; otherwise "moving".
STILL_PX_PER_FRAME = 0.5
STOPPED_SHARE = 0.8
MIN_STOP_SECONDS = 3.0


def gt_motion(samples: list[tuple[int, float]], fps: float = VIDEO_FPS) -> str | None:
    if not samples:
        return None
    samples = sorted(samples)
    still = [s < STILL_PX_PER_FRAME for _, s in samples]
    if sum(still) / len(still) >= STOPPED_SHARE:
        return "stopped"
    longest = run = 0
    previous = None
    for (frame, _), is_still in zip(samples, still):
        run = run + 1 if is_still and (previous is None or frame == previous + 1) else (1 if is_still else 0)
        longest = max(longest, run)
        previous = frame
    return "stop_go" if longest / fps >= MIN_STOP_SECONDS else "moving"


# --------------------------------------------------------------------------------------------- geometry
def iou(a: Box, b: Box) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def covered_share(inner: Box, outer: Box) -> float:
    x1, y1, x2, y2 = max(inner[0], outer[0]), max(inner[1], outer[1]), min(inner[2], outer[2]), min(inner[3], outer[3])
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / area if area > 0 else 0.0


IGNORE_SHARE = 0.5  # a prediction at least half inside one UA-DETRAC ignored region is not scored


def in_ignored(box: Box, regions: Iterable[Box], share: float = IGNORE_SHARE) -> bool:
    return any(covered_share(box, r) >= share for r in regions)


def center_in(cx: float, cy: float, box: Box) -> bool:
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


# --------------------------------------------------------------------------------------------- detection AP
@dataclass
class Pred:
    frame: int
    cls: str
    conf: float
    box: Box


def match_frame(preds: list[Pred], gts: list[GtBox], threshold: float = 0.5, by_class: bool = True):
    """Greedy matching by confidence (VOC/COCO): returns [(pred, gt or None)] and the set of matched gt ids."""
    used: set[int] = set()
    out = []
    for p in sorted(preds, key=lambda p: -p.conf):
        best, best_iou = None, threshold
        for g in gts:
            if g.gt_id in used or (by_class and g.cls != p.cls):
                continue
            value = iou(p.box, g.box)
            if value >= best_iou:
                best, best_iou = g, value
        if best is not None:
            used.add(best.gt_id)
        out.append((p, best))
    return out, used


def average_precision(scored: list[tuple[float, bool]], n_gt: int) -> float | None:
    """VOC all-point interpolated AP from (confidence, is_true_positive) pairs."""
    if n_gt == 0:
        return None
    scored = sorted(scored, key=lambda x: -x[0])
    tp = fp = 0
    recalls, precisions = [], []
    for _, ok in scored:
        tp, fp = tp + ok, fp + (not ok)
        recalls.append(tp / n_gt)
        precisions.append(tp / (tp + fp))
    ap, previous_recall = 0.0, 0.0
    for i, r in enumerate(recalls):
        ap += (r - previous_recall) * max(precisions[i:])
        previous_recall = r
    return ap


# --------------------------------------------------------------------------------------------- retrieval
def retrieval_metrics(ranked_relevance: list[int | None], n_relevant: int, ks=(5, 10, 20)) -> dict:
    """``ranked_relevance``: per returned result, the relevant GT vehicle it finds (None when not relevant).
    A second result finding an already found vehicle counts as not relevant (duplicates do not add recall)."""
    seen: set[int] = set()
    hits = []
    for gt in ranked_relevance:
        new = gt is not None and gt not in seen
        if new:
            seen.add(gt)
        hits.append(new)
    out: dict = {"returned": len(hits), "relevant": n_relevant, "found": len(seen)}
    for k in ks:
        top = hits[:k]
        out[f"p@{k}"] = sum(top) / k if n_relevant else None
        out[f"r@{k}"] = sum(top) / n_relevant if n_relevant else None
    if n_relevant:
        precision_sum, tp = 0.0, 0
        for i, hit in enumerate(hits, start=1):
            if hit:
                tp += 1
                precision_sum += tp / i
        out["ap"] = precision_sum / n_relevant
        first = next((i for i, hit in enumerate(hits, start=1) if hit), None)
        out["rr"] = 1.0 / first if first else 0.0
    else:
        out["ap"] = out["rr"] = None
    return out


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation, same as backend/scripts/performance.py."""
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def mean(values: Iterable[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def group_by(items, key):
    out = defaultdict(list)
    for item in items:
        out[key(item)].append(item)
    return out
