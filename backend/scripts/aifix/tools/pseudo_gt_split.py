"""Bước 2b: tách track khi vật đổi (histogram màu HSV của ảnh cắt khác hẳn và khung không chồng), và ảnh hưởng của số ảnh/giây.
Dùng cùng dữ liệu và thước đo như pseudo_gt_eval.py; histogram chỉ có ở các khung 2 ảnh/giây (ảnh JPEG đã lưu)."""
from __future__ import annotations
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/w")
from pseudo_gt_eval import LOW, ORIG, SMALL, Gated, score, track
from trackers import ByteTrackTracker


def hist(img, box):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
    c = img[max(0, int(y1 + .1 * h)):int(y2 - .1 * h) + 1, max(0, int(x1 + .1 * w)):int(x2 - .1 * w) + 1]
    if c.size == 0: return None
    v = cv2.calcHist([cv2.cvtColor(c, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return v / max(1.0, v.sum())


bc = lambda a, b: float(np.sqrt(a * b).sum())  # Bhattacharyya coefficient, 1 = same histogram


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def split(frames, ids, H, thr, guard=0.3):
    last, cur, nxt, out = {}, {}, 10 ** 6, []
    for k, row in enumerate(ids):
        new = []
        for i, x in enumerate(row):
            if x < 0: new.append(x); continue
            box, h = frames[k][1][i][2], H[k][i]
            if x in last and h is not None and last[x][1] is not None and iou(last[x][0], box) < guard and bc(last[x][1], h) < thr:
                nxt += 1; cur[x] = nxt
            last[x] = (box, h if h is not None else last.get(x, (0, None))[1]); new.append(cur.get(x, x))
        out.append(new)
    return out


ap = argparse.ArgumentParser(); ap.add_argument("dets", nargs="+"); ap.add_argument("--out", required=True); a = ap.parse_args()
bt = lambda lost=3.0, fps=2, m=0.1, b=0.5, r=0.0, kw=LOW: (lambda: ByteTrackTracker(lost_track_buffer=int(lost * 30), frame_rate=fps, minimum_consecutive_frames=1, minimum_iou_threshold=m, iou=Gated(b, r), **kw))
rows, sims = [], {True: [], False: []}
for f in map(Path, a.dets):
    d = json.loads(f.read_text()); fr = d["frames"]; dense = [(r["t"], r["dets"]) for r in fr]; name = f.stem[-10:-5]
    gtd = track(dense, True, lambda: ByteTrackTracker(lost_track_buffer=30, frame_rate=30, minimum_consecutive_frames=1, minimum_iou_threshold=0.1, **LOW))
    s = [k for k, r in enumerate(fr) if r["s"]]; frames, gt = [dense[k] for k in s], [gtd[k] for k in s]
    H = []
    for k in s:
        img = cv2.imread(str(f.parent / f"{f.name[:-len('.dets.json')]}_{fr[k]['idx']:05d}.jpg")); H.append([hist(img, x[2]) for x in fr[k]["dets"]])
    base = track(frames, True, bt()); seen = {}
    for k, row in enumerate(base):  # similarity of consecutive observations of a track: same / other object
        for i, x in enumerate(row):
            if x < 0: continue
            if x in seen:
                p, j = seen[x]
                if gt[p][j] >= 0 and gt[k][i] >= 0 and iou(frames[p][1][j][2], frames[k][1][i][2]) < 0.3 and H[p][j] is not None and H[k][i] is not None:
                    sims[gt[p][j] == gt[k][i]].append((name, bc(H[p][j], H[k][i])))
            seen[x] = (k, i)
    for g in (False, True):
        for lost in (1.0, 2.0, 3.0):
            for r in (0.0, 3.0):
                pred = track(frames, g, bt(lost, r=r))
                for thr in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                    rows.append(dict(video=name, fps=2, group=int(g), lost=lost, ratio=r, split=thr, **{k: round(v, 3) for k, v in score(frames, gt, split(frames, pred, H, thr) if thr else pred).items()}))
    # number of frames per second: same objects (>= 2 observations at 2 fps) for every row
    real = {g for g, n in Counter(x for row in gt for x in row if x >= 0).items() if n >= 2}
    cls = {}
    for (t, dets), row in zip(dense, gtd):
        for det, x in zip(dets, row): cls.setdefault(x, Counter())[det[0]] += 1
    small = {g for g in real if cls[g].most_common(1)[0][0] in SMALL}
    dt = np.median(np.diff([t for t, _ in dense]))
    for fps in (1, 2, 3, 4, 5, 10):
        step = max(1, round(1 / fps / dt)); sub = range(0, len(dense), step); F, G = [dense[k] for k in sub], [gtd[k] for k in sub]
        for label, g, mk in (("orig", False, bt(fps=fps, b=0.0, kw=ORIG)), ("fix", True, bt(fps=fps))):
            pred = track(F, g, mk); obs = {}
            for k, row in enumerate(pred):
                for i, x in enumerate(row):
                    if x >= 0: obs.setdefault(x, []).append(G[k][i])
            kept = [o for o in obs.values() if len(o) >= 2]; major = {Counter(o).most_common(1)[0][0] for o in kept}
            pur = sum(Counter(o).most_common(1)[0][1] for o in kept) / max(1, sum(map(len, kept)))
            print(f"FPS {name} {fps:2d}/s {label:4} found {len(major & real)}/{len(real)} small {len(major & small)}/{len(small)} purity {pur:.2f} tracks {len(kept)}")
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0]); w.writeheader(); w.writerows(rows)
for v in ("a2sj6", "wzjlu", "xyuio"):
    t, n = [x for q, x in sims[True] if q == v], [x for q, x in sims[False] if q == v]
    auc = np.mean([[(x > y) + .5 * (x == y) for y in n] for x in t]) if t and n else float("nan")
    print(f"HIST {v} same n={len(t)} mean={np.mean(t):.2f} | other n={len(n)} mean={np.mean(n):.2f} | AUC={auc:.2f}")
