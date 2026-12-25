"""Bước 2: chấm các biến thể bộ theo dõi ở 2 ảnh/giây theo định danh tham chiếu lấy từ ByteTrack ở ~30 ảnh/giây (cùng phát hiện,
file .dets.json của pseudo_gt_detect.py). Định danh tham chiếu KHÔNG phải nhãn người: chỉ dùng để so các biến thể với nhau.

  link P/R : trong các cặp quan sát liên tiếp cùng track, bao nhiêu % cùng định danh tham chiếu / bao nhiêu % cặp thật được nối
  purity   : phần quan sát của một track đã lưu (>= 2 khung) thuộc vật chiếm đa số
  found    : số vật (>= 2 khung ở 2 ảnh/giây) chiếm đa số ở ít nhất một track đã lưu, tức tra cứu ra được / tổng số vật"""
from __future__ import annotations
import argparse, csv, itertools, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np, supervision as sv
from trackers import ByteTrackTracker
from trackers.utils.iou import BaseIoU, BIoU

SMALL = ("person", "motorcycle", "bicycle")
LOW = dict(track_activation_threshold=0.25, high_conf_det_threshold=0.3)
ORIG = dict(track_activation_threshold=0.3, high_conf_det_threshold=0.5)


class Gated(BaseIoU):
    """BIoU, 0 when the areas differ by more than `ratio`; optional factor from colour histograms (looked up by box)."""
    def __init__(self, buffer, ratio=0.0, hist=None, hmin=0.0):
        self.b, self.ratio, self.hist, self.hmin = BIoU(buffer), ratio, hist, hmin
    def _compute(self, a, b):
        m = self.b._compute(a, b)
        if self.ratio and m.size:
            sa, sb = ((x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]) for x in (a, b))
            r = sa[:, None] / np.maximum(sb[None, :], 1e-6)
            m = np.where((r > self.ratio) | (r < 1 / self.ratio), 0.0, m)
        return m


def track(frames, group, make):
    """[[track id | -1] per detection] per frame; class_id carries the detection index."""
    trs, out = {}, []
    for t, dets in frames:
        ids = [-1] * len(dets)
        for g in ((0, 1) if group else (0,)):
            tr = trs.get(g) or trs.setdefault(g, make())
            sel = [i for i, d in enumerate(dets) if not group or (d[0] in SMALL) == bool(g)]
            d = sv.Detections(xyxy=np.array([dets[i][2] for i in sel], dtype=np.float32).reshape(-1, 4),
                              confidence=np.array([dets[i][1] for i in sel], dtype=np.float32), class_id=np.array(sel, dtype=int))
            r = tr.update(d, timestamp=t)
            if len(r):
                for i, tid in zip(r.class_id, r.tracker_id):
                    if tid >= 0:
                        ids[int(i)] = int(tid) * 2 + g
        out.append(ids)
    return out


def score(frames, gt, pred, max_gap=3.0):
    def links(ids):
        last, res = {}, set()
        for k, row in enumerate(ids):
            for i, x in enumerate(row):
                if x >= 0:
                    if x in last and frames[k][0] - frames[last[x][0]][0] <= max_gap + 0.01:
                        res.add((last[x], (k, i)))
                    last[x] = (k, i)
        return res
    obs, members = defaultdict(list), defaultdict(list)
    for k, row in enumerate(pred):
        for i, x in enumerate(row):
            if x >= 0:
                obs[x].append((k, i))
            if gt[k][i] >= 0:
                members[gt[k][i]].append((k, i))
    cls_of = {g: Counter(frames[k][1][i][0] for k, i in m).most_common(1)[0][0] for g, m in members.items()}
    real = {g for g, m in members.items() if len(m) >= 2}
    kept = {x: o for x, o in obs.items() if len(o) >= 2}
    G, P = links(gt), {l for l in links(pred) if gt[l[0][0]][l[0][1]] >= 0 and gt[l[1][0]][l[1][1]] >= 0}
    ok = {l for l in P if gt[l[0][0]][l[0][1]] == gt[l[1][0]][l[1][1]]}
    # pairs of G that end in the same track, consecutive or not
    joined = sum(pred[a][i] >= 0 and pred[a][i] == pred[b][j] for (a, i), (b, j) in G)
    major = {x: Counter(gt[k][i] for k, i in o).most_common(1)[0] for x, o in kept.items()}
    found = {g for g, _ in major.values()} & real
    small = lambda g: cls_of[g] in SMALL
    return dict(prec=len(ok) / max(1, len(P)), rec=joined / max(1, len(G)),
                purity=sum(n for _, n in major.values()) / max(1, sum(len(o) for o in kept.values())),
                found=len(found), real=len(real), found_small=sum(map(small, found)), real_small=sum(map(small, real)), tracks=len(kept))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dets", nargs="+"); ap.add_argument("--out", required=True); a = ap.parse_args()
    data = {}
    for f in a.dets:
        d = json.loads(Path(f).read_text()); dense = [(r["t"], r["dets"]) for r in d["frames"]]; s = [k for k, r in enumerate(d["frames"]) if r["s"]]
        for gt_iou in (0.1, 0.3):
            ids = track(dense, True, lambda: ByteTrackTracker(lost_track_buffer=30, frame_rate=30, minimum_consecutive_frames=1, minimum_iou_threshold=gt_iou, **LOW))
            data[(Path(f).stem[-10:-5], gt_iou)] = ([dense[k] for k in s], [ids[k] for k in s])
    rows = []
    grid = [("orig", False, 0.0, 0.1, 3.0, 0.0, ORIG)] + [("low", g, b, m, l, r, LOW) for g, b, m, l, r in
            itertools.product((False, True), (0.0, 0.3, 0.5), (0.1, 0.2, 0.3), (1.0, 2.0, 3.0), (0.0, 2.0, 3.0))]
    for name, g, b, m, lost, ratio, kw in grid:
        for (video, gt_iou), (frames, gt) in data.items():
            pred = track(frames, g, lambda: ByteTrackTracker(lost_track_buffer=int(lost * 30), frame_rate=2, minimum_consecutive_frames=1,
                                                             minimum_iou_threshold=m, iou=Gated(b, ratio), **kw))
            rows.append({"video": video, "gt_iou": gt_iou, "thr": name, "group": int(g), "buffer": b, "min_iou": m, "lost": lost, "size_ratio": ratio,
                         **{k: round(v, 3) for k, v in score(frames, gt, pred).items()}})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0]); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")
