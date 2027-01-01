"""Explain CLEAR matches/switches; never alter labels or tracker output."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_manual_tracking import read, write, iou, sha256


def audit(frames):
    last, previous = {}, {}
    observations, switches = [], []
    counts = Counter()
    for frame in frames:
        gt, pred = frame['gt'], frame['predictions']
        matched = {}
        if gt and pred:
            similarity = np.array([[iou(o['bbox'], p['box']) for p in pred] for o in gt])
            scores = similarity + 1000 * np.array([[previous.get(o['track_id']) == p['track_id'] for p in pred] for o in gt])
            scores[similarity < .5 - np.finfo(float).eps] = 0
            rows, cols = linear_sum_assignment(-scores)
            previous = {}
            for row, col in zip(rows, cols, strict=True):
                if scores[row, col] <= np.finfo(float).eps:
                    continue
                o, p = gt[row], pred[col]
                tid = o['track_id']
                switched = tid in last and last[tid] != p['track_id']
                if switched:
                    switches.append(dict(frame=frame['frame'], gt_id=tid, from_id=last[tid], to_id=p['track_id'],
                                         byte_id=p['byte_id'], gt_class=o['class'], predicted_class=p['class']))
                matched[row] = (p, float(similarity[row, col]), switched)
                last[tid] = previous[tid] = p['track_id']
            # With empty GT/pred, TrackEval CLEAR keeps its prior association state.
        counts.update(TP=len(matched), FN=len(gt)-len(matched), FP=len(pred)-len(matched))
        for row, o in enumerate(gt):
            p, overlap, switched = matched.get(row, (None, None, False))
            observations.append(dict(frame=frame['frame'], gt_id=o['track_id'], gt_class=o['class'],
                                     predicted_id=p['track_id'] if p else None,
                                     byte_id=p['byte_id'] if p else None,
                                     predicted_class=p['class'] if p else None, iou=overlap, switched=switched))
    counts['IDSW'] = len(switches)
    by_gt = defaultdict(list)
    for o in observations:
        by_gt[o['gt_id']].append(o)
    identities = []
    for tid, rows in sorted(by_gt.items()):
        identities.append(dict(gt_id=tid, gt_class=rows[0]['gt_class'], gt_boxes=len(rows),
                               matched_boxes=sum(r['predicted_id'] is not None for r in rows),
                               public_ids=sorted({r['predicted_id'] for r in rows if r['predicted_id'] is not None}),
                               byte_ids=sorted({r['byte_id'] for r in rows if r['byte_id'] is not None}),
                               switches=sum(r['switched'] for r in rows),
                               timeline=[dict(frame=r['frame'], id=r['predicted_id'], byte_id=r['byte_id'],
                                              predicted_class=r['predicted_class']) for r in rows]))
    return dict(counts=dict(counts), identities=identities, switches=switches, observations=observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frames = read(args.output / 'scored-frames.json')
    result = audit(frames)
    official = read(args.output / 'metrics.json')['rows'][0]
    assert result['counts'] == {k: int(official['CLR_'+k if k != 'IDSW' else k]) for k in ['TP', 'FN', 'FP', 'IDSW']}
    result['notes'] = ['Diagnostic matches reproduce official overall TrackEval CLEAR TP/FN/FP/IDSW.',
                       'Public ID is the system output. Byte ID is the underlying ByteTrack identity before the guard.',
                       'Different IDs within one GT trajectory show fragmentation; one ID shared by several GTs shows merging.']
    result['evaluator_sha256'] = sha256(Path(__file__))
    write(args.output / 'identity-audit.json', result)
    for name, rows in [('identity-switches', result['switches']), ('frame-matches', result['observations'])]:
        with (args.output / f'{name}.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    source = read(args.output.parent / 'final-tracking-annotations.json')
    payload = []
    for f, scored in zip(source['frames'], frames, strict=True):
        payload.append(dict(**scored, image='../'+f['image'], source_seconds=f['source_time_seconds'],
                            ignored=f['ignored_regions'], changes=[s for s in result['switches'] if s['frame'] == f['frame_id']]))
    template = Path(__file__).with_name('tracking_review.html').read_text(encoding='utf-8')
    (args.output / 'review.html').write_text(template.replace('__FRAMES__', json.dumps(payload, ensure_ascii=False).replace('</', '<\\/')),
                                             encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k in ['counts', 'identities']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
