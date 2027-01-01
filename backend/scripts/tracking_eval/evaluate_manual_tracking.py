"""Offline evaluation of the deployed tracker on a reviewed sampled-frame dataset.

Replay runs in the AI image; score runs with the isolated TrackEval package.
No service, database, labels or deployment settings are modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts/aifix'), str(ROOT / 'scripts/detector_eval')]
from evaluate_yolov8n import ignored, iou, sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def labels(data):
    doc = read(data / 'final-tracking-annotations.json')
    detection = read(data / 'final-annotations.json')
    if doc.get('detection_annotation_sha256') != sha256(data / 'final-annotations.json'):
        raise ValueError('Tracking label provenance does not match detection labels')
    if not doc['frames'] or not all(f['reviewed'] for f in doc['frames']):
        raise ValueError('Unreviewed tracking frames')
    assert len(doc['frames']) == len(detection['frames'])
    identity_classes = {}
    for f, d in zip(doc['frames'], detection['frames'], strict=True):
        assert f['frame_id'] == d['frame_id']
        assert [(o['id'], o['class'], o['bbox']) for o in f['objects']] == [
            (o['id'], o['class'], o['bbox']) for o in d['objects']]
        ids = [o['track_id'] for o in f['objects']]
        assert len(ids) == len(set(ids)), 'Duplicate GT identity in one frame'
        for o in f['objects']:
            assert identity_classes.setdefault(o['track_id'], o['class']) == o['class']
    return doc


def replay(args):
    import cv2
    import numpy as np
    import supervision as sv
    import torch
    from ultralytics import YOLO
    from trafficlens.ai.engine import TrackerFactory, CLASS_IDS, ID_CLASSES
    from aifix_overlay import patches

    doc = labels(args.data)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use an empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    images = [cv2.imdecode(np.fromfile(args.data / f['image'], np.uint8), cv2.IMREAD_COLOR)
              for f in doc['frames']]
    assert all(im is not None and im.shape[:2] == (f['height'], f['width'])
               for im, f in zip(images, doc['frames'], strict=True))
    model = YOLO(str(args.weights))
    options = dict(imgsz=960, device='cpu', conf=.001, iou=.7, max_det=300, rect=True,
                   verbose=False, classes=[CLASS_IDS[c] for c in doc['classes']])
    for _ in range(3):
        model.predict(images[0], **options)
    raw = []
    for f, image in zip(doc['frames'], images, strict=True):
        result = model.predict(image, **options)[0]
        raw.append({'frame': f['frame_id'], 'source_time_seconds': f['source_time_seconds'],
                    'predictions': [{'class': model.names[int(c)], 'confidence': float(p), 'box': box}
                                    for box, p, c in zip(result.boxes.xyxy.tolist(),
                                                        result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=True)]})
        print(f"Detected {len(raw)}/{len(images)}", flush=True)
    # Verify that rerunning before ignore filtering reproduces the accepted detector operating point.
    old_path = args.data / 'evaluation-imgsz960-label-v2/predictions.jsonl'
    old = [json.loads(line) for line in old_path.read_text(encoding='utf-8').splitlines()]
    assert len(old) == len(raw)
    compared = 0
    for f, new, previous in zip(doc['frames'], raw, old, strict=True):
        assert new['frame'] == previous['frame'] == f['frame_id']
        regions = [r['bbox'] for r in f['ignored_regions']]
        a = [p for p in new['predictions'] if p['confidence'] >= .25 and not ignored(p['box'], regions)]
        b = [p for p in previous['predictions'] if p['confidence'] >= .25]
        assert len(a) == len(b), 'Detection rerun differs from accepted operating point'
        for x, y in zip(a, b, strict=True):
            assert x['class'] == y['class'] and abs(x['confidence'] - y['confidence']) < 1e-5
            assert np.max(np.abs(np.array(x['box']) - y['box'])) < 1e-3
            compared += 1
    (args.output / 'raw-detections.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in raw), encoding='utf-8')
    config = dict(sample_fps=1, lost_seconds=3., iou_buffer=.5, high_conf=.3, activation=.25,
                  split=.8, detector_confidence=.25, imgsz=960, detector_classes=doc['classes'])
    tracker = patches.LowFpsTrackerFactory(TrackerFactory(1, 3.), .5, .3, .25, .8).create()
    raw_ids = []
    original_update = tracker.tracker.update

    def capture(detections, **kwargs):
        result = original_update(detections, **kwargs)
        raw_ids[:] = list(map(int, result.tracker_id))
        return result

    tracker.tracker.update = capture
    frames, latencies = [], []
    for f, image, detections in zip(doc['frames'], images, raw, strict=True):
        selected = [p for p in detections['predictions'] if p['confidence'] >= .25]
        det = sv.Detections(xyxy=np.array([p['box'] for p in selected], np.float32).reshape(-1, 4),
                            confidence=np.array([p['confidence'] for p in selected], np.float32),
                            class_id=np.array([CLASS_IDS[p['class']] for p in selected], dtype=int))
        patches.CURRENT_FRAME['image'] = image
        started = time.perf_counter()
        result = tracker.update(det, timestamp=f['source_time_seconds'])
        latencies.append((time.perf_counter() - started) * 1000)
        predictions = [dict(track_id=int(tid), byte_id=raw_ids[i], box=list(map(float, box)),
                            confidence=float(p), **{'class': ID_CLASSES[int(c)]})
                       for i, (box, p, c, tid) in enumerate(zip(result.xyxy, result.confidence,
                                                               result.class_id, result.tracker_id, strict=True)) if tid >= 0]
        frames.append(dict(frame=f['frame_id'], source_time_seconds=f['source_time_seconds'],
                           tracker_inputs=len(selected), predictions=predictions,
                           guard_events=tracker._guard.events if len(result) else []))
    sources = [ROOT / 'trafficlens/ai/engine.py', Path(patches.__file__),
               ROOT / 'trafficlens/ai/tracking_guard.py', ROOT / 'trafficlens/ai/continuity.py', Path(__file__)]
    write(args.output / 'replay.json', dict(configuration=config, frames=frames,
        annotation_sha256=sha256(args.data / 'final-tracking-annotations.json'),
        detection_annotation_sha256=sha256(args.data / 'final-annotations.json'),
        checkpoint_sha256=sha256(args.weights), accepted_detection_cache_sha256=sha256(old_path),
        detection_rerun_matching_nonignored_boxes=compared,
        versions={x: importlib.metadata.version(x) for x in ['trackers', 'supervision', 'numpy', 'scipy', 'torch', 'ultralytics']},
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources},
        timing=dict(tracker_mean_ms=statistics.mean(latencies), tracker_median_ms=statistics.median(latencies),
                    tracker_ms_per_frame=latencies, scope='one CPU replay; ByteTrack + public-ID guard; excludes detection, image loading, attributes and service overhead'),
        notes=['Raw detector output is replayed before ignore filtering.',
               'Only the four annotated vehicle classes enter the tracker.',
               'Fresh tracker at first sampled frame; no warm-start history.',
               'Tracker factory matches inspected live settings. Full AI/persistence/linking pipeline is not benchmarked.']))
    print(json.dumps({'frames': len(frames), 'cache_boxes_verified': compared,
                      'tracker_mean_ms': statistics.mean(latencies)}), flush=True)


def mot_row(frame, tid, box, confidence=1):
    x, y, r, b = box
    return [frame, tid, x, y, r-x, b-y, confidence, 1, 1, -1]


def score(args):
    import numpy as np
    sys.path.insert(0, str((ROOT / 'data/tracking-eval-runtime').resolve()))
    import trackeval
    doc = labels(args.data)
    replayed = read(args.output / 'replay.json')
    assert replayed['annotation_sha256'] == sha256(args.data / 'final-tracking-annotations.json')
    assert len(replayed['frames']) == len(doc['frames'])
    frames = []
    ignored_gt = ignored_pred = 0
    for f, r in zip(doc['frames'], replayed['frames'], strict=True):
        assert f['frame_id'] == r['frame']
        regions = [x['bbox'] for x in f['ignored_regions']]
        gt = [o for o in f['objects'] if not ignored(o['bbox'], regions)]
        pred = [p for p in r['predictions'] if not ignored(p['box'], regions)]
        assert len({p['track_id'] for p in pred}) == len(pred)
        ignored_gt += len(f['objects']) - len(gt)
        ignored_pred += len(r['predictions']) - len(pred)
        frames.append(dict(frame=f['frame_id'], gt=gt, predictions=pred))
    write(args.output / 'scored-frames.json', frames)
    identity_map = {tid: i+1 for i, tid in enumerate(sorted({o['track_id'] for f in frames for o in f['gt']}))}
    write(args.output / 'gt-id-map.json', identity_map)
    seq_info = {}
    for scope in ['vehicles_all', *doc['classes']]:
        seq_info[scope] = len(frames)
        gt_dir = args.output / 'mot/gt' / scope / 'gt'
        pred_dir = args.output / 'mot/trackers/bytetrack/data'
        gt_dir.mkdir(parents=True, exist_ok=True)
        pred_dir.mkdir(parents=True, exist_ok=True)
        with (gt_dir / 'gt.txt').open('w', newline='', encoding='utf-8') as g, (pred_dir / f'{scope}.txt').open('w', newline='', encoding='utf-8') as p:
            gw, pw = csv.writer(g), csv.writer(p)
            for f in frames:
                for o in f['gt']:
                    if scope == 'vehicles_all' or o['class'] == scope:
                        gw.writerow(mot_row(f['frame'], identity_map[o['track_id']], o['bbox']))
                for o in f['predictions']:
                    if scope == 'vehicles_all' or o['class'] == scope:
                        pw.writerow(mot_row(f['frame'], o['track_id']+1, o['box'], o['confidence']))
        (gt_dir.parent / 'seqinfo.ini').write_text(
            f'[Sequence]\nname={scope}\nimDir=img1\nframeRate=1\nseqLength={len(frames)}\nimWidth=848\nimHeight=480\nimExt=.png\n', encoding='utf-8')
    ec = {**trackeval.Evaluator.get_default_eval_config(), 'USE_PARALLEL': False, 'PRINT_RESULTS': False,
          'PRINT_CONFIG': False, 'TIME_PROGRESS': False, 'OUTPUT_SUMMARY': True, 'OUTPUT_DETAILED': True, 'PLOT_CURVES': False}
    dc = {**trackeval.datasets.MotChallenge2DBox.get_default_dataset_config(),
          'GT_FOLDER': str(args.output / 'mot/gt'), 'TRACKERS_FOLDER': str(args.output / 'mot/trackers'),
          'TRACKERS_TO_EVAL': ['bytetrack'], 'SKIP_SPLIT_FOL': True, 'DO_PREPROC': False,
          'SEQ_INFO': seq_info, 'PRINT_CONFIG': False}
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    raw, messages = trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)], metrics)
    if messages['MotChallenge2DBox']['bytetrack'] != 'Success':
        raise RuntimeError(messages)
    fields = {'HOTA': ['HOTA', 'DetA', 'AssA', 'LocA'],
              'CLEAR': ['MOTA', 'IDSW', 'Frag', 'CLR_TP', 'CLR_FP', 'CLR_FN', 'CLR_Pr', 'CLR_Re'],
              'Identity': ['IDF1', 'IDP', 'IDR', 'IDTP', 'IDFP', 'IDFN'],
              'Count': ['Dets', 'GT_Dets', 'IDs', 'GT_IDs']}
    rows = []
    for scope in seq_info:
        values = raw['MotChallenge2DBox']['bytetrack'][scope]['pedestrian']
        row = {'scope': scope}
        for family, names in fields.items():
            for name in names:
                val = values[family][name]
                row[name] = float(np.mean(val)) if hasattr(val, '__len__') else float(val)
        rows.append(row)
    # Official class-aware combination uses the four per-class sequences (never vehicles_all twice).
    # Predicted public IDs remain unchanged, allowing class changes to be penalised in per-class results.
    result = dict(rows=rows, trackeval_version=importlib.metadata.version('trackeval'),
                  trackeval_metric_sha256={type(m).__name__: sha256(Path(sys.modules[type(m).__module__].__file__)) for m in metrics},
                  configuration=replayed['configuration'], timing=replayed['timing'],
                  annotation_sha256=replayed['annotation_sha256'], frames=len(frames),
                  ignored_gt=ignored_gt, ignored_tracked_predictions=ignored_pred,
                  protocol=['vehicles_all is class-agnostic tracking of the four vehicle classes; per-class rows also punish class errors.',
                            'HOTA, DetA, AssA, LocA are means across TrackEval alpha thresholds .05:.05:.95.',
                            'CLEAR and Identity use IoU >= .5. All reported fractions are in [0,1].',
                            'Symmetric ignore: GT and output predictions >=50% inside any ignored rectangle are excluded after tracking.',
                            'MOT pedestrian class 1 is only an adapter; pedestrian preprocessing disabled.',
                            'Do not use COMBINED_SEQ: vehicles_all duplicates the four class sequences.',
                            'Scores cover only 20 reviewed 1FPS samples, not all source-video frames.'])
    write(args.output / 'metrics.json', result)
    with (args.output / 'metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['replay', 'score'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    if args.phase == 'replay' and args.weights is None:
        parser.error('replay requires --weights')
    (replay if args.phase == 'replay' else score)(args)


if __name__ == '__main__':
    main()
