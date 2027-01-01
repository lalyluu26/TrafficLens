"""Two-stage tracking experiments: immutable detector cache, fixed GT anchor frames.

prepare-context decodes source PTS at a higher rate; detect-context predicts only
unlabelled context images. replay never reads GT objects or changes detections.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
import time

from evaluate_manual_tracking import ROOT, labels, read, write, sha256


def prepare(args):
    import av
    import cv2
    import numpy as np
    doc = labels(args.data)
    manifest = read(args.data / 'manifest.json')
    assert sha256(args.source) == manifest['source_sha256']
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'images').mkdir()
    start, end = manifest['interval_seconds']
    anchors = {round(f['target_time_seconds'], 7): f for f in doc['frames']}
    frames, first = [], None
    with av.open(str(args.source)) as container:
        for number, frame in enumerate(container.decode(video=0), 1):
            if frame.time is None:
                raise ValueError('Missing source PTS')
            if first is None:
                first = frame.time
            second = frame.time - first
            target = start + len(frames) / args.rate
            if second >= end or target >= end:
                break
            if second + 1e-7 < target:
                continue
            image = frame.to_ndarray(format='bgr24')
            anchor = anchors.get(round(target, 7))
            if anchor:
                expected = cv2.imdecode(np.fromfile(args.data / anchor['image'], np.uint8), cv2.IMREAD_COLOR)
                assert anchor['source_frame_id_1based'] == number
                assert abs(anchor['source_time_seconds'] - second) < 1e-7
                assert np.array_equal(expected, image), 'Context anchor differs from reviewed source image'
            name = f'images/frame_{len(frames)+1:04d}.png'
            ok, png = cv2.imencode('.png', image)
            assert ok
            png.tofile(args.output / name)
            frames.append(dict(image=name, source_frame_id_1based=number, source_time_seconds=second,
                               target_time_seconds=target, anchor=anchor['frame_id'] if anchor else None,
                               image_sha256=sha256(args.output / name)))
    assert len(frames) == round((end-start)*args.rate)
    assert [f['anchor'] for f in frames if f['anchor']] == [f['frame_id'] for f in doc['frames']]
    write(args.output / 'context-manifest.json', dict(sample_fps=args.rate, source_sha256=manifest['source_sha256'],
          frames=frames, anchors_verified_pixel_identical=True,
          note='Only 20 anchor frames have reviewed GT. Other images provide tracking context and are not scored.'))
    print(json.dumps(dict(frames=len(frames), anchors=len(anchors)), ensure_ascii=False))


def detect(args):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    manifest = read(args.output / 'context-manifest.json')
    assert sha256(args.weights) == read(args.baseline / 'replay.json')['checkpoint_sha256']
    destination = args.output / 'raw-detections.jsonl'
    if destination.exists():
        raise FileExistsError(destination)
    cached = {r['frame']: r for r in (json.loads(line) for line in
              (args.baseline / 'raw-detections.jsonl').read_text(encoding='utf-8').splitlines())}
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = YOLO(str(args.weights))
    options = dict(imgsz=960, device='cpu', conf=.001, iou=.7, max_det=300, rect=True,
                   verbose=False, classes=[2, 3, 5, 7])
    first = cv2.imread(str(args.output / manifest['frames'][0]['image']))
    for _ in range(3):
        model.predict(first, **options)
    rows, times = [], []
    for f in manifest['frames']:
        if f['anchor']:
            previous = cached[f['anchor']]
            assert abs(previous['source_time_seconds'] - f['source_time_seconds']) < 1e-7
            predictions = previous['predictions']
        else:
            image = cv2.imread(str(args.output / f['image']))
            started = time.perf_counter()
            result = model.predict(image, **options)[0]
            times.append((time.perf_counter()-started)*1000)
            predictions = [{'class': model.names[int(c)], 'confidence': float(p), 'box': box}
                           for box, p, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                               result.boxes.cls.tolist(), strict=True)]
        rows.append(dict(frame=len(rows)+1, anchor=f['anchor'], source_time_seconds=f['source_time_seconds'],
                         predictions=predictions))
        if len(rows) % 10 == 0:
            print(f'Detection context {len(rows)}/{len(manifest["frames"])}', flush=True)
    destination.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    write(args.output / 'detector-provenance.json', dict(checkpoint_sha256=sha256(args.weights),
          baseline_cache_sha256=sha256(args.baseline / 'raw-detections.jsonl'), new_context_images=len(times),
          reused_anchors=len(cached), detection_mean_ms=statistics.mean(times),
          options=options, versions=dict({x: importlib.metadata.version(x) for x in ['torch', 'ultralytics', 'numpy']}, opencv=cv2.__version__)))


def replay(args):
    import cv2
    import numpy as np
    import supervision as sv
    from trafficlens.ai.engine import TrackerFactory, CLASS_IDS, ID_CLASSES
    from aifix_overlay import patches
    doc = labels(args.data)
    baseline = read(args.baseline / 'replay.json')
    assert baseline['annotation_sha256'] == sha256(args.data / 'final-tracking-annotations.json')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use an empty experiment directory')
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.rate == 1:
        raw_path = args.baseline / 'raw-detections.jsonl'
        raw = [json.loads(line) for line in raw_path.read_text(encoding='utf-8').splitlines()]
        source = [dict(r, anchor=r['frame'], image_path=args.data/f['image'])
                  for r, f in zip(raw, doc['frames'], strict=True)]
    else:
        manifest_path = args.context / 'context-manifest.json'
        if not manifest_path.exists():
            manifest_path = args.context / 'manifest.json'
        manifest = read(manifest_path)
        assert manifest['sample_fps'] == args.rate and (manifest.get('anchors_verified_pixel_identical') or manifest.get('anchors_pixel_identical'))
        raw_path = args.raw_cache or args.context / 'raw-detections.jsonl'
        raw = [json.loads(line) for line in raw_path.read_text(encoding='utf-8').splitlines()]
        source = [dict(r, image_path=args.context/f['image']) for r, f in zip(raw, manifest['frames'], strict=True)]
    baseline_cache = args.anchor_cache or args.baseline/'raw-detections.jsonl'
    anchor_cache = {r.get('anchor') or r['frame']: r for r in (json.loads(line) for line in
                    baseline_cache.read_text(encoding='utf-8').splitlines()) if r.get('anchor', r['frame']) is not None}
    for f in source:
        if f['anchor']:
            assert f['predictions'] == anchor_cache[f['anchor']]['predictions']
    tracker = patches.LowFpsTrackerFactory(TrackerFactory(args.rate, 3.), .5, .3, .25, .8).create()
    raw_ids = []
    update = tracker.tracker.update

    def capture(detections, **kwargs):
        result = update(detections, **kwargs)
        raw_ids[:] = list(map(int, result.tracker_id))
        return result

    tracker.tracker.update = capture
    all_frames, times = [], []
    for f in source:
        image = cv2.imdecode(np.fromfile(f['image_path'], np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        selected = [p for p in f['predictions'] if p['confidence'] >= args.input_confidence]
        det = sv.Detections(xyxy=np.array([p['box'] for p in selected], np.float32).reshape(-1, 4),
                            confidence=np.array([p['confidence'] for p in selected], np.float32),
                            class_id=np.array([CLASS_IDS[p['class']] for p in selected], dtype=int))
        patches.CURRENT_FRAME['image'] = image
        started = time.perf_counter()
        result = tracker.update(det, timestamp=f['source_time_seconds'])
        times.append((time.perf_counter()-started)*1000)
        predictions = [dict(track_id=int(tid), byte_id=raw_ids[i], box=list(map(float, box)), confidence=float(p),
                            **{'class': ID_CLASSES[int(c)]})
                       for i, (box, p, c, tid) in enumerate(zip(result.xyxy, result.confidence,
                                                               result.class_id, result.tracker_id, strict=True)) if tid >= 0]
        cleanup = list(getattr(tracker, 'input_cleanup_events', []))
        all_frames.append(dict(frame=f['frame'], anchor=f['anchor'], source_time_seconds=f['source_time_seconds'],
                               tracker_inputs=len(selected), predictions=predictions,
                               tracker_inputs_after_cleanup=len(selected)-len(cleanup), input_cleanup_events=cleanup,
                               weak_recovery_events=list(getattr(tracker,'weak_recovery_events',[])),
                               guard_events=list(tracker._guard.events) if len(result) else []))
    frames = [dict(f, frame=f['anchor']) for f in all_frames if f['anchor']]
    assert [f['frame'] for f in frames] == [f['frame_id'] for f in doc['frames']]
    sources = [ROOT/'trafficlens/ai/engine.py', Path(patches.__file__), ROOT/'trafficlens/ai/tracking_guard.py',
               ROOT/'trafficlens/ai/continuity.py', Path(__file__)]
    cleanup_source = ROOT/'trafficlens/ai/tracking_inputs.py'
    if cleanup_source.is_file():
        sources.append(cleanup_source)
    snapshots = args.output / 'source-snapshot'
    for p in sources:
        destination = snapshots / p.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(p.read_bytes())
    write(args.output / 'all-tracked-frames.json', all_frames)
    write(args.output / 'replay.json', dict(variant=args.variant, frames=frames,
          configuration=dict(baseline['configuration'], sample_fps=args.rate, scored_anchor_fps=1,
                             detector_confidence=args.input_confidence,
                             weak_recovery_policy=('recent_unique_motion_match' if hasattr(tracker,'weak_recovery_events') else 'native_bytetrack'),
                             cross_class_duplicate_iou=.85,
                             tracker_input_frames=len(source), scored_frames=len(frames)),
          annotation_sha256=baseline['annotation_sha256'], detection_annotation_sha256=baseline['detection_annotation_sha256'],
          checkpoint_sha256=baseline['checkpoint_sha256'], detector_cache_sha256=sha256(raw_path),
          baseline_detector_cache_sha256=sha256(baseline_cache), anchors_detection_identical=True,
          source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources},
          versions={x: importlib.metadata.version(x) for x in ['trackers', 'supervision', 'numpy', 'scipy']},
          timing=dict(tracker_mean_ms=statistics.mean(times), tracker_median_ms=statistics.median(times),
                      tracker_ms_per_frame=times, scope='tracker+guard only, all input frames, CPU; excludes detection/image loading'),
          notes=['Same reviewed GT/ignore policy and identical detector outputs on all 20 scored anchors.',
                 'Context frames have no GT and do not contribute TP/FP/FN or IDSW directly.',
                 'Development experiment tuned after observing this clip; not an independent test score.']))
    print(json.dumps(dict(variant=args.variant, input_frames=len(source), scored_frames=len(frames),
                         tracker_mean_ms=statistics.mean(times))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare-context', 'detect-context', 'replay'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--context', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rate', type=int, choices=[1, 5], default=1)
    parser.add_argument('--variant', default='guard-motion-continuity')
    parser.add_argument('--input-confidence', type=float, default=.25)
    parser.add_argument('--raw-cache', type=Path)
    parser.add_argument('--anchor-cache', type=Path)
    args = parser.parse_args()
    if not 0 < args.input_confidence <= .25:
        parser.error('--input-confidence must be in (0, .25]')
    {'prepare-context': prepare, 'detect-context': detect, 'replay': replay}[args.phase](args)


if __name__ == '__main__':
    main()
