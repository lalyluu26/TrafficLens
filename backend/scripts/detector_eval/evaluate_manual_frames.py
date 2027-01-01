"""Evaluate a user-approved detection-label batch at its native resolution; no services or tracker."""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from evaluate_yolov8n import ignored, score, sha256


def main():
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()
    if args.imgsz <= 0:
        raise ValueError('imgsz must be positive')
    doc = json.loads((args.data/'final-annotations.json').read_text(encoding='utf-8'))
    if not doc['frames'] or not all(f['reviewed'] for f in doc['frames']):
        raise ValueError('Labels must be reviewed before evaluation')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    classes = doc['classes']
    ids = [i for i,n in model.names.items() if n in classes]
    if {model.names[i] for i in ids} != set(classes): raise ValueError('Missing checkpoint classes')
    options = dict(imgsz=args.imgsz, device='cpu', conf=.001, iou=.7, max_det=300, rect=True, verbose=False, classes=ids)
    first = cv2.imread(str(args.data/doc['frames'][0]['image']))
    for _ in range(3): model.predict(first, **options)
    rows, latencies = [], []
    for frame in doc['frames']:
        image = cv2.imread(str(args.data/frame['image']))
        if image is None or image.shape[:2] != (frame['height'], frame['width']):
            raise ValueError('Image dimensions do not match annotation')
        started = time.perf_counter()
        result = model.predict(image, **options)[0]
        latencies.append((time.perf_counter()-started)*1000)
        regions = [r['bbox'] for r in frame['ignored_regions']]
        targets = [{'id':o['id'], 'class':o['class'], 'box':o['bbox']} for o in frame['objects']]
        predictions = [{'class':model.names[int(cls)],'confidence':float(conf),'box':box}
                       for box,conf,cls in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist(),result.boxes.cls.tolist())]
        rows.append({'sequence':'dot3_0060_0080','frame':frame['frame_id'],
                     'source_time_seconds':frame['source_time_seconds'],
                     'targets':[g for g in targets if not ignored(g['box'],regions)],
                     'predictions':[p for p in predictions if not ignored(p['box'],regions)],
                     'ignored_gt':sum(ignored(g['box'],regions) for g in targets),
                     'ignored_predictions':sum(ignored(p['box'],regions) for p in predictions)})
        print(f"Evaluated {len(rows)}/{len(doc['frames'])}",flush=True)
    metrics, curves = score(rows,.25,classes)
    for row in metrics:
        row.pop('gt_vehicles')  # Per-frame IDs cannot establish unique physical vehicles.
    summary = {'configuration':{'classes':classes,'imgsz':args.imgsz,'operating_conf':.25,'ap_conf':.001,'iou_match':.5,
               'nms_iou':.7,'device':'cpu','batch':1,'warmup':3,'ignore_policy':'GT and predictions >=50% inside one region excluded'},
               'environment':{'torch':torch.__version__,'ultralytics':ultralytics.__version__,'opencv':cv2.__version__,
                              'torch_threads':torch.get_num_threads()},
               'annotation_sha256':sha256(args.data/'final-annotations.json'),'checkpoint_sha256':sha256(args.weights),
               'evaluator_sha256':sha256(__file__),'scorer_sha256':sha256(Path(__file__).with_name('evaluate_yolov8n.py')),
               'approval_method':doc.get('approval_method'),'annotation_origin':doc.get('annotation_origin'),
               'frames':len(rows),'rows':metrics,'unique_vehicle_counts_available':False,
               'map50':statistics.mean(r['ap50'] for r in metrics if r['scope']=='all' and r['class'] in classes and r['ap50'] is not None),
               'predict_mean_ms':statistics.mean(latencies),'latency_confidence':.001,
               'limitations':['20 correlated frames from one 20-second segment','Assistant visual draft approved in bulk by user; not double annotated',
                              'Suggested ignored regions approved with same batch','Preliminary detection-only result; no attributes or tracking']}
    (args.output/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (args.output/'metrics.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    (args.output/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for cls,(recall,precision) in curves.items():
        if recall: plt.step(recall,precision,where='post',label=cls)
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.xlim(0,1); plt.ylim(0,1.02); plt.legend(); plt.tight_layout()
    plt.savefig(args.output/'pr_curve.png',dpi=160); plt.close()
    print(json.dumps({k:v for k,v in summary.items() if k in ['frames','rows','map50','predict_mean_ms']},indent=2),flush=True)


if __name__=='__main__': main()
