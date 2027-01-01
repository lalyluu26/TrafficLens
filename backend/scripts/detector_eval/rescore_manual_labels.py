"""Rescore immutable saved predictions against a corrected, user-approved label version."""
import argparse
import copy
import csv
import json
import os
import statistics
from pathlib import Path
from evaluate_yolov8n import ignored, score, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    doc=json.loads((args.data/'final-annotations.json').read_text(encoding='utf-8'))
    if not all(f['reviewed'] for f in doc['frames']): raise ValueError('Unreviewed labels')
    old=json.loads((args.source/'metrics.json').read_text())
    records=[json.loads(line) for line in (args.source/'predictions.jsonl').read_text().splitlines()]
    by_frame={f['frame_id']:f for f in doc['frames']}
    assert {r['frame'] for r in records}==set(by_frame)
    for row in records:
        frame=by_frame[row['frame']]
        regions=[r['bbox'] for r in frame['ignored_regions']]
        targets=[{'id':o['id'],'class':o['class'],'box':o['bbox']} for o in frame['objects']]
        # Saved predictions already had the original ignore policy applied. Reject region changes.
        previous={g['id']:g['box'] for g in row['targets']}
        kept=[g for g in targets if not ignored(g['box'],regions)]
        if {g['id']:g['box'] for g in kept}!=previous:
            raise ValueError('Box/ignore region changed: cached filtered predictions are insufficient')
        row['targets']=kept
    rows,curves=score(records,.25,doc['classes'])
    for row in rows: row.pop('gt_vehicles')
    metrics=copy.deepcopy(old)
    metrics.update(rows=rows,annotation_sha256=sha256(args.data/'final-annotations.json'),
                   map50=statistics.mean(r['ap50'] for r in rows if r['scope']=='all' and r['class'] in doc['classes'] and r['ap50'] is not None),
                   label_revision='user corrected frame20 f20_o5 motorcycle to car',
                   rescoring={'source_metrics_sha256':sha256(args.source/'metrics.json'),
                              'source_predictions_sha256':sha256(args.source/'predictions.jsonl'),
                              'scorer_sha256':sha256(Path(__file__).with_name('evaluate_yolov8n.py')),
                              'inference_repeated':False,'timing_remeasured':False})
    args.output.mkdir(exist_ok=False,parents=True)
    (args.output/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
    with (args.output/'metrics.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.environ.setdefault('MPLCONFIGDIR',str((args.data/'.matplotlib-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for cls,(recall,precision) in curves.items():
        if recall: plt.step(recall,precision,where='post',label=cls)
    plt.xlabel('Recall');plt.ylabel('Precision');plt.legend();plt.tight_layout()
    plt.savefig(args.output/'pr_curve.png',dpi=160);plt.close()
    print(json.dumps({'map50':metrics['map50'],'rows':[r for r in rows if r['scope']=='all']},indent=2))


if __name__=='__main__':main()
