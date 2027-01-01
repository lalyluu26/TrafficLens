"""Audit the training data, car model, routing and held-out colour scores."""
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

from fit_reviewed import train_head
from fit_ua_cars import inputs, infer
from train_reviewed import OLD, data, digest, read_csv, save, table
from ua_cars import BASE, select_views, split


def summarize(rows):
    n = len(rows)
    hits = sum(a==b for a,b in rows)
    covered = sum(b is not None for a,b in rows)
    relaxed = sum(a==b or {a,b}=={'white','silver'} for a,b in rows)
    return dict(valid=n,correct=hits,predicted=covered,accuracy=hits/n,
                relaxed_correct=relaxed,relaxed_accuracy=relaxed/n)


def check(out):
    frozen = data(out/'frozen.json')
    for folder,key in [(BASE,'base'),(out,'files')]:
        assert all(digest(folder/k)==v for k,v in frozen[key].items())
    initial,extra,test = split()
    manifest = read_csv(out/'ua_views.csv')
    for row,original in zip(manifest,select_views(extra),strict=True):
        assert all(row[k]==str(v) for k,v in original.items())
        path = out/original['path']
        assert digest(path)==row['sha256']
        image = cv2.imdecode(np.fromfile(path,np.uint8),1)
        assert image.shape[:2]==(original['bottom']-original['top'],original['right']-original['left'])
    assert len({r['path'] for r in manifest})==len(manifest)
    counts = Counter(r['sample_id'] for r in manifest)
    for row,ref in zip(read_csv(out/'ua_cars.csv'),extra,strict=True):
        assert all(row[k]==ref[k] for k in ('sample_id','track_id','video_id','vehicle_type','color'))
        assert int(row['views'])==counts[ref['sample_id']]
    ex,features = inputs(out)
    model,settings = train_head(ex,'color')
    assert settings==data(out/'model/training.json')
    with np.load(out/'model/car_color.npz',allow_pickle=False) as saved:
        assert all(np.array_equal(saved[k],v) for k,v in model.items())
    pred = infer(out,features)
    assert pred == data(out/'predictions.json')
    prior = data(BASE/'predictions.json')
    mapping = data(OLD/'official-report/report.json')['mapping']
    assert {r['sample_id']:mapping[r['sample_id']] for r in test if r['sample_id'] in mapping} == {
        sid:v['track_id'] for sid,v in pred.items()}
    for sid,p in pred.items():
        expected = prior[sid].copy()
        if expected['vehicle_type']=='car':
            expected['color']=p['color']
        assert expected==p
    report = data(out/'report.json')
    for name,stats in data(BASE/'report.json').items():
        if name not in ('color','color_white_silver'):
            assert stats==report[name]
    subset = [r for r in test if r['color'] not in ('unknown','')]
    def pairs(rows):
        return [(r['color'],pred.get(r['sample_id'],{}).get('color')) for r in rows]
    total = summarize(pairs(subset))
    for key,prefix in [('color',''),('color_white_silver','relaxed_')]:
        m = report[key]
        assert (total['valid'],total['predicted'])==(m['valid'],m['predicted'])
        assert total[prefix+'correct']==m['correct'] and total[prefix+'accuracy']==m['accuracy']
    groups = []
    for field in ('vehicle_type','video_id','color'):
        for val in sorted({r[field] for r in subset}):
            rows = [r for r in subset if r[field]==val]
            groups.append(dict(field=field,value=val,**summarize(pairs(rows))))
    table(out/'color_groups.csv',groups)
    save(out/'verification.json',dict(passed=True,initial=len(initial),additional=len(extra),
         train=len(initial)+len(extra),car_train=len(ex),test=len(test),matched=len(pred),
         images_checked=len(manifest),unique_ua_cars=len(counts),car_model_refit=True,
         disjoint_videos=True,base_mapping_preserved=True,only_predicted_car_colors_updated=True,
         independent_color_counts=total,hashes={k:digest(out/k) for k in
         ['frozen.json','test.json','predictions.json','metrics.csv','report.json','color_groups.csv','scores_by_label.csv']}))
    print('PASS',total)


if __name__=='__main__':
    check(Path(sys.argv[1]))
