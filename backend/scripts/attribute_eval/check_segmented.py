"""Verify the fixed cohort, train-only selection, prediction routing, and colour metrics."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from fit_segmented import TASKS, decide, infer, load_sets, options, records, training
from fit_reviewed import fit, MISSING
from segment_tracks import PRIOR, requests, sample
from segmented_features import associate
from train_reviewed import OLD, data, digest, save, table
from ua_cars import BASE


def sanity():
    row = dict(kind='motorcycle',offset=[0,0],box=[10,30,70,110],objects=[
        dict(cls=3,box=[14,29,70,111],confidence=.8),
        dict(cls=3,box=[80,30,140,110],confidence=.99),
        dict(cls=0,box=[16,2,57,90],confidence=.9),
        dict(cls=0,box=[17,2,57,90],confidence=.8),
        dict(cls=0,box=[100,1,145,98],confidence=.95)])
    (_,target),people = associate(row,0)
    assert target==row['objects'][0] and len(people)==1 and people[0][1]==row['objects'][2]
    assert len(sample({n:[20,15,100,80] for n in range(25)},150,150))==10
    model = dict(names=np.array(['black','blue','white']),freq=np.ones(3))
    raw = np.array([[.35,.4,.25],[.1,.7,.2]])
    assert decide(model,raw,0,False)==['blue','blue']
    assert decide(model,raw,0,True)==['black','blue']


def stats(pairs,relaxed=False):
    n = len(pairs)
    ok = sum(a==b or (relaxed and {a,b}=={'white','silver'}) for a,b in pairs)
    covered = sum(b not in MISSING for _,b in pairs)
    return dict(valid=n,correct=ok,predicted=covered,accuracy=ok/n,coverage=covered/n,
                accuracy_covered=ok/covered if covered else None)


def independent(test,pred,report,out):
    groups = []
    for name in ('color','shirt_color','helmet_color'):
        values = []
        for row in test:
            for i in range(1,2 if name=='color' else 7):
                field = name if i==1 else name+'_'+str(i)
                if row.get(field) in MISSING:
                    continue
                actual = row[field]
                guess = pred.get(row['sample_id'],{}).get(field)
                values.append((row,i,(actual,guess)))
        pairs = [pair for _,_,pair in values]
        assert stats(pairs)==report[name]
        if name=='color':
            assert stats(pairs,True)==report['color_white_silver']
        else:
            for slot in (1,2):
                assert stats([pair for _,i,pair in values if i==slot])==report[name+'_'+str(slot)]
        for key in ['vehicle_type','video_id','label']:
            parts = {}
            for row,_,pair in values:
                val = pair[0] if key=='label' else row[key]
                parts.setdefault(val,[]).append(pair)
            for val,part in sorted(parts.items()):
                groups.append(dict(task=name,group=key,value=val,**stats(part),
                    relaxed_correct=stats(part,True)['correct'] if name=='color' else ''))
    table(out/'color_groups.csv',groups)


def check(out):
    sanity()
    train,test = data(out/'train.json'),data(out/'test.json')
    assert len(train)==467 and len(test)==109
    assert len({r['sample_id'] for r in train+test})==576
    assert not {r['video_id'] for r in train}&{r['video_id'] for r in test}
    for name in ['train.json','test.json','split.json']:
        assert digest(out/name)==digest(PRIOR/name)
    frozen = data(out/'frozen.json')
    assert frozen['training']==digest(out/'train.json') and frozen['split']==digest(out/'split.json')
    assert frozen['script']==digest(Path(__file__).with_name('fit_segmented.py'))
    assert frozen['reference']==digest(PRIOR/'predictions.json')
    assert all(digest(out/k)==v for k,v in frozen['hashes'].items())
    assert data(out/'regions.json')['script']==digest(Path(__file__).with_name('segmented_features.py'))
    segmentation = data(out/'segmentation.json')
    assert segmentation['script']==digest(Path(__file__).with_name('segment_tracks.py'))
    assert segmentation['segments']==digest(out/'segments.jsonl')
    with (out/'segments.jsonl').open(encoding='utf8') as f:
        for expected,line in zip(requests(),f,strict=True):
            actual = json.loads(line)
            assert all(actual[k]==v for k,v in expected.items())
    sources,hashes = load_sets(out)
    assert hashes==frozen['features']
    params = data(out/'model/training.json')
    for task in TASKS:
        config = params[task]['chosen']
        assert config==max(options(train,sources,task),key=lambda t:t['objective'])
        ex = training(records(train,task,config['source']),sources[config['source']])
        assert Counter(r[2] for r in ex)==params[task]['labels']
        head = fit(ex,config['alpha'])
        with np.load(out/'model'/params[task]['model'],allow_pickle=False) as saved:
            assert all(np.array_equal(v,saved[k]) for k,v in head.items())
        print('Refit',task,len(ex),flush=True)
    pred = infer(out,sources)
    assert pred==data(out/'predictions.json')
    base = data(BASE/'predictions.json')
    mapping = data(OLD/'official-report/report.json')['mapping']
    assert len(pred)==100 and set(pred)=={r['sample_id'] for r in test if r['sample_id'] in mapping}
    for sid,row in pred.items():
        assert mapping[sid]==row['track_id']
        for key in ['vehicle_type','direction','riders']:
            assert row.get(key)==base[sid].get(key)
    report = data(out/'report.json')
    independent(test,pred,report,out)
    save(out/'verification.json',dict(passed=True,train=len(train),test=len(test),matched=len(pred),
         train_test_video_disjoint=True,geometry_replayed=True,training_selection_replayed=True,
         refit=True,independent_color_scoring=True,hashes={k:digest(out/k) for k in
         ['frozen.json','train.json','test.json','report.json','metrics.csv','color_groups.csv',
          'predictions.json','scores_by_label.csv']}))
    print('PASS',report['color'])


if __name__=='__main__':
    check(Path(sys.argv[1]))
