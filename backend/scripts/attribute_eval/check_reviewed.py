"""Replay frozen weights and verify counts with the project's evaluation functions."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from train_reviewed import OLD, data, digest, save, read_csv
from fit_reviewed import infer, TASKS
from evaluate import attributes, match, labels


def check(out):
    config=data(out/'model/training.json')
    split=data(out/'split.json')
    assert len(set(split['train_ids']))==283 and len(set(split['test_ids']))==326
    assert not set(split['train_ids']) & set(split['test_ids'])
    heads={}
    for key in TASKS:
        path=out/'model'/f'{key}.npz'
        assert config[key]['sha256']==digest(path)
        heads[key]=dict(np.load(path,allow_pickle=False))
    replay=infer(heads,dict(np.load(out/'features.npz',allow_pickle=False)),data(out/'tracks.json'))
    assert replay==data(out/'predictions.json')
    batch=data(OLD/'inputs/batch.json')
    truth=labels(OLD/'final-export',batch)
    original=data(OLD/'predictions/tracks.json')
    report=data(OLD/'official-report/report.json')
    reference=OLD/'matching-diagnosis/reference-batch.json'
    assert digest(reference)==report['evaluationRepair']['matchingBatchSha256']
    mapping=match(truth,data(reference),original,report['run']['fps'])
    assert mapping==report['mapping']
    assert mapping=={sid:p['track_id'] for sid,p in replay.items()}
    by_id={t['id']:t for t in original}
    for sid,p in replay.items():
        track=by_id[mapping[sid]]
        track['color']=p.get('color')
        people=[]
        for i in range(1,int(p.get('riders',0))+1):
            suffix='' if i==1 else f'_{i}'
            people.append(dict(riderIndex=i,shirtColor=p.get('shirt_color'+suffix),
                               helmetColor=p.get('helmet_color'+suffix)))
        track['attributes']=dict(count=p.get('riders'),people=people)
    computed=attributes(truth,by_id,mapping,False)
    metrics=data(out/'report.json')
    for key,value in metrics.items():
        if key=='color_white_silver':
            continue
        field=key[:-1]+'person_'+key[-1] if key.endswith(('_1','_2')) else key
        for stat in ['valid','accuracy','coverage']:
            assert abs(value[stat]-computed[field][stat])<1e-9,(key,stat)
    paint=Counter((row['color'],replay.get(row['sample_id'],{}).get('color')) for row in truth
                  if row['color'] not in ('','unknown'))
    relaxed=sum(n for (a,p),n in paint.items() if a==p or {a,p}=={'white','silver'})
    assert relaxed==metrics['color_white_silver']['correct']
    save(out/'verification.json',dict(passed=True,replayed=len(replay),test=len(truth),
        verified=list(metrics),hashes={p:digest(out/p) for p in
        ['split.json','train.json','test.json','predictions.json','metrics.csv','scores_by_label.csv',
         'features.npz','model/training.json','report.json']}))
    print('Verified scoring, matching and model replay',len(mapping),len(truth))


if __name__=='__main__':
    check(Path(sys.argv[1]))
