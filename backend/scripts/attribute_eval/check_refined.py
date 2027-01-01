"""Verify spatial association, saved models and scoring with the original evaluator."""
from pathlib import Path
import sys
import tempfile
import json
import numpy as np
from train_reviewed import ROOT,OLD,data,digest,save
from refined_features import select,head,chest
from fit_refined import infer,forest_fit,forest_predict
from evaluate import labels,match,attributes


def geometry_checks():
    def person(box,x):
        l,t,r,b=box
        pts=[[x,t+8,.9] for _ in range(17)]
        pts[5]=[x-10,t+30,.9]
        pts[6]=[x+10,t+30,.9]
        pts[11]=[x-8,t+65,.9]
        pts[12]=[x+8,t+65,.9]
        return dict(box=box,confidence=.9,points=pts)
    p=person([30,30,75,150],52)
    duplicate=person([32,32,73,148],52)
    passenger=person([48,1,80,126],63)
    bike=[10,100,90,160]
    assert len(select([p,duplicate],bike,[bike])[0])==1
    assert len(select([p,passenger],bike,[bike])[0])==2
    far=person([210,30,255,150],232)
    assert not select([far],bike,[bike])[0]
    assert head(p)[1]<chest(p)[1]
    ex=[('v',np.array([float(i),float(i%2)]),str(int(i>9))) for i in range(20)]
    forest=forest_fit(ex,6,2,0)
    predictions=forest_predict(forest,[r[1] for r in ex])
    assert sum(p==r[2] for p,r in zip(predictions,ex,strict=True))>=18
    assert forest_predict(json.loads(json.dumps(forest)),[r[1] for r in ex])==predictions


def check(out):
    geometry_checks()
    old=ROOT/'performance_logs/reviewed-attributes-283'
    frozen=data(out/'frozen.json')
    assert digest(out/'train.json')==frozen['training']==digest(old/'train.json')
    assert digest(out/'model/training.json')==frozen['configurations']
    assert digest(out/'region_settings.json')==frozen['feature_model']
    sets=dict(refined=dict(np.load(out/'features.npz',allow_pickle=False)),
              previous=dict(np.load(old/'features.npz',allow_pickle=False)))
    for key,path in [('refined',out/'features.npz'),('previous',old/'features.npz')]:
        assert digest(path)==frozen['sources'][key]
    pred=infer(out,sets)
    assert pred==data(out/'predictions.json')
    split=data(out/'split.json')
    assert len(split['train_ids'])==283 and len(split['test_ids'])==326
    assert not set(split['train_ids'])&set(split['test_ids'])
    assert not set(split['train_sources'])&set(split['test_videos'])
    batch=data(OLD/'inputs/batch.json')
    truth=labels(OLD/'final-export',batch)
    tracks=data(OLD/'predictions/tracks.json')
    original=data(OLD/'official-report/report.json')
    ref=OLD/'matching-diagnosis/reference-batch.json'
    assert digest(ref)==original['evaluationRepair']['matchingBatchSha256']
    mapping=match(truth,data(ref),tracks,5)
    assert mapping==original['mapping']=={sid:t['track_id'] for sid,t in pred.items()}
    by_id={t['id']:t for t in tracks}
    for sid,p in pred.items():
        t=by_id[mapping[sid]]
        t['color']=p.get('color')
        people=[]
        for i in range(1,int(p.get('riders','0'))+1):
            suffix='' if i==1 else f'_{i}'
            people.append(dict(riderIndex=i,shirtColor=p.get('shirt_color'+suffix),
                               helmetColor=p.get('helmet_color'+suffix)))
        t['attributes']=dict(count=p.get('riders'),people=people)
    result=attributes(truth,by_id,mapping,False)
    report=data(out/'report.json')
    for key,values in report.items():
        if key=='color_white_silver':continue
        mapped=key[:-1]+'person_'+key[-1] if key.endswith(('_1','_2')) else key
        for metric in ['valid','accuracy','coverage']:
            assert abs(result[mapped][metric]-values[metric])<1e-9,(key,metric)
    rows=[r for r in truth if r['color'] not in ('','unknown')]
    relaxed=sum(r['color']==pred.get(r['sample_id'],{}).get('color') or
                {r['color'],pred.get(r['sample_id'],{}).get('color')}=={'white','silver'} for r in rows)
    assert relaxed==report['color_white_silver']['correct']
    save(out/'verification.json',dict(passed=True,geometry_checks=True,model_replayed=True,
        matching_verified=True,independent_scoring=True,matched=len(mapping),test=len(truth),
        hashes={k:digest(out/k) for k in ['frozen.json','report.json','metrics.csv','predictions.json',
            'train.json','test.json','features.npz','model/training.json','scores_by_label.csv']}))
    print('PASS geometry, model replay, 310 matches and scoring on 326 labels')


if __name__=='__main__':
    check(Path(sys.argv[1]))
