"""Check the reviewed split, reproduce fitting and audit scoring."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from train_reviewed import ROOT,OLD,data,digest,save
from fit_refined import infer,forest_fit
from fit_reviewed import TASKS,examples,fit
from evaluate import labels,match,attributes


def check(out):
    source=ROOT/'performance_logs/reviewed-attributes-v2'
    previous=ROOT/'performance_logs/reviewed-attributes-283'
    split=data(out/'split.json')
    frozen=data(out/'frozen.json')
    for key,file in [('configurations','model/training.json'),('training','train.json'),('split','split.json')]:
        assert frozen[key]==digest(out/file)
    train,test=data(out/'train.json'),data(out/'test.json')
    trids={r['sample_id'] for r in train}
    teids={r['sample_id'] for r in test}
    expected_train=split['train']
    assert expected_train in (283,500)
    assert len(trids)==len(train)==expected_train and len(teids)==len(test)==109
    assert not trids&teids
    assert not {r['video_id'] for r in train}&{r['video_id'] for r in test}
    original_train={r['sample_id']:r for r in data(source/'train.json')}
    original_test={r['sample_id']:r for r in data(source/'test.json')}
    assert len(original_train)==283 and len(original_test)==326
    assert all(r==original_train.get(r['sample_id'],original_test.get(r['sample_id'])) for r in train)
    assert test==[r for r in original_test.values() if r['video_id'] in split['test_videos']]
    if expected_train==500:
        assert trids|teids==set(original_train)|set(original_test)
    else:
        assert trids==set(original_train)
        assert not trids&set(original_test)
    params=data(out/'model/training.json')
    if 'extraction' in frozen:
        from fit_balanced_colors import REFERENCE, features, choose
        assert expected_train==283
        for name in ('split.json','train.json','test.json','tracks.json'):
            assert digest(out/name)==digest(REFERENCE/name)
        assert digest(out/'extraction.json')==frozen['extraction']
        assert digest(out/'validation.csv')==frozen['validation']
        extraction=data(out/'extraction.json')
        assert extraction['script']==digest(Path(__file__).with_name('balanced_colors.py'))
        assert all(digest(ROOT/path)==sha for path,sha in extraction['inputs'].items())
        sets,hashes=features(out)
        assert hashes==frozen['features']
        prior=data(REFERENCE/'model/training.json')
        assert params['riders']==prior['riders']
        for key in ('color','shirt_color','helmet_color'):
            chosen,_=choose(train,sets,key,prior[key]['chosen'])
            assert chosen==params[key]['chosen']
    else:
        sets=dict(refined=dict(np.load(source/'features.npz',allow_pickle=False)),
                  previous=dict(np.load(previous/'features.npz',allow_pickle=False)))
    for key in TASKS:
        p=params[key]
        config=p['chosen']
        path=out/'model'/p['model_file']
        assert p['sha256']==digest(path)
        ex=examples(train,sets[config['source']],key)
        assert p['train_labels']==Counter(r[2] for r in ex) and p['examples']==len(ex)
        if config['type']=='forest':
            assert forest_fit(ex,config['depth'],config['leaf'],config['balance'])==data(path)
        else:
            refit=fit(ex,config['alpha'])
            model=dict(np.load(path,allow_pickle=False))
            assert all(np.array_equal(model[k],v) for k,v in refit.items())
    predicted=infer(out,sets)
    assert predicted==data(out/'predictions.json')
    alltruth=labels(OLD/'final-export',data(OLD/'inputs/batch.json'))
    truth=[r for r in alltruth if r['sample_id'] in teids]
    official=data(OLD/'official-report/report.json')
    reference=OLD/'matching-diagnosis/reference-batch.json'
    assert digest(reference)==official['evaluationRepair']['matchingBatchSha256']
    tracks=data(OLD/'predictions/tracks.json')
    mapping=match(alltruth,data(reference),tracks,5)
    assert mapping==official['mapping']
    limited={sid:tid for sid,tid in mapping.items() if sid in teids}
    assert limited=={sid:r['track_id'] for sid,r in predicted.items()} and len(limited)==100
    by_id={r['id']:r for r in tracks}
    for sid,p in predicted.items():
        t=by_id[limited[sid]]
        t['color']=p.get('color')
        people=[]
        for i in range(1,int(p.get('riders','0'))+1):
            suffix='' if i==1 else f'_{i}'
            people.append(dict(riderIndex=i,shirtColor=p.get('shirt_color'+suffix),
                               helmetColor=p.get('helmet_color'+suffix)))
        t['attributes']=dict(count=p.get('riders'),people=people)
    checked=attributes(truth,by_id,limited,False)
    report=data(out/'report.json')
    for key,vals in report.items():
        if key=='color_white_silver':continue
        field=key[:-1]+'person_'+key[-1] if key.endswith(('_1','_2')) else key
        for stat in ['valid','accuracy','coverage']:
            assert abs(vals[stat]-checked[field][stat])<1e-9
    color=[r for r in truth if r['color'] not in ('','unknown')]
    relaxed=sum(r['color']==predicted.get(r['sample_id'],{}).get('color') or
                {r['color'],predicted.get(r['sample_id'],{}).get('color')}=={'white','silver'} for r in color)
    assert relaxed==report['color_white_silver']['correct']
    save(out/'verification.json',dict(passed=True,train=expected_train,test=109,test_matched=100,
        disjoint_videos=True,disjoint_sample_ids=True,all_models_refit_from_training_only=True,
        model_replay=True,independent_scoring=True,
        hashes={p:digest(out/p) for p in ['split.json','frozen.json','train.json','test.json',
            'model/training.json','predictions.json','report.json','metrics.csv','scores_by_label.csv']}))
    print('PASS',expected_train,'training rows, 109 test rows, refit all models, replay and independent scoring')


if __name__=='__main__':
    check(Path(sys.argv[1]))
