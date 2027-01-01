"""Replay both experiments and build an offline shirt-only candidate."""
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

import blend_neutral_shirt as fusion
import fit_neutral_shirt as direct
from check_segmented import independent
from extend_shirt_pose import SOURCE, POSE, WEIGHTS, segments
from fit_refined import report
from train_reviewed import MOTOS, data, digest, read_csv, save, table


def check_pose(parent):
    settings = data(parent/'pose_settings.json')
    assert settings['weights']==digest(WEIGHTS) and settings['source']==digest(POSE/'pose.json')
    assert settings['pose']==digest(parent/'pose.json')
    assert settings['segments']==digest(SOURCE/'segments.jsonl')
    assert data(parent/'extraction.json')['script']==digest(Path(__file__).with_name('neutral_regions.py'))
    records = data(parent/'pose.json')
    expected = {(r['sid'],r['frame']):(r['path'],r['box']) for r in segments() if r['kind'] in MOTOS}
    assert len(records)==len(expected)==settings['reused']+settings['new']
    assert expected=={(r['sid'],r['frame']):(r['path'],r['box']) for r in records}


def verify(out,blend):
    frozen = data(out/'frozen.json')
    module = fusion if blend else direct
    assert digest(Path(module.__file__))==frozen['script']
    for path,h in frozen['hashes'].items():
        assert digest(out/path)==h
    for path,h in frozen['original' if blend else 'earlier'].items():
        assert digest(SOURCE/path)==h
    for name in ('train.json','test.json','split.json'):
        assert digest(out/name)==digest(SOURCE/name)
    sets = direct.inputs(out)
    train = data(out/'train.json')
    params = data(out/'model/training.json')
    for task in direct.TASKS:
        spec = params[task]
        if blend:
            cfg,_ = fusion.choose(task,train,sets)
            model,labels = fusion.refit(task,train,sets,cfg)
        else:
            cfg,_ = direct.select(task,train,sets)
            ex = direct.examples_for(task,train,sets,cfg)
            model = direct.fit(ex,cfg['alpha'])
            labels = Counter(r[2] for r in ex)
        assert cfg==spec['chosen'] and labels==spec['labels']
        path = out/'model'/(task+'.npz')
        assert digest(path)==spec['sha256']
        with np.load(path,allow_pickle=False) as f:
            assert all(np.array_equal(f[k],v) for k,v in model.items())
    result = module.infer(out,sets)
    assert result==data(out/'predictions.json')
    prior = data(SOURCE/'predictions.json')
    assert result.keys()==prior.keys()
    for sid,row in result.items():
        for key in set(row)|set(prior[sid]):
            if key not in ('shirt_color','shirt_color_2','color'):
                assert row.get(key)==prior[sid].get(key)
        if row.get('color')!=prior[sid].get('color'):
            assert row['color'] in direct.NEUTRAL and prior[sid]['color'] in direct.NEUTRAL
    independent(data(out/'test.json'),result,data(out/'report.json'),out)
    save(out/'verification.json',dict(passed=True,training_selection_replayed=True,refit=True,
         independent_color_scoring=True,hashes={k:digest(out/k) for k in
         ['frozen.json','report.json','predictions.json','color_groups.csv','scores_by_label.csv']}))
    print('Verified',out,flush=True)


def shirt_only(parent):
    # This is a post-evaluation recommendation, not another blind test.
    out = parent/'shirt-only'
    blended = parent/'fusion'
    (out/'model').mkdir(parents=True,exist_ok=False)
    for name in ('train.json','test.json','split.json'):
        shutil.copyfile(SOURCE/name,out/name)
    params = data(blended/'model/training.json')
    for task in ('car','bike'):
        params[task]['chosen'] = dict(direct.base_config(task),weight=0.)
        params[task]['labels'] = data(SOURCE/'model/training.json')[task]['labels']
        params[task]['sha256'] = digest(SOURCE/'model'/(task+'.npz'))
    for task in direct.TASKS:
        source = blended if task=='shirt_color' else SOURCE
        shutil.copyfile(source/'model'/(task+'.npz'),out/'model'/(task+'.npz'))
    save(out/'model/training.json',params)
    result = fusion.infer(out,direct.inputs(parent))
    prior = data(SOURCE/'predictions.json')
    merged = data(blended/'predictions.json')
    for sid,row in result.items():
        for key in set(row)|set(prior[sid])|set(merged[sid]):
            expected = merged if key in ('shirt_color','shirt_color_2') else prior
            assert row.get(key)==expected[sid].get(key)
    report(out,result)
    test,train = data(out/'test.json'),data(out/'train.json')
    assert len(test)==109 and len(train)==467 and len(result)==100
    assert len({r['sample_id'] for r in test+train})==576
    assert not {r['video_id'] for r in test}&{r['video_id'] for r in train}
    independent(test,result,data(out/'report.json'),out)
    details = []
    for row in read_csv(out/'scores_by_label.csv'):
        key = row['attribute']
        if key=='color' and row['actual'] not in direct.FOCUS:
            continue
        if key not in ('color','shirt_color'):
            continue
        field = key+('_'+row['person'] if int(row['person'])>1 else '')
        sid = row['sample_id']
        details.append(dict(**row,previous=prior.get(sid,{}).get(field,''),
                            experiment=merged.get(sid,{}).get(field,'')))
    table(out/'focus.csv',details)
    save(out/'verification.json',dict(passed=True,train=467,test=109,matched=100,
        independent_color_scoring=True,vehicle_predictions_unchanged=True,
        selection='Shirt-only combination retained after inspecting regression results. No new holdout.',
        hashes={k:digest(out/k) for k in ['train.json','test.json','split.json','model/training.json',
           'report.json','predictions.json','metrics.csv','scores_by_label.csv','focus.csv','color_groups.csv']}))


if __name__=='__main__':
    parent = Path(sys.argv[1])
    check_pose(parent)
    verify(parent,False)
    verify(parent/'fusion',True)
    shirt_only(parent)
    print('PASS')
