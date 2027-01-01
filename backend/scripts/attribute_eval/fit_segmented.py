"""Choose colour classifiers on training videos only, then replay the fixed test tracks."""
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

from balanced_colors import PEOPLE, POSE
from fit_refined import report, evaluate_cv
from fit_reviewed import MISSING, fit, kernel, project
from segment_tracks import PRIOR
from train_reviewed import MOTOS, data, digest, save, table
from ua_cars import BASE

TASKS = ('car','bike','shirt_color','helmet_color')
NEUTRAL = ('black','gray','white','silver')


def load_sets(out):
    paths = dict(multi=out/'multi.npz',sharp=out/'sharp.npz',balanced=BASE/'balanced.npz',
                 ua=PRIOR/'ua_features.npz',shirt=PEOPLE/'features.npz',helmet=POSE/'features.npz')
    hashes = {k:digest(path) for k,path in paths.items()}
    ref = data(BASE/'frozen.json')['features']
    assert hashes['balanced']==ref['balanced'] and hashes['shirt']==ref['previous']
    assert hashes['helmet']==ref['refined']
    assert hashes['ua']==data(PRIOR/'frozen.json')['files']['ua_features.npz']
    sets = {}
    for name,path in paths.items():
        with np.load(path,allow_pickle=False) as archive:
            sets[name] = dict(archive)
    legacy = {k:v for k,v in {**sets['balanced'],**sets['ua']}.items() if k.count('_')==1}
    for key in ('shirt','helmet'):
        legacy.update({k:v for k,v in sets[key].items() if '_'+key+'_color' in k})
    sources = dict(legacy=legacy,multi=sets['multi'],sharp=sets['sharp'])
    for key in ('multi','sharp'):
        sources['combined_'+key] = {k:np.concatenate([v,sets[key][k]]) for k,v in legacy.items()
                                   if k in sets[key]}
    return sources,hashes


def fields(task):
    if task in ('bike','car'):
        return ('color',)
    return task,task+'_2'


def relevant(kind,task):
    return kind=='car' if task=='car' else kind in MOTOS


def records(train,task,source):
    rows = []
    for r in train:
        selected = relevant(r['vehicle_type'],task)
        # Reproduce the old pooled bike model using the original three videos.
        if not selected and not (task=='bike' and source=='legacy' and r['video_id'].startswith('clip_')):
            continue
        for field in fields(task):
            if r.get(field) not in MISSING:
                rows.append((r['video_id'],r['sample_id']+'_'+field,r[field],selected))
    return rows


def training(rows,feat,exclude=None):
    return [(v,feat[k],label) for v,k,label,_ in rows if v!=exclude and k in feat]


def scores(model,x):
    z = project(np.asarray(x,float),model['mu'],model['sd'])
    return kernel(z,model['z'])@model['w']


def decide(model,raw,balance,staged):
    values = raw / np.maximum(model['freq'],.05)**balance
    if staged:
        # A binary ridge fit uses the sum of the one-hot targets within each group.
        # Summing the unbalanced scores is equivalent by linearity of the ridge solve.
        neutral = np.isin(model['names'],NEUTRAL)
        group = raw[:,neutral].sum(1) >= raw[:,~neutral].sum(1)
        values = np.where(neutral[None,:]==group[:,None],values,-np.inf)
    return model['names'][values.argmax(axis=1)].tolist()


def options(train,sources,task):
    trials = []
    for source,feat in sources.items():
        rows = records(train,task,source)
        videos = sorted({v for v,_,_,selected in rows if selected})
        assert len(videos)==(11 if task=='car' else 3)
        for alpha in (.1,.4,1.5):
            folds = []
            missing = []
            for video in videos:
                val = [(k,label) for v,k,label,selected in rows if v==video and selected]
                missing.extend(label for k,label in val if k not in feat)
                val = [(k,label) for k,label in val if k in feat]
                model = fit(training(rows,feat,video),alpha)
                raw = scores(model,[feat[k] for k,_ in val])
                folds.append((model,raw,[label for _,label in val]))
            for balance in (0.,.3,.6):
                for staged in (False,True):
                    actual,pred = missing.copy(),['unknown']*len(missing)
                    for model,raw,truth in folds:
                        actual.extend(truth)
                        pred.extend(decide(model,raw,balance,staged))
                    stats = evaluate_cv(actual,pred,task)
                    trials.append(dict(task=task,source=source,alpha=alpha,balance=balance,
                        staged=staged,valid=len(actual),missing=len(missing),**stats))
    assert len({t['valid'] for t in trials})==1
    return trials


def train_all(out,sources,hashes):
    train = data(PRIOR/'train.json')
    assert len(train)==467
    modeldir = out/'model'
    modeldir.mkdir()
    configs = {}
    trials = []
    for task in TASKS:
        choices = options(train,sources,task)
        chosen = max(choices,key=lambda t:t['objective'])
        trials.extend(dict(**t,selected=int(t is chosen)) for t in choices)
        source = chosen['source']
        ex = training(records(train,task,source),sources[source])
        model = fit(ex,chosen['alpha'])
        path = modeldir/(task+'.npz')
        np.savez_compressed(path,**model)
        configs[task] = dict(chosen=chosen,training=len(ex),labels=Counter(r[2] for r in ex),
                             model=path.name,sha256=digest(path))
        print('Selected',chosen,flush=True)
    save(modeldir/'training.json',configs)
    table(out/'validation.csv',trials)
    save(out/'frozen.json',dict(features=hashes,training=digest(PRIOR/'train.json'),
        split=digest(PRIOR/'split.json'),reference=digest(PRIOR/'predictions.json'),
        hashes={name:digest(out/name) for name in ('regions.csv','regions.json','segmentation.json',
                'validation.csv','model/training.json')},script=digest(Path(__file__)),
        selection='Leave one training video out. Maximize 0.8 accuracy + 0.2 macro F1 for classes with at least 3 examples. Missing predictions count as errors.'))


def infer(out,sources):
    configs = data(out/'model/training.json')
    result = data(PRIOR/'predictions.json')
    for task in TASKS:
        spec = configs[task]
        config = spec['chosen']
        path = out/'model'/spec['model']
        assert digest(path)==spec['sha256']
        with np.load(path,allow_pickle=False) as archive:
            model = dict(archive)
        feat = sources[config['source']]
        for field in fields(task):
            ids = []
            for sid,row in result.items():
                if not relevant(row['vehicle_type'],task):
                    continue
                row.pop(field,None)
                if field.endswith('_2') and int(row.get('riders','0'))<2:
                    continue
                if sid+'_'+field in feat:
                    ids.append(sid)
            if ids:
                raw = scores(model,[feat[sid+'_'+field] for sid in ids])
                labels = decide(model,raw,config['balance'],config['staged'])
                for sid,label in zip(ids,labels,strict=True):
                    result[sid][field] = label
    return result


def run(out):
    sources,hashes = load_sets(out)
    train_all(out,sources,hashes)
    predictions = infer(out,sources)
    for name in ('train.json','test.json','split.json'):
        shutil.copyfile(PRIOR/name,out/name)
    report(out,predictions)


if __name__=='__main__':
    run(Path(sys.argv[1]))
