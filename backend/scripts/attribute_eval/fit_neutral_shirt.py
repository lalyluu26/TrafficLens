"""Validate targeted colour refinements by held-out training video before scoring."""
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

from extend_shirt_pose import SOURCE
from fit_refined import evaluate_cv, report
from fit_segmented import NEUTRAL, decide, fields, fit, load_sets, records, relevant, scores, training
from train_reviewed import data, digest, save, table

TASKS = ('car','bike','shirt_color')
FOCUS = ('white','silver','gray')


def inputs(out):
    audit = data(SOURCE/'verification.json')
    assert audit['passed'] and all(digest(SOURCE/k)==v for k,v in audit['hashes'].items())
    sources,hashes = load_sets(SOURCE)
    assert hashes==data(SOURCE/'frozen.json')['features']
    assert digest(out/'regions.npz')==data(out/'extraction.json')['features']
    with np.load(out/'regions.npz',allow_pickle=False) as store:
        region = dict(store)
    old = sources['combined_sharp']
    combined = {k:np.r_[old[k],v] for k,v in region.items() if k in old}
    return dict(old=old,region=region,combined=combined)


def base_config(task):
    cfg = data(SOURCE/'model/training.json')[task]['chosen']
    assert cfg['source']=='combined_sharp'
    return cfg


def subset(rows,task):
    return [row for row in rows if task=='shirt_color' or row[2] in NEUTRAL]


def classify(model,x,config):
    return decide(model,scores(model,x),config['balance'],config['staged'])


def validate(task,truth,guess):
    stats = evaluate_cv(truth,guess,task)
    if task!='shirt_color':
        hits = Counter(a for a,b in zip(truth,guess,strict=True) if a==b)
        actual,pred = Counter(truth),Counter(guess)
        f1 = np.mean([2*hits[c]/(actual[c]+pred[c]) for c in FOCUS])
        stats['target_f1'] = float(f1)
        stats['objective'] = float(.45*stats['accuracy']+.55*f1)
    return stats


def select(task,train,sets):
    config = base_config(task)
    rows = records(train,task,'combined_sharp')
    videos = sorted({v for v,_,_,_ in rows})
    assert len(videos)==(3 if task!='car' else 11)
    # Rebuild the baseline excluding the validation video, including for the neutral gate.
    original = {}
    for video in videos:
        feat = sets['old']
        head = fit(training(rows,feat,video),config['alpha'])
        keys = [k for v,k,_,_ in rows if v==video and k in feat]
        original.update(zip(keys,classify(head,[feat[k] for k in keys],config),strict=True))
    truth = [r[2] for r in rows]
    prior = [original.get(r[1],'unknown') for r in rows]
    trials = [dict(task=task,source='old',alpha=config['alpha'],balance=config['balance'],
                   staged=config['staged'],**validate(task,truth,prior))]
    for name in ('region','combined'):
        feat = sets[name]
        for alpha in (.1,.4,1.5):
            folds = []
            for video in videos:
                head = fit(training(subset(rows,task),feat,video),alpha)
                keys = [k for v,k,_,_ in rows if v==video and k in feat and
                        (task=='shirt_color' or original.get(k) in NEUTRAL)]
                if keys:
                    folds.append((keys,head,scores(head,[feat[k] for k in keys])))
            for balance in ((0.,.3,.6) if task=='shirt_color' else (0.,.3,.6,.9)):
                for staged in ((False,True) if task=='shirt_color' else (False,)):
                    predictions = original.copy()
                    for keys,head,raw in folds:
                        predictions.update(zip(keys,decide(head,raw,balance,staged),strict=True))
                    guess = [predictions.get(r[1],'unknown') for r in rows]
                    trials.append(dict(task=task,source=name,alpha=alpha,balance=balance,
                                       staged=staged,**validate(task,truth,guess)))
    eligible = [t for t in trials if t['accuracy']>=trials[0]['accuracy']]
    return max(eligible,key=lambda t:t['objective']),trials


def examples_for(task,train,sets,config):
    rows = records(train,task,'combined_sharp')
    if config['source']!='old':
        rows = subset(rows,task)
    return training(rows,sets[config['source']])


def freeze(out,sets):
    train = data(SOURCE/'train.json')
    assert len(train)==467
    modeldir = out/'model'
    modeldir.mkdir()
    params = {}
    validation = []
    for task in TASKS:
        config,trials = select(task,train,sets)
        validation.extend(dict(**t,selected=int(t==config)) for t in trials)
        ex = examples_for(task,train,sets,config)
        model = fit(ex,config['alpha'])
        path = modeldir/(task+'.npz')
        np.savez_compressed(path,**model)
        params[task] = dict(chosen=config,labels=Counter(r[2] for r in ex),training=len(ex),
                            filename=path.name,sha256=digest(path))
        print('Training CV',task,'baseline',trials[0],'selected',config,flush=True)
    save(modeldir/'training.json',params)
    table(out/'validation.csv',validation)
    save(out/'frozen.json',dict(earlier={k:digest(SOURCE/k) for k in
        ['train.json','split.json','predictions.json','model/training.json','frozen.json']},
        hashes={k:digest(out/k) for k in ['extraction.json','regions.npz','model/training.json',
                 'validation.csv','pose_settings.json','regions.csv']},script=digest(Path(__file__)),
        selection='Hold out each training video. Require accuracy at least equal to the previous training CV. Vehicles use 45% accuracy plus 55% mean F1 of white, silver and gray. Shirts use 80% accuracy plus 20% macro F1 for labels with at least three examples.'))


def infer(out,sets):
    params = data(out/'model/training.json')
    result = data(SOURCE/'predictions.json')
    for task in TASKS:
        spec = params[task]
        config = spec['chosen']
        path = out/'model'/spec['filename']
        assert digest(path)==spec['sha256']
        with np.load(path,allow_pickle=False) as archive:
            model = dict(archive)
        feat = sets[config['source']]
        for field in fields(task):
            ids = []
            for sid,row in result.items():
                if not relevant(row['vehicle_type'],task) or sid+'_'+field not in feat:
                    continue
                if task!='shirt_color' and row.get('color') not in NEUTRAL:
                    continue
                if field.endswith('_2') and int(row.get('riders','0'))<2:
                    continue
                ids.append(sid)
            if ids:
                pred = classify(model,[feat[sid+'_'+field] for sid in ids],config)
                for sid,label in zip(ids,pred,strict=True):
                    result[sid][field] = label
    return result


def run(out):
    sets = inputs(out)
    freeze(out,sets)
    result = infer(out,sets)
    for name in ['train.json','test.json','split.json']:
        shutil.copyfile(SOURCE/name,out/name)
    report(out,result)


if __name__=='__main__':
    run(Path(sys.argv[1]))
