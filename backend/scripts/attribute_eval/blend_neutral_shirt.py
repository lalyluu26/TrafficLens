"""Conservative fusion of cross-validated evidence from pose, paint and the original regions."""
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

from fit_neutral_shirt import (SOURCE, TASKS, NEUTRAL, FOCUS, inputs, base_config, subset,
                               records, training, relevant, fields, fit, scores, validate, report)
from train_reviewed import data, digest, save, table


def estimate(model,feat,keys,alpha_balance,staged=False):
    available = [key for key in keys if key in feat]
    if not available:
        return {}
    raw = scores(model,[feat[key] for key in available])
    neutral = np.isin(model['names'],NEUTRAL)
    values = raw/np.maximum(model['freq'],.05)**alpha_balance
    if staged:
        group = raw[:,neutral].sum(1)>=raw[:,~neutral].sum(1)
        values = np.where(group[:,None]==neutral[None,:],values,-np.inf)
    # Use a fixed temperature so string labels can be aligned across different heads.
    probs = np.exp(4*(values-values.max(axis=1,keepdims=True)))
    probs /= probs.sum(axis=1,keepdims=True)
    return {k:dict(zip(model['names'].tolist(),p.tolist(),strict=True))
            for k,p in zip(available,probs,strict=True)}


def fuse(old,new,task,weight):
    if not old:
        return max(new,key=new.get) if weight and new else 'unknown'
    winner = max(old,key=old.get)
    if not weight or not new or (task!='shirt_color' and winner not in NEUTRAL):
        return winner
    allowed = sorted(set(old)|set(new)) if task=='shirt_color' else NEUTRAL
    base = np.array([old.get(c,0) for c in allowed])
    update = np.array([new.get(c,0) for c in allowed])
    base /= max(1.e-12,base.sum())
    update /= max(1.e-12,update.sum())
    # Scale down ambiguous evidence, including when the original head has a clear lead.
    gap = lambda p: np.sort(p)[-1]-np.sort(p)[-2]
    share = weight*min(1.,(gap(update)+.04)/(gap(base)+.04))
    return allowed[int(np.argmax((1-share)*base+share*update))]


def choose(task,train,sets):
    cfg = base_config(task)
    rows = records(train,task,'combined_sharp')
    videos = sorted({v for v,_,_,_ in rows})
    old,folds = {},[]
    for video in videos:
        keys = [k for v,k,_,_ in rows if v==video]
        model = fit(training(rows,sets['old'],video),cfg['alpha'])
        old.update(estimate(model,sets['old'],keys,cfg['balance'],cfg['staged']))
        folds.append((video,keys))
    truth = [r[2] for r in rows]
    def evaluate(new,weight):
        guess = [fuse(old.get(k),new.get(k),task,weight) for _,k,_,_ in rows]
        stats = validate(task,truth,guess)
        if task!='shirt_color':
            counts = Counter(a for a,b in zip(truth,guess,strict=True) if a==b)
            stats.update({c:counts[c] for c in FOCUS})
        return stats
    baseline = evaluate({},0.)
    trials = [dict(task=task,source='old',alpha=cfg['alpha'],balance=cfg['balance'],weight=0.,**baseline)]
    for name in ('region','combined'):
        feat = sets[name]
        for alpha in (.1,1.5):
            heads = [(fit(training(subset(rows,task),feat,v),alpha),keys) for v,keys in folds]
            for balance in ((0.,.3,.6) if task=='shirt_color' else (.3,.6,.9)):
                new = {}
                for model,keys in heads:
                    new.update(estimate(model,feat,keys,balance))
                for weight in (.25,.45,.65):
                    trials.append(dict(task=task,source=name,alpha=alpha,balance=balance,
                                       weight=weight,**evaluate(new,weight)))
    # Protect the accuracy of the whole task and each requested paint class on training folds.
    eligible = [t for t in trials if t['accuracy']>=baseline['accuracy'] and
                (task=='shirt_color' or all(t[c]>=baseline[c] for c in FOCUS))]
    return max(eligible,key=lambda t:(t['objective'],-t['weight'])),trials


def refit(task,train,sets,cfg):
    rows = records(train,task,'combined_sharp')
    ex = training(subset(rows,task) if cfg['weight'] else rows,sets[cfg['source']])
    return fit(ex,cfg['alpha']),Counter(item[2] for item in ex)


def freeze(out,sets):
    train = data(SOURCE/'train.json')
    config,validation = {},[]
    (out/'model').mkdir()
    for task in TASKS:
        cfg,trials = choose(task,train,sets)
        model,labels = refit(task,train,sets,cfg)
        path = out/'model'/(task+'.npz')
        np.savez_compressed(path,**model)
        validation.extend(dict(**r,selected=int(r==cfg)) for r in trials)
        config[task] = dict(chosen=cfg,labels=labels,sha256=digest(path))
        print(task,'selected',cfg,flush=True)
    table(out/'validation.csv',validation)
    save(out/'model/training.json',config)
    save(out/'frozen.json',dict(hashes={k:digest(out/k) for k in ['model/training.json','validation.csv',
         'extraction.json','regions.npz','regions.csv','pose_settings.json']},
         original={k:digest(SOURCE/k) for k in ['predictions.json','train.json','model/training.json','split.json']},
         script=digest(Path(__file__)),selection='Leave one training video out. No decrease in training-fold accuracy or correct counts for any of white, silver, gray. Prefer smaller mixing weight on ties.'))


def infer(out,sets):
    pred = data(SOURCE/'predictions.json')
    params = data(out/'model/training.json')
    for task in TASKS:
        cfg = params[task]['chosen']
        if not cfg['weight']:
            continue
        oldspec = data(SOURCE/'model/training.json')[task]
        oldpath = SOURCE/'model'/oldspec['model']
        path = out/'model'/(task+'.npz')
        assert digest(path)==params[task]['sha256'] and digest(oldpath)==oldspec['sha256']
        with np.load(oldpath,allow_pickle=False) as f:
            base = dict(f)
        with np.load(path,allow_pickle=False) as f:
            model = dict(f)
        for field in fields(task):
            ids = [sid for sid,p in pred.items() if relevant(p['vehicle_type'],task) and
                   (not field.endswith('_2') or int(p.get('riders',0))>=2)]
            keys = [sid+'_'+field for sid in ids]
            old = estimate(base,sets['old'],keys,oldspec['chosen']['balance'],oldspec['chosen']['staged'])
            new = estimate(model,sets[cfg['source']],keys,cfg['balance'])
            for sid,key in zip(ids,keys,strict=True):
                prior = pred[sid].get(field,'unknown')
                assert prior==fuse(old.get(key),None,task,0)
                label = fuse(old.get(key),new.get(key),task,cfg['weight'])
                if label!='unknown':
                    pred[sid][field] = label
    return pred


def run(parent):
    out = parent/'fusion'
    out.mkdir(exist_ok=False)
    for name in ['extraction.json','regions.npz','regions.csv','pose_settings.json']:
        shutil.copyfile(parent/name,out/name)
    sets = inputs(out)
    freeze(out,sets)
    pred = infer(out,sets)
    for name in ['train.json','test.json','split.json']:
        shutil.copyfile(SOURCE/name,out/name)
    report(out,pred)


if __name__=='__main__':
    run(Path(sys.argv[1]))
