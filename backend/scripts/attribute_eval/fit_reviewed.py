"""Fit multi-view kernel ridge classifiers, freeze weights, then score the legacy batch."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from train_reviewed import MOTOS, data, digest, save, table


TASKS=('color','riders','shirt_color','helmet_color')
MISSING={'','unknown','no_helmet',None}


def examples(train,feat,key):
    result=[]
    for row in train:
        if key!='color' and row['vehicle_type'] not in MOTOS:
            continue
        for suffix in (['','_2'] if key in ('shirt_color','helmet_color') else ['']):
            field=key+suffix
            val=row.get(field)
            index=row['sample_id']+'_'+field
            if val not in MISSING and index in feat:
                result.append((row['video_id'],feat[index],str(val)))
    return result


def kernel(x,z):
    dot=x@z.T
    dist=np.maximum((x*x).sum(1)[:,None]+(z*z).sum(1)-2*dot,0)
    return .45*dot+.35*np.exp(-dist)+.20*np.exp(-dist*.20)


def project(x,mu,sd):
    z=np.clip((x-mu)/sd,-4,4)
    return z/np.maximum(1.e-7,np.linalg.norm(z,axis=1,keepdims=True))


def fit(ex,alpha):
    x=np.asarray([r[1] for r in ex],float)
    names,y=np.unique([r[2] for r in ex],return_inverse=True)
    mu=x.mean(0)
    sd=np.maximum(x.std(0),.015)
    z=project(x,mu,sd)
    w=np.linalg.solve(kernel(z,z)+alpha*np.eye(len(z)),np.eye(len(names))[y])
    return dict(names=names,mu=mu,sd=sd,z=z,w=w,freq=np.bincount(y)/len(y))


def predict(model,x,balance):
    z=project(np.asarray(x,float),model['mu'],model['sd'])
    score=kernel(z,model['z'])@model['w']
    score=score/np.maximum(model['freq'],.05)**balance
    return model['names'][score.argmax(axis=1)].tolist()


def train_head(ex,key):
    # Select count settings by balanced accuracy so that a one-person default cannot win by frequency.
    options=[]
    for alpha in (.1,.4,1.5):
        folds=[]
        for vid in sorted(set(r[0] for r in ex)):
            tr=[r for r in ex if r[0]!=vid]
            val=[r for r in ex if r[0]==vid]
            folds.append((fit(tr,alpha),val))
        for balance in (0.,.3,.6,1.):
            actual,pred=[],[]
            for model,val in folds:
                actual.extend(r[2] for r in val)
                pred.extend(predict(model,[r[1] for r in val],balance))
            counts=Counter(actual)
            hits=Counter(a for a,p in zip(actual,pred,strict=True) if a==p)
            acc=sum(hits.values())/len(actual)
            macro=float(np.mean([hits[c]/n for c,n in counts.items() if n>=3]))
            objective=macro if key=='riders' else .8*acc+.2*macro
            options.append(dict(alpha=alpha,balance=balance,accuracy=acc,
                                macro_support_ge_3=macro,objective=objective))
    chosen=max(options,key=lambda r:r['objective'])
    head=fit(ex,chosen['alpha'])
    head['balance']=np.asarray(chosen['balance'])
    return head,dict(n=len(ex),labels=Counter(r[2] for r in ex),chosen=chosen,validation=options)


def infer(heads,feat,tracks):
    predicted={sid:dict(track_id=t['id'],vehicle_type=t['vehicleType'],
                        direction='stopped' if t['motion']=='stopped' else t['direction'])
               for sid,t in tracks.items()}
    for key in TASKS:
        model=heads[key]
        for suffix in (['','_2'] if key in ('shirt_color','helmet_color') else ['']):
            field=key+suffix
            ids=[sid for sid,row in predicted.items()
                 if (key=='color' or row['vehicle_type'] in MOTOS)
                 and (not suffix or int(row.get('riders','0'))>=2)
                 and sid+'_'+field in feat]
            if not ids:
                continue
            values=predict(model,[feat[i+'_'+field] for i in ids],float(model['balance']))
            for sid,v in zip(ids,values,strict=True):
                predicted[sid][field]=v
    return predicted


def score(test,pred):
    details=[]
    for row in test:
        sid=row['sample_id']
        pr=pred.get(sid,{})
        for key in ['vehicle_type','direction',*TASKS]:
            slots=range(1,7) if key in ('shirt_color','helmet_color') else [0]
            for slot in slots:
                field=key+(f'_{slot}' if slot>1 else '')
                truth=row.get(field)
                if truth in MISSING:
                    continue
                val=pr.get(field) or ('missed' if not pr else 'unknown')
                details.append(dict(sample_id=sid,video_id=row['video_id'],attribute=key,
                                    person=slot,actual=truth,prediction=val,
                                    correct=int(truth==val),covered=int(val not in ('unknown','missed')),
                                    track_id=pr.get('track_id','')))
    return details


def metric(rows):
    n=len(rows)
    hit=sum(r['correct'] for r in rows)
    cov=sum(r['covered'] for r in rows)
    return dict(valid=n,correct=hit,predicted=cov,accuracy=hit/n if n else None,
                coverage=cov/n if n else None,accuracy_covered=hit/cov if cov else None)


def run(out):
    feat=dict(np.load(out/'features.npz',allow_pickle=False))
    train=data(out/'train.json')
    assert all(r['status']=='done' for r in train)
    split=data(out/'split.json')
    assert not set(split['train_ids']) & set(split['test_ids'])
    modeldir=out/'model'
    modeldir.mkdir(exist_ok=True)
    params={}
    heads={}
    for key in TASKS:
        ex=examples(train,feat,key)
        head,params[key]=train_head(ex,key)
        path=modeldir/(key+'.npz')
        np.savez_compressed(path,**head)
        params[key]['sha256']=digest(path)
        heads[key]=dict(np.load(path,allow_pickle=False))
        print(key,len(ex),params[key]['chosen'],flush=True)
    save(modeldir/'training.json',params)
    pred=infer(heads,feat,data(out/'tracks.json'))
    save(out/'predictions.json',pred)
    test=data(out/'test.json')
    details=score(test,pred)
    table(out/'scores_by_label.csv',details)
    report={}
    classes=[]
    for key in ['vehicle_type','direction',*TASKS]:
        rows=[r for r in details if r['attribute']==key]
        report[key]=metric(rows)
        for cls in sorted({r['actual'] for r in rows}):
            classes.append(dict(attribute=key,label=cls,**metric([r for r in rows if r['actual']==cls])))
        if key in ('shirt_color','helmet_color'):
            for slot in (1,2):
                report[key+'_'+str(slot)]=metric([r for r in rows if r['person']==slot])
        if key=='color':
            report['color_white_silver']=metric([{**r,'correct':int(r['correct'] or
                {r['actual'],r['prediction']}=={'white','silver'})} for r in rows])
    table(out/'classes.csv',classes)
    table(out/'metrics.csv',[dict(attribute=k,**v) for k,v in report.items()])
    save(out/'report.json',report)
    print(report,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
