"""Select feature/model settings using training videos, then lock and score once."""
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
from train_reviewed import ROOT,data,save,digest,table
from fit_reviewed import examples,fit,predict,metric,score,TASKS


def forest_fit(ex,depth,leaf,balance,seed=913):
    x=np.asarray([r[1] for r in ex],dtype='float32')
    names,y=np.unique([r[2] for r in ex],return_inverse=True)
    counts=np.bincount(y)
    weights=(len(y)/np.maximum(1,counts[y]))**balance
    rng=np.random.default_rng(seed)
    trees=[]
    k=len(names)
    for _ in range(64):
        def build(ids,level):
            hist=np.bincount(y[ids],weights=weights[ids],minlength=k)
            prob=hist/max(1.e-8,hist.sum())
            if level>=depth or len(ids)<2*leaf or np.max(prob)>.995:
                return [-1,prob.tolist()]
            cols=rng.choice(x.shape[1],min(x.shape[1],max(8,round(np.sqrt(x.shape[1])))),replace=False)
            values=x[ids[:,None],cols[None,:]]
            low,high=values.min(0),values.max(0)
            thresholds=low+rng.uniform(.08,.92,len(cols))*(high-low)
            left=values<=thresholds
            sums=np.stack([(left*(weights[ids]*(y[ids]==c))[:,None]).sum(0) for c in range(k)])
            nl,nr=left.sum(0),len(ids)-left.sum(0)
            wl=sums.sum(0)
            wr=hist.sum()-wl
            right=hist[:,None]-sums
            gain=(sums*sums).sum(0)/np.maximum(wl,1.e-9)+(right*right).sum(0)/np.maximum(wr,1.e-9)
            gain[(nl<leaf)|(nr<leaf)|(high<=low)]=-1.e30
            j=int(gain.argmax())
            if gain[j]<0:
                return [-1,prob.tolist()]
            return [int(cols[j]),float(thresholds[j]),build(ids[left[:,j]],level+1),
                    build(ids[~left[:,j]],level+1)]
        trees.append(build(np.arange(len(y)),0))
    return dict(names=names.tolist(),trees=trees)


def forest_predict(model,x):
    result=[]
    for row in x:
        votes=np.zeros(len(model['names']))
        for tree in model['trees']:
            node=tree
            while node[0]!=-1:
                node=node[2 if row[node[0]]<=node[1] else 3]
            votes+=node[1]
        result.append(model['names'][int(votes.argmax())])
    return result


def evaluate_cv(actual,pred,key):
    labels=sorted(set(actual))
    counts=Counter(actual)
    hits=Counter(a for a,p in zip(actual,pred,strict=True) if a==p)
    guesses=Counter(pred)
    acc=sum(hits.values())/len(actual)
    f1=np.mean([2*hits[c]/max(1,counts[c]+guesses[c]) for c in labels if counts[c]>=3])
    return dict(accuracy=acc,macro_f1_support_ge_3=float(f1),
                objective=float(.6*acc+.4*f1) if key=='riders' else float(.8*acc+.2*f1))


def select_head(train,sets,key):
    trials=[]
    videos=sorted({r['video_id'] for r in train})
    for source,feat in sets.items():
        ex=examples(train,feat,key)
        for alpha in (.1,.4,1.5):
            folds=[]
            for video in videos:
                a=[r for r in ex if r[0]!=video]
                b=[r for r in ex if r[0]==video]
                folds.append((fit(a,alpha),b))
            for balance in (0.,.3,.6):
                actual,pred=[],[]
                for model,b in folds:
                    actual.extend(r[2] for r in b)
                    pred.extend(predict(model,[r[1] for r in b],balance))
                trials.append(dict(source=source,type='kernel',alpha=alpha,balance=balance,
                                   **evaluate_cv(actual,pred,key),validation_examples=len(actual)))
        for depth,leaf in [(6,3),(10,2)]:
            for balance in (0.,.5):
                actual,pred=[],[]
                for video in videos:
                    a=[r for r in ex if r[0]!=video]
                    b=[r for r in ex if r[0]==video]
                    model=forest_fit(a,depth,leaf,balance)
                    actual.extend(r[2] for r in b)
                    pred.extend(forest_predict(model,[r[1] for r in b]))
                trials.append(dict(source=source,type='forest',depth=depth,leaf=leaf,balance=balance,
                                   **evaluate_cv(actual,pred,key),validation_examples=len(actual)))
    # Missing regions remain missing during final scoring. Coverage is a selection factor.
    maximum=max(r['validation_examples'] for r in trials)
    for trial in trials:
        trial['objective']*=trial['validation_examples']/maximum
    chosen=max(trials,key=lambda t:t['objective'])
    return chosen,trials


def predict_one(model,config,x):
    if config['type']=='forest':
        return forest_predict(model,x)
    return predict(model,x,config['balance'])


def freeze(out):
    train=data(out/'train.json')
    old=ROOT/'performance_logs/reviewed-attributes-283'
    sets=dict(refined=dict(np.load(out/'features.npz',allow_pickle=False)),
              previous=dict(np.load(old/'features.npz',allow_pickle=False)))
    modeldir=out/'model'
    modeldir.mkdir(exist_ok=False)
    allconfig={}
    for key in TASKS:
        print('Select head',key,flush=True)
        chosen,trials=select_head(train,sets,key)
        feat=sets[chosen['source']]
        ex=examples(train,feat,key)
        if chosen['type']=='forest':
            model=forest_fit(ex,chosen['depth'],chosen['leaf'],chosen['balance'])
            path=modeldir/(key+'.json')
            save(path,model)
        else:
            model=fit(ex,chosen['alpha'])
            path=modeldir/(key+'.npz')
            np.savez_compressed(path,**model)
        allconfig[key]=dict(chosen=chosen,trials=trials,model_file=path.name,
                            sha256=digest(path),train_labels=Counter(r[2] for r in ex))
        print(key,chosen,flush=True)
    save(modeldir/'training.json',allconfig)
    save(out/'frozen.json',dict(feature_model=digest(out/'region_settings.json'),
         configurations=digest(modeldir/'training.json'),training=digest(out/'train.json'),
         selection='Leave one training video out. No test labels used for model selection.',
         sources={k:digest(out/'features.npz' if k=='refined' else old/'features.npz') for k in sets}))
    return sets


def infer(out,sets):
    tracks=data(out/'tracks.json')
    pred={sid:dict(track_id=t['id'],vehicle_type=t['vehicleType'],
                   direction='stopped' if t['motion']=='stopped' else t['direction'])
          for sid,t in tracks.items()}
    params=data(out/'model/training.json')
    for key in TASKS:
        config=params[key]['chosen']
        path=out/'model'/params[key]['model_file']
        assert digest(path)==params[key]['sha256']
        model=data(path) if config['type']=='forest' else dict(np.load(path,allow_pickle=False))
        feat=sets[config['source']]
        for suffix in (['','_2'] if key in ('shirt_color','helmet_color') else ['']):
            field=key+suffix
            ids=[sid for sid,p in pred.items()
                 if (key=='color' or p['vehicle_type'] in ('motorcycle','bicycle'))
                 and (not suffix or int(p.get('riders','0'))>=2)
                 and sid+'_'+field in feat]
            values=predict_one(model,config,[feat[sid+'_'+field] for sid in ids])
            for sid,value in zip(ids,values,strict=True):
                pred[sid][field]=value
    return pred


def report(out,pred):
    save(out/'predictions.json',pred)
    rows=score(data(out/'test.json'),pred)
    table(out/'scores_by_label.csv',rows)
    report={}
    classes=[]
    for key in ['vehicle_type','direction',*TASKS]:
        selected=[r for r in rows if r['attribute']==key]
        report[key]=metric(selected)
        for c in sorted({r['actual'] for r in selected}):
            classes.append(dict(attribute=key,label=c,**metric([r for r in selected if r['actual']==c])))
        if key in ('shirt_color','helmet_color'):
            for slot in (1,2):
                report[key+'_'+str(slot)]=metric([r for r in selected if r['person']==slot])
        if key=='color':
            report['color_white_silver']=metric([{**r,'correct':int(r['correct'] or
                {r['actual'],r['prediction']}=={'white','silver'})} for r in selected])
    save(out/'report.json',report)
    table(out/'metrics.csv',[dict(attribute=k,**v) for k,v in report.items()])
    table(out/'classes.csv',classes)
    print(report,flush=True)


if __name__=='__main__':
    out=Path(sys.argv[1])
    features=freeze(out)
    report(out,infer(out,features))
