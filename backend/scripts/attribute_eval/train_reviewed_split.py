"""Retrain reviewed attribute heads with a video-disjoint test set near 100 samples."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys
import numpy as np

from train_reviewed import ROOT, OLD, data, save, digest, table
from fit_reviewed import TASKS,examples,fit
from fit_refined import forest_fit,infer,report

HELD_OUT=('camera1_offline_1','camera2_offline_1','MVI_20051','MVI_63562')


def prepare(out,add_old):
    source=ROOT/'performance_logs/reviewed-attributes-v2'
    old=ROOT/'performance_logs/reviewed-attributes-283'
    current=data(source/'train.json')
    legacy=data(source/'test.json')
    test=[r for r in legacy if r['video_id'] in HELD_OUT]
    supplement=[r for r in legacy if r['video_id'] not in HELD_OUT] if add_old else []
    train=current+supplement
    ids={r['sample_id'] for r in train}
    testids={r['sample_id'] for r in test}
    trainvideos={r['video_id'] for r in train}
    testvideos={r['video_id'] for r in test}
    assert len(test)==109 and len(train)==(500 if add_old else 283)
    assert len(ids)==len(train) and not ids&testids
    assert not trainvideos&testvideos
    audit=data(OLD/'official-report/verification.json')
    for name in ['final-export/final_annotations.csv','predictions/tracks.json']:
        assert digest(OLD/name)==audit['inputHashes'][name]
    split0=data(source/'split.json')
    v={r['video_id']:r for r in data(OLD/'inputs/batch.json')['videos']}
    hashes={**{k:r.get('source_sha256') for k,r in v.items()},**split0['train_sources']}
    assert not {hashes[k] for k in trainvideos if hashes[k]}&{hashes[k] for k in testvideos if hashes[k]}
    # Confirm the additional reviewed labels still match the data used for learning.
    sys.path.insert(0,str(ROOT/'tools/annotation'))
    from storage import Store
    snapshot={r['sample_id']:r for r in current}
    for folder in ['new-training-clips','new-video-e891d3ba']:
        base=ROOT/'performance_logs'/folder
        store=Store(base/'scan',base/'review.sqlite')
        for sid,row in store.read()['B'].items():
            assert row['status']=='done'
            assert all(snapshot[sid][k]==val for k,val in row.items())
    out.mkdir(parents=True,exist_ok=False)
    save(out/'train.json',train)
    save(out/'test.json',test)
    tracks={sid:t for sid,t in data(source/'tracks.json').items() if sid in testids}
    save(out/'tracks.json',tracks)
    sets=dict(refined=dict(np.load(source/'features.npz',allow_pickle=False)),
              previous=dict(np.load(old/'features.npz',allow_pickle=False)))
    save(out/'split.json',dict(train=len(train),test=len(test),
        train_ids=sorted(ids),test_ids=sorted(testids),train_videos=sorted(trainvideos),
        test_videos=sorted(testvideos),supplemental_rows=len(supplement),
        training_tracks_with_features=sum(sid+'_color' in sets['previous'] for sid in ids),
        test_matched=len(tracks),reference_mapping_sha256=digest(OLD/'official-report/report.json'),
        source_train_sha256=digest(source/'train.json'),source_legacy_sha256=digest(source/'test.json'),
        source_features={key:digest(source/'features.npz' if key=='refined' else old/'features.npz') for key in sets},
        selection='Four fixed whole videos. Labels and prediction correctness are not used to choose test samples.',
        note='These test videos have been evaluated in previous iterations. This is a revised regression split.'))
    return sets


def run(out,add_old):
    sets=prepare(out,add_old)
    source=ROOT/'performance_logs/reviewed-attributes-v2'
    params=data(source/'model/training.json')
    train=data(out/'train.json')
    models=out/'model'
    models.mkdir()
    for key in TASKS:
        config=params[key]['chosen']
        ex=examples(train,sets[config['source']],key)
        if config['type']=='forest':
            model=forest_fit(ex,config['depth'],config['leaf'],config['balance'])
            path=models/(key+'.json')
            save(path,model)
        else:
            path=models/(key+'.npz')
            np.savez_compressed(path,**fit(ex,config['alpha']))
        params[key]=dict(chosen=config,model_file=path.name,sha256=digest(path),
                         train_labels=Counter(r[2] for r in ex),examples=len(ex))
        print(key,len(ex),dict(Counter(r[2] for r in ex)),flush=True)
    save(models/'training.json',params)
    save(out/'frozen.json',dict(configurations=digest(models/'training.json'),
        training=digest(out/'train.json'),split=digest(out/'split.json'),
        method='Refit v2 configurations without selecting new settings on test labels.',
        inherited_configurations_sha256=digest(source/'model/training.json')))
    report(out,infer(out,sets))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--add-reviewed-legacy',action='store_true')
    args=parser.parse_args()
    run(args.output,args.add_reviewed_legacy)
