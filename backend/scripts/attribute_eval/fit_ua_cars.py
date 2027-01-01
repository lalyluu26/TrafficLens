"""Fit the car-only colour classifier. Use the frozen base system for all other predictions."""
from pathlib import Path
import sys

import numpy as np

from train_reviewed import data, save, table, digest
from fit_reviewed import examples, train_head, predict
from fit_refined import report
from ua_cars import BASE, split


def inputs(out):
    initial, extra, test = split()
    assert initial+extra == data(out/'train.json') and test == data(out/'test.json')
    cars = [r for r in initial+extra if r['vehicle_type']=='car']
    assert digest(BASE/'balanced.npz') == data(BASE/'frozen.json')['features']['balanced']
    with np.load(BASE/'balanced.npz',allow_pickle=False) as archive:
        features = {k:archive[k] for k in archive.files if k.endswith('_color') and k.count('_')==1}
    with np.load(out/'ua_features.npz',allow_pickle=False) as archive:
        assert set(archive.files) == {r['sample_id']+'_color' for r in extra}
        assert not set(archive.files).intersection(features)
        features.update(dict(archive))
    ex = examples(cars,features,'color')
    assert len(ex)==len(cars)==204 and len({r[0] for r in ex}) == 11
    return ex, features


def infer(out, features):
    # Only predicted vehicle type determines routing at inference time.
    pred = data(BASE/'predictions.json')
    tracks = data(BASE/'tracks.json')
    assert len(pred)==len(tracks)==100
    ids = [sid for sid,t in tracks.items() if t['vehicleType']=='car']
    with np.load(out/'model/car_color.npz',allow_pickle=False) as archive:
        model = dict(archive)
    colors = predict(model,[features[sid+'_color'] for sid in ids],float(model['balance']))
    for sid,color in zip(ids,colors,strict=True):
        assert pred[sid]['vehicle_type']=='car' and tracks[sid]['id']==pred[sid]['track_id']
        pred[sid]['color'] = color
    return pred


def run(out):
    ex, features = inputs(out)
    model, config = train_head(ex,'color')
    print(config['chosen'],config['labels'],flush=True)
    modeldir = out/'model'
    modeldir.mkdir()
    np.savez_compressed(modeldir/'car_color.npz',**model)
    save(modeldir/'training.json',config)
    table(out/'validation.csv',config['validation'])
    files = ['train.json','split.json','ua_views.csv','ua_cars.csv','ua_features.npz',
             'model/training.json','model/car_color.npz','validation.csv']
    save(out/'frozen.json',dict(files={k:digest(out/k) for k in files},
        base={k:digest(BASE/k) for k in ['predictions.json','tracks.json','balanced.npz','test.json']},
        routing='Replace only the colour of predicted cars. All other fields use the frozen base.',
        selection='Leave one training video out across 11 videos. 80% accuracy and 20% macro recall for labels with at least 3 examples.'))
    report(out,infer(out,features))


if __name__=='__main__':
    run(Path(sys.argv[1]))
