"""Choose colour heads on the three training videos and evaluate the fixed split."""
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

from balanced_colors import REFERENCE, PEOPLE, POSE
from train_reviewed import data, save, table, digest
from fit_reviewed import examples, fit, predict
from fit_refined import evaluate_cv, infer, report


def features(out):
    sources = {'previous': PEOPLE/'features.npz', 'refined': POSE/'features.npz',
               'balanced': out/'balanced.npz', 'smooth': out/'smooth.npz'}
    sets = {}
    for name, path in sources.items():
        with np.load(path, allow_pickle=False) as archive:
            values = dict(archive)
        sets[name] = {k: v for k, v in values.items() if '_pose_' not in k}
        if name in ('balanced', 'smooth'):
            # Prefer a pose region if available, falling back to detected person boxes.
            sets[name+'_pose'] = {**sets[name], **{k.replace('_pose_', '_'): v
                                   for k, v in values.items() if '_pose_' in k}}
    return sets, {name: digest(path) for name, path in sources.items()}


def choose(train, sets, key, original):
    trials = []
    videos = sorted({r['video_id'] for r in train})
    for name, arrays in sets.items():
        if name in ('previous', 'refined') and name != original['source']:
            continue
        if key == 'color' and name.endswith('_pose'):
            continue
        ex = examples(train, arrays, key)
        baseline = name == original['source']
        for alpha in ([original['alpha']] if baseline else [.1, .4, 1.5]):
            folds = []
            for video in videos:
                val = [r for r in ex if r[0] == video]
                model = fit([r for r in ex if r[0] != video], alpha)
                folds.append((model, val))
            for balance in ([original['balance']] if baseline else [0., .3, .6]):
                actual, pred = [], []
                for model, val in folds:
                    actual.extend(r[2] for r in val)
                    pred.extend(predict(model, [r[1] for r in val], balance))
                trials.append(dict(source=name, type='kernel', alpha=alpha, balance=balance,
                                   validation_examples=len(ex), **evaluate_cv(actual, pred, key)))
    maximum = max(t['validation_examples'] for t in trials)
    for t in trials:
        t['objective'] *= t['validation_examples']/maximum
    return max(trials, key=lambda t: t['objective']), trials


def run(out):
    audit = data(REFERENCE/'verification.json')
    assert audit['passed'] and all(digest(REFERENCE/k) == h for k,h in audit['hashes'].items())
    sets, hashes = features(out)
    modeldir = out/'model'
    modeldir.mkdir()
    for name in ('train.json', 'test.json', 'split.json', 'tracks.json'):
        shutil.copyfile(REFERENCE/name, out/name)
    train = data(out/'train.json')
    assert len(train) == 283 and len({r['video_id'] for r in train}) == 3
    params = data(REFERENCE/'model/training.json')
    riders = params['riders']['model_file']
    shutil.copyfile(REFERENCE/'model'/riders, modeldir/riders)
    validation = []
    for key in ('color', 'shirt_color', 'helmet_color'):
        config, trials = choose(train, sets, key, params[key]['chosen'])
        validation.extend(dict(attribute=key, selected=int(t is config), **t) for t in trials)
        ex = examples(train, sets[config['source']], key)
        path = modeldir/(key+'.npz')
        np.savez_compressed(path, **fit(ex, config['alpha']))
        params[key] = dict(chosen=config, examples=len(ex), train_labels=Counter(r[2] for r in ex),
                           model_file=path.name, sha256=digest(path))
        print(key, config, flush=True)
    table(out/'validation.csv', validation)
    save(modeldir/'training.json', params)
    save(out/'frozen.json', dict(configurations=digest(modeldir/'training.json'),
        training=digest(out/'train.json'), split=digest(out/'split.json'), features=hashes,
        validation=digest(out/'validation.csv'), extraction=digest(out/'extraction.json'),
        method='Leave one training video out. Maximize coverage times (0.8 accuracy + 0.2 macro F1).'))
    report(out, infer(out, sets))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
