"""Replay frozen model inputs through the packaged runtime. No retraining or writes."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from trafficlens.ai.track_colors import classifiers, pack, predict
from fit_neutral_shirt import inputs
from fit_segmented import TASKS, fields, relevant
from train_reviewed import LOG, data, digest


def check():
    parent = LOG/'neutral-shirt-467-test109'
    folder = parent/'shirt-only'
    audit = data(folder/'verification.json')
    assert audit['passed'] and digest(folder/'predictions.json')==audit['hashes']['predictions.json']
    features = inputs(parent)
    expected = data(folder/'predictions.json')
    counts = Counter()
    for sid,row in expected.items():
        for task in TASKS:
            if not relevant(row['vehicle_type'],task):
                continue
            for field in fields(task):
                if not row.get(field):
                    continue
                key = sid+'_'+field
                view = dict(quality=1.)
                if key in features['old']:
                    values = features['old'][key]
                    view.update(base=pack(values[:-162]),segment=pack(values[-162:]))
                if task=='shirt_color' and key in features['region']:
                    view['torso'] = pack(features['region'][key])
                assert predict(task,[view])[0][0]==row[field], (sid,field)
                counts[task]+=1
    assert sum(counts.values())==205
    print(classifiers()[0]['version'],dict(counts))


if __name__=='__main__':
    check()
