"""Build an additional reviewed UA-DETRAC car colour dataset, grouped by track."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from balanced_colors import correction
from reviewed_features import appearance
from train_reviewed import ROOT, LOG, OLD, choose, data, digest, read_csv, save, table
from train_reviewed_split import HELD_OUT

BASE = LOG/'reviewed-colors-283-test109'
CSV = OLD/'final-export/final_annotations.csv'
REFERENCE = OLD/'matching-diagnosis/reference-batch.json'


def split():
    audit = data(BASE/'verification.json')
    assert audit['passed'] and all(digest(BASE/k) == v for k,v in audit['hashes'].items())
    legacy = data(OLD/'official-report/verification.json')
    assert legacy['passed'] and digest(CSV) == legacy['inputHashes']['final-export/final_annotations.csv']
    assert digest(REFERENCE) == data(OLD/'official-report/report.json')['evaluationRepair']['matchingBatchSha256']
    initial = data(BASE/'train.json')
    rows = read_csv(CSV)
    test = [r for r in rows if r['video_id'] in HELD_OUT]
    assert test == data(BASE/'test.json') and len(test) == 109
    cars = [r for r in rows if r['video_id'].startswith('MVI_') and r['video_id'] not in HELD_OUT
            and r['vehicle_type'] == 'car' and r['status'] == 'done' and r['color'] not in ('', 'unknown')]
    assert len(cars) == len({(r['video_id'],r['track_id']) for r in cars}) == 184
    assert len({r['video_id'] for r in cars}) == 8
    assert len(initial) == 283 and len({r['sample_id'] for r in initial+cars+test}) == 576
    assert not {r['video_id'] for r in initial+cars}.intersection(HELD_OUT)
    return initial, cars, test


def select_views(cars):
    batch = data(REFERENCE)
    samples = {a['sample_id']:a for a in batch['samples']}
    videos = {a['video_id']:a for a in batch['videos']}
    result = []
    for row in cars:
        sid, video = row['sample_id'], row['video_id']
        a, meta = samples[sid], videos[video]
        assert (a['video_id'], str(a['track_id'])) == (video, row['track_id'])
        width, height = meta['width'], meta['height']
        boxes = {int(n):box for n,box in a.get('track_frames',{}).items()}
        source = 'track' if boxes else 'review_views'
        if not boxes:
            boxes = {int(v['frame_id']):v['bbox'] for v in a['views']}
        boxes[int(row['frame_id'])] = json.loads(row['bbox'])
        selected = choose(list(boxes.items()),width,height)
        assert selected
        for n, (x,y,r,b) in selected:
            x, y, r, b = max(0,x), max(0,y), min(width,r), min(height,b)
            assert r-x >= 8 and b-y >= 8
            result.append(dict(sample_id=sid, video_id=video, track_id=row['track_id'],
                color=row['color'], frame=n, left=x, top=y, right=r, bottom=b, source=source,
                path=f"crops/{video}/{sid}_{n:05d}.png"))
    return result


def describe(image):
    patch = cv2.resize(image, (48,48), interpolation=cv2.INTER_AREA)
    return np.hstack([appearance(a) for a in (patch, patch[2:30,4:44], patch[19:42,5:43])])


def extract(out):
    initial, cars, test = split()
    rows = select_views(cars)
    out.mkdir(parents=True, exist_ok=False)
    paths = defaultdict(list)
    for v in rows:
        path = ROOT/'tools/annotation/data/images'/v['video_id']/f"img{v['frame']:05d}.jpg"
        paths[path].append(v)
        (out/v['path']).parent.mkdir(parents=True, exist_ok=True)

    def process(path):
        im = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(path)
        lut = correction(im).reshape(256,1,3)
        features = []
        for v in paths[path]:
            crop = im[v['top']:v['bottom'],v['left']:v['right']]
            assert crop.shape[:2] == (v['bottom']-v['top'],v['right']-v['left'])
            ok, encoded = cv2.imencode('.png',crop)
            if not ok:
                raise ValueError(v['path'])
            encoded.tofile(out/v['path'])
            v['sha256'] = digest(out/v['path'])
            features.append((v['sample_id'],describe(cv2.LUT(crop,lut))))
        return features

    cv2.setNumThreads(1)
    grouped = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, results in enumerate(pool.map(process,paths)):
            for sid, feat in results:
                grouped[sid].append(feat)
            if i%250 == 0:
                print('Frames',i,len(paths),flush=True)
    arrays = {sid+'_color':np.median(seq,axis=0).astype('float32') for sid,seq in grouped.items()}
    assert len(arrays)==len(cars) and all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(out/'ua_features.npz',**arrays)
    table(out/'ua_views.csv',rows)
    table(out/'ua_cars.csv',[dict(sample_id=r['sample_id'],video_id=r['video_id'],track_id=r['track_id'],
        vehicle_type='car',color=r['color'],views=len(grouped[r['sample_id']])) for r in cars])
    train = initial+cars
    save(out/'train.json',train)
    save(out/'test.json',test)
    save(out/'split.json',dict(train=len(train),test=len(test),initial=len(initial),ua_cars=len(cars),
        train_ids=sorted(r['sample_id'] for r in train),test_ids=sorted(r['sample_id'] for r in test),
        train_videos=sorted({r['video_id'] for r in train}),test_videos=sorted(HELD_OUT),
        ua_by_color=Counter(r['color'] for r in cars),ua_by_video=Counter(r['video_id'] for r in cars),
        ua_crops=len(rows),ua_frames=len(paths),reference=digest(REFERENCE),annotations=digest(CSV),
        base_verification=digest(BASE/'verification.json')))
    print(len(cars),'UA cars,',len(rows),'crops,',len(train),'total rows')


if __name__ == '__main__':
    extract(Path(sys.argv[1]))
