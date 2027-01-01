"""Extract colour features with local illumination correction independent of labels."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

from train_reviewed import ROOT, LOG, MOTOS, data, digest, save
from reviewed_features import associated, clip, appearance

REFERENCE = LOG / 'reviewed-attributes-283-test109'
POSE = LOG / 'reviewed-attributes-v2'
PEOPLE = LOG / 'reviewed-attributes-283'


def correction(im):
    # Estimate the colour cast on near-neutral midtones. Cap gain on dark scenes.
    pixels = im[::12, ::12].reshape(-1, 3).astype(float)
    light = pixels.mean(axis=1)
    neutral = (np.ptp(pixels, axis=1) < 42) & (light > 45) & (light < 220)
    if neutral.mean() < .08:
        return np.arange(256, dtype=np.uint8)[:, None].repeat(3, axis=1)
    bias = np.median((pixels - light[:, None])[neutral], axis=0).clip(-15, 15)
    gain = np.clip(200 / max(1, np.percentile(light, 95)), .82, 1.20)
    return np.rint((np.arange(256)[:, None] - bias) * gain).clip(0, 255).astype('uint8')


def describe(patch):
    # Suppress unstable hue in shadows and near-grey paint. Smooth hue across bin edges.
    patch = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float).T
    chroma = v * s / 255
    weight = np.clip((chroma - 12) / 48, 0, 1) * np.clip((s - 30) / 65, 0, 1)
    position = h / 15
    left = position.astype(int)
    frac = position - left
    hue = (np.bincount(left, weight * (1-frac), minlength=12) +
           np.bincount((left+1) % 12, weight * frac, minlength=12)) / len(h)
    value = np.bincount((v // 32).astype(int), 1-weight, minlength=8) / len(v)
    quantiles = np.percentile(np.column_stack([v, chroma]), [10, 30, 50, 70, 85, 95], axis=0)
    return np.r_[hue, value, quantiles.ravel()/255, weight.mean()]


def regions(row, dx, people, pose):
    x, y, r, b = row['box']
    yield 'color', row['box']
    if row['kind'] not in MOTOS:
        return
    key = row['sid'], row['frame']
    pairs = associated(people[key])[:2]
    if abs(dx) > .42 * (r-x):
        pairs.sort(key=lambda p: (p[1][0]+p[1][2])*dx, reverse=True)
    else:
        pairs.sort(key=lambda p: p[1][3], reverse=True)
    for i, (_, (l, t, q, z)) in enumerate(pairs):
        suffix = '_2' if i else ''
        w, d = q-l, z-t
        yield 'shirt_color'+suffix, [l+.15*w, t+.21*d, q-.15*w, t+.51*d]
        yield 'helmet_color'+suffix, [l+.18*w, t, q-.18*w, t+.16*d]
    for region in pose[key]['regions']:
        rect = region['rect'].copy()
        if region['field'].startswith('helmet'):
            rect[3] -= .22*(rect[3]-rect[1])
        yield 'pose_'+region['field'], rect


def extract(out):
    out.mkdir(parents=True, exist_ok=False)
    split = data(REFERENCE/'split.json')
    ids = set(split['train_ids']) | set(data(REFERENCE/'tracks.json'))
    assert len(ids) == 383 and split['train'] == 283 and split['test'] == 109
    files = [POSE/'views.json', POSE/'regions.json', PEOPLE/'people.json']
    views = data(files[0])
    pose, people = [{(r['sid'], r['frame']): r for r in data(path)} for path in files[1:]]
    paths = defaultdict(list)
    for sid in sorted(ids):
        frames = views[sid]
        dx = (sum(frames[-1]['box'][::2]) - sum(frames[0]['box'][::2])) / 2
        for row in frames:
            paths[row['path']].append((row, dx))

    def process(path):
        im = cv2.imdecode(np.fromfile(ROOT/path, np.uint8), 1)
        if im is None:
            raise ValueError(path)
        lut = correction(im).reshape(256, 1, 3)
        result = []
        for row, dx in paths[path]:
            for field, rect in regions(row, dx, people, pose):
                patch = clip(im, rect)
                if min(patch.shape[:2]) < 2:
                    continue
                patch = cv2.LUT(patch, lut)
                if field == 'color':
                    patch = cv2.resize(patch, (48,48), interpolation=cv2.INTER_AREA)
                    parts = [patch, patch[2:30,4:44], patch[19:42,5:43]]
                else:
                    parts = [patch]
                result.append((row['sid']+'_'+field, np.hstack([appearance(a) for a in parts]),
                               np.hstack([describe(a) for a in parts])))
        return result

    values = defaultdict(list)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(process, paths)):
            for key, a, b in result:
                values[key].append((a,b))
            if i % 250 == 0:
                print('frames', i, len(paths), flush=True)
    for idx, name in enumerate(['balanced', 'smooth']):
        arrays = {key: np.median([r[idx] for r in seq], axis=0).astype('float32')
                  for key, seq in values.items()}
        assert all(sid+'_color' in arrays for sid in ids)
        assert all(np.isfinite(x).all() for x in arrays.values())
        np.savez_compressed(out/(name+'.npz'), **arrays)
    save(out/'extraction.json', dict(inputs={str(p.relative_to(ROOT)): digest(p) for p in files},
         tracks=len(ids), frames=len(paths), script=digest(Path(__file__))))


if __name__ == '__main__':
    extract(Path(sys.argv[1]))
