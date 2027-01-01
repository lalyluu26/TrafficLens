"""Camera 1 / 20s / 3 FPS only, frozen detections, IDs, crops and CLIP scores.

--measure re-encodes the same saved crops solely to measure CLIP cost. Prediction
decisions always reuse compatible stored scores. YOLO and trackers are never run.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trafficlens.ai import riders as current_ai
from trafficlens.pipeline import riders as current_temporal


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def image_key(image):
    return (image.shape, hashlib.sha256(image.tobytes()).hexdigest())


class CachedEncoder:
    def __init__(self, scores, model=None):
        self.scores, self.model = scores, model
        self.requests = []
        self.model_seconds = self.model_cpu = self.lookup_seconds = 0.

    def embed_prompts(self, prompts):
        assert prompts == current_ai.PROMPTS
        return np.eye(len(prompts), dtype=np.float32)

    def embed_images(self, images):
        start = time.perf_counter()
        rows = [self.scores[image_key(image)] for image in images]
        self.requests.append([row['reference'] for row in rows])
        result = np.asarray([r['cosines'] for r in rows], dtype=np.float32)
        self.lookup_seconds += time.perf_counter()-start
        if self.model is not None:
            start, cpu = time.perf_counter(), time.process_time()
            self.model.embed_images(images)
            self.model_seconds += time.perf_counter()-start
            self.model_cpu += time.process_time()-cpu
        return result


def summary(tracks):
    people = [p for t in tracks for p in t['attributes']['people']]
    return dict(motorcycleTracks=len(tracks), countKnownTracks=sum('count' in t['attributes'] for t in tracks),
                people=len(people), shirtKnownPeople=sum('shirtColor' in p for p in people),
                helmetKnownPeople=sum(p['helmetStatus'] != 'unknown' for p in people))


def run(label, module, temporal, frames, sources, images, native, old_tracks, old_obs, scores, batch_size, model):
    encoder = CachedEncoder(scores, model)
    rider_encoder = module.RiderEncoder(encoder) if label == 'before' else module.RiderEncoder(
        encoder, selective_shirt_clip=label == 'after', retain_diagnostics=True)
    history = defaultdict(dict)
    budget = {}
    observed = {}
    diagnostics = []
    views = []
    groups = []
    timings = 0.
    for begin in range(0, len(frames), batch_size):
        pending = []
        batch = []
        for f in frames[begin:begin+batch_size]:
            fid = f['sourceFrame'];source = sources[fid]
            det = [dict(trackNo=d['id'], cls={0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'}[d['cls']],
                        bbox=[round(v,1) for v in d['box']], conf=round(d['confidence'],4)) for d in f['detections']]
            start = time.perf_counter()
            kwargs = dict(source_image=native[fid])
            if label != 'before':kwargs['offset_ms'] = source['offsetMs']
            module.collect(images[fid], source['yolo'], det, budget, pending, **kwargs)
            timings += time.perf_counter()-start
            for d in det:
                for p in d.get('riderView',{}).get('people',[]):
                    reference = old_obs[(fid,d['trackNo'],tuple(round(v,4) for v in p['sourceBox']))]
                    p['_auditKey'] = reference['key']
                    observed[reference['key']] = p
            batch.append((fid,source['offsetMs'],det))
        start = time.perf_counter()
        rider_encoder.describe(pending)
        timings += time.perf_counter()-start
        for detail in rider_encoder.last_diagnostics:
            diagnostics.append(dict(key=detail['person']['_auditKey'], **{k:v for k,v in detail.items() if k != 'person'}))
        for fid,ms,det in batch:
            for d in det:
                temporal.remember(history[d['trackNo']],ms,d['cls'],d.get('riderView'))
                if d['cls'] == 'motorcycle':views.append(dict(trackId=d['trackNo'],sourceFrame=fid,offsetMs=ms,view=d.get('riderView')))
    tracks = []
    describe = temporal.describe_person
    for t in old_tracks:
        captured = []
        def capture(group):
            group = list(group);captured.append(group)
            return describe(group)
        temporal.describe_person = capture
        start = time.perf_counter()
        attrs = temporal.summarize('motorcycle',history[t['id']],t['direction'],t['motion'])
        timings += time.perf_counter()-start
        temporal.describe_person = describe
        tracks.append(dict(id=t['id'],frames=t['frames'],attributes=attrs))
        for index,g in enumerate(captured):groups.append(dict(id=f"{t['id']}:{index}",keys=[p['_auditKey'] for p in g]))
    return dict(tracks=tracks, summary=summary(tracks), observations=observed, diagnostics=diagnostics, views=views,
                groups=groups, requests=encoder.requests, timing=dict(attributeSeconds=timings,
                    modelSeconds=encoder.model_seconds, modelCPUSeconds=encoder.model_cpu,
                    scoreLookupSeconds=encoder.lookup_seconds, measuredModel=model is not None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, default=ROOT.parent/'performance_logs')
    parser.add_argument('--measure', action='store_true')
    args = parser.parse_args();out = args.reports/'rider-v3-camera1-3fps';previous = args.reports/'rider-v2-camera1-3fps'
    base = args.reports/'tracking-camera1-20s'
    before_ai = load('trafficlens.ai.riders_v2_snapshot',out/'before_ai_riders.py')
    before_temporal = load('trafficlens.pipeline.riders_v2_snapshot',out/'before_temporal_riders.py')
    assert before_ai.PROMPTS == current_ai.PROMPTS, 'Helmet and colour scores must remain compatible'
    prior_meta = json.loads((previous/'comparison.json').read_bytes())
    for filename,source in [('before_ai_riders.py','/trafficlens/ai/riders.py'),
                            ('before_temporal_riders.py','/trafficlens/pipeline/riders.py')]:
        expected = [value for path,value in prior_meta['finalAttributeCodeHashes'].items()
                    if path.replace('\\','/').endswith(source)]
        assert len(expected) == 1 and hashlib.sha256((out/filename).read_bytes()).hexdigest() == expected[0]
    frames = json.loads((base/'after-3fps.json').read_bytes())['frames']
    assert len(frames) == 60 and all(0 <= f['seconds'] < 20 for f in frames)
    assert all(f['sourceFrame'] == 1+10*i and abs(f['seconds']-i/3) < 1e-6 for i,f in enumerate(frames))
    cache = json.loads((base/'detections.json').read_bytes());sources = {f['sourceFrame']:f for f in cache['frames']}
    old_tracks = json.loads((previous/'after-tracks.json').read_bytes())
    reference = json.loads((previous/'after-observations.json').read_bytes())
    old_obs = {(o['sourceFrame'],o['trackId'],tuple(round(v,4) for v in o['person']['sourceBox'])):o for o in reference}
    scores = {}
    for o in reference:
        for name,r in o['regions'].items():
            if not r.get('encoded'):continue
            crop = cv2.imdecode(np.fromfile(previous/r['image'],np.uint8),cv2.IMREAD_COLOR)
            scores[image_key(crop)] = dict(cosines=r['diagnostics']['cosines'],reference=r['image'],name=name)
    images = {f['sourceFrame']:cv2.imdecode(np.fromfile(base/'cache'/f"img{f['sourceFrame']:05d}.jpg",np.uint8),cv2.IMREAD_COLOR) for f in frames}
    native = {f['sourceFrame']:cv2.imdecode(np.fromfile(previous/'native'/f"img{f['sourceFrame']:05d}.jpg",np.uint8),cv2.IMREAD_COLOR) for f in frames}
    model = None
    if args.measure:
        from trafficlens.ai.models import ClipImageEmbedder
        model = ClipImageEmbedder(cache['settings']['image_embed_model'],cache['settings']['device'])
        # A small warm-up is excluded from the measurement.
        warm = [cv2.imdecode(np.fromfile(previous/r['reference'],np.uint8),cv2.IMREAD_COLOR) for r in list(scores.values())[:8]]
        model.embed_images(warm)
    results = {}
    timings = defaultdict(list)
    order = ['before','after','after','before'] if args.measure else ['before','after']
    for label in order:
        ai,temporal = (before_ai,before_temporal) if label == 'before' else (current_ai,current_temporal)
        result = run(label,ai,temporal,frames,sources,images,native,old_tracks,old_obs,scores,cache['settings']['ai_batch_size'],model)
        timings[label].append(result['timing']);results[label] = result
        print(json.dumps(dict(variant=label,**result['summary'],**result['timing'],encodedCrops=sum(map(len,result['requests'])))),flush=True)
    golden = prior_meta['summaries']['after']
    assert results['before']['summary']['countKnownTracks'] == golden['countKnownTracks']
    assert results['before']['summary']['shirtKnownPeople'] == golden['shirtKnownPeople']
    # Compare the three methods on exactly the same original person observations.
    cohort = []
    for group in results['before']['groups']:
        people = [results['before']['observations'][key] for key in group['keys']]
        row = dict(group)
        for method,drop in [('hsv',('shirtColor','shirtColorClip')),('clip',('shirtColor','shirtColorHsv')),('combined',())]:
            readings = [{k:v for k,v in p.items() if k not in drop} for p in people]
            row[method] = before_temporal.describe_person(readings).get('shirtColor')
        row['selective'] = current_temporal.describe_person([results['after']['observations'][key] for key in group['keys']]).get('shirtColor')
        cohort.append(row)
    meta = dict(scope='camera1 only, 0 <= t < 20s, 3 FPS, 60 frozen frames',
                note='Prediction counts, not accuracy. Model re-encoding is timing only; predictions reuse cached scores.',
                summaries={name:r['summary'] for name,r in results.items()},timings=timings,
                encodedRegions={name:dict(Counter(scores[image_key(cv2.imdecode(np.fromfile(previous/path,np.uint8),cv2.IMREAD_COLOR))]['name'] for paths in r['requests'] for path in paths)) for name,r in results.items()},
                commonCohort=dict(records=len(cohort),predictions={name:sum(r[name] is not None for r in cohort) for name in ['hsv','clip','combined','selective']}))
    for name,r in results.items():
        (out/f'{name}-replay.json').write_text(json.dumps({k:v for k,v in r.items() if k != 'timing'},indent=2))
    (out/'method-cohort.json').write_text(json.dumps(cohort,indent=2))
    filename = 'measured-comparison.json' if args.measure else 'comparison.json'
    (out/filename).write_text(json.dumps(meta,indent=2))
    deployed = run('deployed',current_ai,current_temporal,frames,sources,images,native,old_tracks,
                   old_obs,scores,cache['settings']['ai_batch_size'],None)
    assert deployed['summary'] == results['after']['summary']
    assert sum(map(len,deployed['requests'])) == 143
    (out/'deployed-replay.json').write_text(json.dumps(deployed,indent=2))
    print(json.dumps(meta['commonCohort']),flush=True)


if __name__ == '__main__':main()
