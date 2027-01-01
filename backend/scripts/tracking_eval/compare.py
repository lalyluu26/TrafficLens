"""Replay cached detections only, on identical inputs before and after the guard change."""
import importlib.util
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/aifix'),str(ROOT/'scripts/attribute_eval')]
from trafficlens.ai.engine import TrackerFactory, CLASS_IDS
from aifix_overlay import patches
from predict import peak_mb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rate',type=int,choices=[1,3,5])
    parser.add_argument('--variant',choices=['before','after'])
    args=parser.parse_args()
    out=Path('/reports/tracking-camera1-20s')
    if args.rate is None:
        runs={}
        for rate in [1,3,5]:
            for name in ['before','after']:
                subprocess.run([sys.executable,__file__,'--rate',str(rate),'--variant',name],check=True)
                runs[f'{name}-{rate}fps']=json.loads((out/f'{name}-{rate}fps.json').read_bytes())['summary']
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [out/'before_patches.py',Path(patches.__file__),ROOT/'trafficlens/ai/tracking_guard.py',out/'detections.json']}
        (out/'comparison.json').write_text(json.dumps(dict(scope='camera1, 0 <= t < 20s',runs=runs,hashes=hashes,
            note='Fresh process per configuration. Cached detection time excludes model load and image preparation. Tracking time excludes image IO.'),indent=2))
        return
    cache=json.loads((out/'detections.json').read_bytes())
    spec=importlib.util.spec_from_file_location('before_tracker',out/'before_patches.py')
    before=importlib.util.module_from_spec(spec); spec.loader.exec_module(before)
    result={'scope':dict(camera=cache['camera'],start=0,endExclusive=20), 'runs':{}}
    images={f['sourceFrame']:cv2.imdecode(np.fromfile(out/'cache'/f"img{f['sourceFrame']:05d}.jpg",np.uint8),cv2.IMREAD_COLOR)
            for f in cache['frames']}
    import supervision as sv
    for rate in [args.rate]:
        source=[f for f in cache['frames'] if (f['sourceFrame']-1)%(30//rate)==0]
        assert len(source)==20*rate
        for name,mod in [(args.variant,before if args.variant=='before' else patches)]:
            factory=mod.LowFpsTrackerFactory(TrackerFactory(rate,3.),.5,.3,.25,.8)
            tracker=factory.create(); raw=[]; byte_update=tracker.tracker.update
            def capture(detections,**kwargs):
                r=byte_update(detections,**kwargs)
                raw[:]=list(map(int,r.tracker_id))
                return r
            tracker.tracker.update=capture
            frames=[];wall=cpu=0.
            for f in source:
                data=f['trackerInput']
                det=sv.Detections(xyxy=np.array([d[2] for d in data],np.float32).reshape(-1,4),
                    confidence=np.array([d[1] for d in data],np.float32),class_id=np.array([CLASS_IDS[d[0]] for d in data]))
                mod.CURRENT_FRAME['image']=images[f['sourceFrame']]
                start,used=time.perf_counter(),time.process_time()
                r=tracker.update(det,timestamp=f['seconds'])
                wall+=time.perf_counter()-start;cpu+=time.process_time()-used
                events=tracker._guard.events if name=='after' else []
                rows=[]
                for i,(box,tid,c,conf) in enumerate(zip(r.xyxy,r.tracker_id,r.class_id,r.confidence,strict=True)):
                    if tid<0:continue
                    ix=min(range(len(data)),key=lambda k:sum((float(a)-float(b))**2 for a,b in zip(box,data[k][2])))
                    assert np.max(np.abs(np.array(data[ix][2])-box))<.001
                    rows.append(dict(input=ix,box=box.tolist(),cls=int(c),confidence=float(conf),byteId=raw[i],id=int(tid),
                        guard=next((e for e in events if e['inner']==raw[i]),None)))
                frames.append(dict(sourceFrame=f['sourceFrame'],seconds=f['seconds'],detections=rows))
            summary=dict(sampleFPS=rate,frames=len(source),trackingSeconds=wall,trackingCPUSeconds=cpu,
                trackingCPUPercent=100*cpu/wall,trackingFPS=len(source)/wall,peakRSSMiB=peak_mb(),
                cachedDetectionSeconds=sum(f['detectionSeconds'] for f in source),
                cachedDetectionCPUSeconds=sum(f['detectionCPUSeconds'] for f in source),
                uniquePublicIds=len({r['id'] for f in frames for r in f['detections']}))
            with (out/f'{name}-{rate}fps.json').open('w') as handle:
                json.dump(dict(summary=summary,frames=frames),handle,allow_nan=False)
            result['runs'][f'{name}-{rate}fps']=summary
            print(json.dumps(summary),flush=True)
    # Attribute/search branches are deliberately absent from this cost comparison.


if __name__=='__main__':main()
