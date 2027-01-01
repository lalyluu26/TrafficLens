"""Cache the union of 1/3/5 FPS detections for camera 1, strictly 0 <= t < 20s."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/attribute_eval')]
from predict import setup, frames, peak_mb


def main():
    out = Path('/reports/tracking-camera1-20s')
    dest = out/'cache'
    dest.mkdir(exist_ok=False)
    engine, settings = setup(5)
    from trafficlens.ai import engine as core
    from aifix_overlay.ai import settings as fix
    wanted = set(range(0,600,6)) | set(range(0,600,10))
    rows=[]
    source=Path('/images/camera1_offline_1')
    # Sampling at source FPS performs the same resize and JPEG encode as predict.py.
    for item in frames(source,30,30,settings):
        index=item['frameNo']
        if index>=600: break
        if index not in wanted: continue
        start,cpu=time.perf_counter(),time.process_time()
        image=core.decode(item['jpegB64'])
        engine._frame_people=[]
        engine._raw_detections=None
        found=core.without_riders(engine.detector.detect(image))
        rows.append(dict(sourceFrame=index+1,seconds=index/30,offsetMs=item['offsetMs'],
            yolo=engine._raw_detections,trackerInput=[list(d) for d in found],
            detectionSeconds=time.perf_counter()-start,detectionCPUSeconds=time.process_time()-cpu,
            sourceHash=hashlib.sha256((source/f'img{index+1:05d}.jpg').read_bytes()).hexdigest()))
        (dest/f'img{index+1:05d}.jpg').write_bytes(base64.b64decode(item['jpegB64']))
        if len(rows)%20==0: print(f'cached {len(rows)}/140 source frames',flush=True)
    assert len(rows)==140
    meta=dict(camera='camera1_offline_1',start=0,endExclusive=20,sourceFPS=30,
        rates=[1,3,5],sourceFrames=600,frames=rows,settings=settings.model_dump(mode='json'),
        aifix=fix.model_dump(mode='json'),peakRSSMiB=peak_mb(),
        note='YOLO and existing rider relabel only. No tracking, person attributes, DB or search calls.')
    with (out/'detections.json').open('x') as f: json.dump(meta,f,indent=2)
    print('cache complete',flush=True)


if __name__=='__main__': main()
