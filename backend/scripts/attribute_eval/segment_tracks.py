"""Sample up to ten observations per vehicle. Test geometry comes only from tracking."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from train_reviewed import ROOT, LOG, OLD, MOTOS, data, digest, save
from ua_cars import BASE, REFERENCE, split

PRIOR = LOG/'ua-cars-467-test109'
WEIGHT = ROOT/'backend/data/attribute-yolov8n-seg.pt'
EXPECTED = 'a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c'


def sample(boxes,w,h):
    valid = []
    for n,(l,t,r,b) in sorted(boxes.items()):
        l,t,r,b = max(0,l),max(0,t),min(w,r),min(h,b)
        if min(r-l,b-t)<8:
            continue
        quality = (r-l)*(b-t)*(.22 if min(l,t,w-r,h-b)<3 else 1)
        valid.append((n,[l,t,r,b],quality))
    if not valid:
        raise ValueError('No usable observation')
    groups = np.array_split(np.arange(len(valid)),min(10,len(valid)))
    return [max((valid[i] for i in g),key=lambda row:row[2]) for g in groups]


def requests():
    initial,extra,test = split()
    assert initial+extra==data(PRIOR/'train.json') and test==data(PRIOR/'test.json')
    audit = data(PRIOR/'verification.json')
    assert audit['passed'] and all(digest(PRIOR/k)==v for k,v in audit['hashes'].items())
    jobs = []
    def add(sid,kind,video,boxes,root):
        w,h = video['width'],video['height']
        for n,box,quality in sample(boxes,w,h):
            path = root/video['video_id']/f'img{n:05d}.jpg'
            assert path.is_file(), path
            jobs.append(dict(sid=sid,kind=kind,box=box,frame=n,quality=quality,
                             path=path.relative_to(ROOT).as_posix()))
    types = {r['sample_id']:r['vehicle_type'] for r in initial}
    for name in ['new-training-clips','new-video-e891d3ba']:
        root = LOG/name/'scan'
        batch = data(root/'batch.json')
        videos = {r['video_id']:r for r in batch['videos']}
        for row in batch['samples']:
            sid = row['sample_id']
            add(sid,types[sid],videos[row['video_id']],
                {int(n):box for n,box in row['track_frames'].items()},root/'images')
    batch = data(REFERENCE)
    videos = {r['video_id']:r for r in batch['videos']}
    refs = {r['sample_id']:r for r in batch['samples']}
    images = ROOT/'tools/annotation/data/images'
    for row in extra:
        sid = row['sample_id']
        a = refs[sid]
        boxes = {int(n):box for n,box in a.get('track_frames',{}).items()}
        if not boxes:
            boxes = {int(v['frame_id']):v['bbox'] for v in a['views']}
        boxes[int(row['frame_id'])] = json.loads(row['bbox'])
        add(sid,'car',videos[row['video_id']],boxes,images)
    tracks = {t['id']:t for t in data(OLD/'predictions/tracks.json')}
    for sid,t in data(BASE/'tracks.json').items():
        track = tracks[t['id']]
        video = videos[track['video']]
        w,h = video['width'],video['height']
        boxes = {1+round(ms*(video.get('fps') or 25)/1000):
                 np.rint(np.array(box)*[w,h,w,h]).astype(int).tolist() for ms,*box in track['boxes']}
        add(sid,t['vehicleType'],video,boxes,images)
    assert len({r['sid'] for r in jobs})==567
    assert len({(r['sid'],r['frame']) for r in jobs})==len(jobs)
    return sorted(jobs,key=lambda r:(r['path'],r['sid']))


def window(box,bike,shape):
    x,y,r,b = box
    w,h = r-x,b-y
    pad = int(max(w*.23,h*.27))
    top = int(1.45*h) if bike else pad
    return max(0,x-pad),max(0,y-top),min(shape[1],r+pad),min(shape[0],b+pad)


def segment(out):
    os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'tools/annotation/work/yolo'),YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false')
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    assert digest(WEIGHT)==EXPECTED
    jobs = requests()
    print('Views',len(jobs),Counter(Counter(r['sid'] for r in jobs).values()),flush=True)
    model = YOLO(str(WEIGHT),task='segment')
    out.mkdir(parents=True,exist_ok=False)
    path = None
    with (out/'segments.jsonl').open('x',encoding='utf8') as stream:
        for start in range(0,len(jobs),16):
            rows = jobs[start:start+16]
            patches = []
            for row in rows:
                if path != row['path']:
                    path = row['path']
                    im = cv2.imdecode(np.fromfile(ROOT/path,np.uint8),1)
                l,t,r,b = window(row['box'],row['kind'] in MOTOS,im.shape)
                row['offset'] = [l,t]
                patches.append(im[t:b,l:r].copy())
            results = model.predict(patches,imgsz=288,device='cpu',conf=.13,iou=.48,
                                    classes=[0,1,2,3,5,7],max_det=8,rect=False,verbose=False)
            for row,res in zip(rows,results,strict=True):
                row['objects'] = []
                if res.masks is not None:
                    for box,polygon in zip(res.boxes.data.tolist(),res.masks.xy,strict=True):
                        if len(polygon)<3:
                            continue
                        row['objects'].append(dict(cls=int(box[5]),confidence=round(box[4],4),
                            box=np.rint(box[:4]).astype(int).tolist(),
                            polygon=np.rint(polygon).astype(int).tolist()))
                stream.write(json.dumps(row,separators=(',',':'))+'\n')
            if start%320==0:
                print('Segmented',start+len(rows),'/',len(jobs),flush=True)
                stream.flush()
    save(out/'segmentation.json',dict(model=EXPECTED,views=len(jobs),tracks=567,
        segments=digest(out/'segments.jsonl'),script=digest(Path(__file__))))


if __name__=='__main__':
    segment(Path(sys.argv[1]))
