"""Train attribute heads on the three reviewed B videos. Keep legacy tracks for testing only."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LOG = ROOT / 'performance_logs'
OLD = LOG / 'attributes-final-20270101'
WEIGHTS = ROOT / 'backend/data/validation-yolov8n.pt'
MOTOS = {'motorcycle', 'bicycle'}
sys.path.insert(0, str(ROOT/'tools/annotation'))
from storage import Store


def data(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')


def table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def choose(boxes, w, h):
    def rank(item):
        _, (x,y,r,b) = item
        return (r-x)*(b-y) * (1 if min(x,y,w-r,h-b) > 2 else .22)
    # Spread observations over the track without using manually selected reference frames.
    eligible = [(n, box) for n, box in sorted(boxes) if min(box[2]-box[0],box[3]-box[1]) >= 8]
    if not eligible:
        return []
    indices = np.array_split(np.arange(len(eligible)), min(5,len(eligible)))
    return [max((eligible[i] for i in group),key=rank) for group in indices]


def inputs(out):
    train, test, tracks, requests, sources = [], [], {}, {}, {}
    for name in ['new-training-clips','new-video-e891d3ba']:
        folder=LOG/name
        st=Store(folder/'scan',folder/'review.sqlite')
        rows=st.read()['B']
        for vid,v in st.videos.items():
            sources[vid]=v['source_sha256']
        for sid,s in st.samples.items():
            row=rows[sid]
            if row['status']!='done':
                continue
            vid=s['video_id']
            v=st.videos[vid]
            train.append(dict(sample_id=sid,video_id=vid,**row))
            boxes=[(int(n),b) for n,b in s['track_frames'].items()]
            t=choose(boxes,v['width'],v['height'])
            requests[sid]=(folder/'scan/images'/vid,t,row['vehicle_type'])
    assert len(train)==283 and len(sources)==len(set(sources.values()))==3
    audit=data(OLD/'official-report/verification.json')
    assert audit['passed']
    for key in ['final-export/final_annotations.csv','predictions/tracks.json']:
        assert digest(OLD/key)==audit['inputHashes'][key]
    test=read_csv(OLD/'final-export/final_annotations.csv')
    videos={v['video_id']:v for v in data(OLD/'inputs/batch.json')['videos']}
    assert not set(sources).intersection(videos)
    assert not set(sources.values()).intersection(v.get('source_sha256') for v in videos.values())
    mapping=data(OLD/'official-report/report.json')['mapping']
    assert len(mapping)==len(set(mapping.values()))==310 and len(test)==326
    by_id={t['id']:t for t in data(OLD/'predictions/tracks.json')}
    for row in test:
        sid=row['sample_id']
        assert sid not in requests
        if sid not in mapping:
            continue
        t=by_id[mapping[sid]]
        vid=t['video']
        assert vid==row['video_id']
        v=videos[vid]
        w,h=v['width'],v['height']
        boxes=[(1+round(ms*(v.get('fps') or 25)/1000),
                np.rint(np.array(box)*[w,h,w,h]).astype(int).tolist()) for ms,*box in t['boxes']]
        requests[sid]=(ROOT/'tools/annotation/data/images'/vid,choose(boxes,w,h),t['vehicleType'])
        tracks[sid]={k:t.get(k) for k in ['id','vehicleType','direction','motion','color']}
    save(out/'split.json',dict(train_sources=sources,train_ids=[r['sample_id'] for r in train],
        test_videos=sorted(videos),test_ids=[r['sample_id'] for r in test],matched=len(mapping),
        detector_sha256=digest(WEIGHTS),test_inputs=audit['inputHashes'],
        mapping_sha256=digest(OLD/'official-report/report.json')))
    save(out/'train.json',train)
    save(out/'test.json',test)
    save(out/'tracks.json',tracks)
    return requests


def person_boxes(out, jobs):
    import torch
    os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'tools/annotation/work/yolo'),YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false')
    from ultralytics import YOLO
    torch.set_num_threads(4)
    yolo=YOLO(str(WEIGHTS))
    for start in range(0,len(jobs),16):
        subset=jobs[start:start+16]
        crops=[]
        for row in subset:
            im=row.pop('patch')
            crops.append(im)
        results=yolo.predict(crops,classes=[0],imgsz=256,device='cpu',conf=.12,iou=.5,
                             rect=False,verbose=False,max_det=8)
        for row,res in zip(subset,results,strict=True):
            l,t=row['origin']
            row['people']=[[round(x+l),round(y+t),round(r+l),round(b+t),round(conf,4)]
                           for x,y,r,b,conf,_ in res.boxes.data.cpu().tolist()]
        if start%240==0:
            print('Rider crops',start,len(jobs),flush=True)
    save(out/'people.json',jobs)


def extract(out):
    out.mkdir(parents=True,exist_ok=False)
    requests=inputs(out)
    views=defaultdict(list)
    jobs=[]
    cache={}
    for sid,(root,frames,kind) in requests.items():
        for n,box in frames:
            path=root/f'img{n:05d}.jpg'
            im=cv2.imdecode(np.fromfile(path,np.uint8),1)
            h,w=im.shape[:2]
            x,y,r,b=box
            assert 0<=x<r<=w and 0<=y<b<=h
            row=dict(sid=sid,frame=n,box=box,path=path.relative_to(ROOT).as_posix(),kind=kind)
            if kind in MOTOS:
                d=b-y
                pad=round(max(d*.35,(r-x)*.25))
                l,t=max(0,x-pad),max(0,y-round(1.55*d))
                patch=im[t:b+round(.18*d),l:r+pad]
                jobs.append(dict(**row,origin=[l,t],patch=patch.copy()))
            views[sid].append(row)
    save(out/'views.json',views)
    print('Vehicle tracks',len(views),flush=True)
    person_boxes(out,jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    extract(args.output)
