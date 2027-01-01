"""Fill missing shoulder and hip observations on the existing segmented tracks."""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from train_reviewed import ROOT, LOG, MOTOS, data, digest, save

SOURCE = LOG/'segmented-colors-467-test109'
POSE = LOG/'reviewed-attributes-v2'
WEIGHTS = ROOT/'backend/data/attribute-yolov8n-pose.pt'


def segments():
    assert digest(SOURCE/'segments.jsonl')==data(SOURCE/'segmentation.json')['segments']
    with (SOURCE/'segments.jsonl').open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def run(out):
    os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'tools/annotation/work/yolo'),
                      YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    assert digest(WEIGHTS)==data(POSE/'region_settings.json')['sha256']
    old = {(r['sid'],r['frame']):r for r in data(POSE/'pose.json')}
    jobs,reused = [],[]
    for row in segments():
        if row['kind'] not in MOTOS:
            continue
        rec = {k:row[k] for k in ('sid','frame','path','box')}
        cached = old.get((row['sid'],row['frame']))
        if cached and cached['box']==row['box'] and cached['path']==row['path']:
            reused.append(dict(**rec,people=cached['people']))
        else:
            jobs.append(rec)
    print('Reuse',len(reused),'New',len(jobs),flush=True)
    yolo = YOLO(str(WEIGHTS),task='pose')
    out.mkdir(exist_ok=False,parents=True)
    for start in range(0,len(jobs),12):
        rows = jobs[start:start+12]
        patches,origins = [],[]
        for row in rows:
            im = cv2.imdecode(np.fromfile(ROOT/row['path'],np.uint8),1)
            x,y,r,b = row['box']
            h = b-y
            pad = round(max(h*.35,(r-x)*.25))
            l,t = max(0,x-pad),max(0,y-round(h*1.55))
            patches.append(im[t:b+round(.18*h),l:r+pad].copy())
            origins.append((l,t))
        results = yolo.predict(patches,imgsz=384,conf=.18,iou=.45,device='cpu',max_det=6,
                               rect=False,verbose=False)
        for row,res,(l,t) in zip(rows,results,origins,strict=True):
            row['people'] = []
            for box,points in zip(res.boxes.data.tolist(),res.keypoints.data.tolist(),strict=True):
                x,y,r,b,conf,_ = box
                row['people'].append(dict(box=[x+l,y+t,r+l,b+t],confidence=conf,
                    points=[[a+l,c+t,v] for a,c,v in points]))
        if start%240==0:
            print('Pose',start,len(jobs),flush=True)
    save(out/'pose.json',reused+jobs)
    save(out/'pose_settings.json',dict(reused=len(reused),new=len(jobs),pose=digest(out/'pose.json'),
         weights=digest(WEIGHTS),source=digest(POSE/'pose.json'),segments=digest(SOURCE/'segments.jsonl')))


if __name__=='__main__':
    run(Path(sys.argv[1]))
