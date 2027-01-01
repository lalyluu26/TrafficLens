"""Estimate head/shoulder locations and reject overlapping duplicate people."""
import argparse
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

from train_reviewed import ROOT, data, save, digest


def run(source,out):
    import torch
    os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'tools/annotation/work/yolo'),
                      YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
    from ultralytics import YOLO
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    for filename in ['train.json','test.json','tracks.json','views.json','split.json']:
        shutil.copyfile(source/filename,out/filename)
    weights=ROOT/'backend/data/attribute-yolov8n-pose.pt'
    model=YOLO(str(weights))
    jobs=data(source/'people.json')
    for start in range(0,len(jobs),12):
        part=jobs[start:start+12]
        patches=[]
        origins=[]
        for row in part:
            im=cv2.imdecode(np.fromfile(ROOT/row['path'],np.uint8),1)
            x,y,r,b=row['box']
            d=b-y
            pad=round(max(d*.35,(r-x)*.25))
            l,t=max(0,x-pad),max(0,y-round(1.55*d))
            patches.append(im[t:b+round(.18*d),l:r+pad])
            origins.append([l,t])
        results=model.predict(patches,imgsz=384,device='cpu',conf=.18,iou=.45,
                              rect=False,verbose=False,max_det=6)
        for row,res,(l,t) in zip(part,results,origins,strict=True):
            row['people']=[]
            for det,keypoints in zip(res.boxes.data.cpu().tolist(),res.keypoints.data.cpu().tolist(),strict=True):
                x,y,r,b,conf,_=det
                row['people'].append(dict(box=[x+l,y+t,r+l,b+t],confidence=conf,
                    points=[[x+l,y+t,c] for x,y,c in keypoints]))
        if start%120==0:
            print('Pose regions',start,len(jobs),flush=True)
    save(out/'pose.json',jobs)
    save(out/'region_settings.json',dict(model=str(weights.relative_to(ROOT)),sha256=digest(weights),
        imgsz=384,confidence=.18,iou=.45,source_views_sha256=digest(source/'views.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.source,args.output)
