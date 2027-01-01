"""Measure smooth paint surfaces and pose-aligned upper-body colours."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

from balanced_colors import correction
from extend_shirt_pose import segments
from segmented_features import associate, describe, overlap
from train_reviewed import MOTOS, ROOT, data, digest, save, table


def patch(im,lut,rect,offset,obj,exclude):
    x,y,r,b = rect
    height,width = im.shape[:2]
    x,y,r,b = max(0,x),max(0,y),min(width,r),min(height,b)
    if min(r-x,b-y)<4:
        return None
    mask = np.full((b-y,r-x),int(obj is None),np.uint8)
    for target,value in [(obj,1)]+[(o,0) for o in exclude]:
        if target:
            poly = np.asarray(target['polygon'])+offset-[x,y]
            cv2.fillPoly(mask,[poly.astype(np.int32)],value)
    image = cv2.LUT(im[y:b,x:r],lut)
    return (cv2.resize(image,(64,64),interpolation=cv2.INTER_AREA),
            cv2.resize(mask,(64,64),interpolation=cv2.INTER_NEAREST)>0)


Y,X = np.mgrid[:64,:64]/64


def panels(image,mask,scene,bike):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    chroma = np.ptp(image,axis=2)
    edge = cv2.morphologyEx(gray,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    body = (abs(X-.5)<.42)&(Y>.07)&(Y<.76)
    preferred = ((Y>.20)&(Y<.64)) if bike else ((Y<.26)|(Y>.49)|(abs(X-.5)>.31))
    smooth = mask&body&(chroma<42)&(edge<36)
    if smooth.sum()<40:
        smooth = mask&body
    if smooth.sum()<20:
        smooth = body
    low,mid,high = scene
    values = []
    for region in (smooth,smooth&preferred,smooth&(Y<.43),smooth&(Y>=.43)):
        if region.sum()<20:
            region = smooth
        light = gray[region].astype(float)
        quant = np.percentile(light,[10,30,50,70,85,95,99])
        relative = (quant-mid)/max(45,high-low)
        # Separate broad white surfaces from small bright specular highlights.
        values.extend(np.r_[quant/255,relative,(quant[-1]-quant[3])/255,
            light.std()/255,np.mean(light>high),np.mean(light>210),np.mean(light<mid),
            np.mean(light<75),np.median(chroma[region])/255])
    return np.asarray(values),float(smooth.sum()/body.sum())


def shirt(image,mask,rect,person,scene):
    x,y,r,b = rect
    center,hip,span,top,depth = .5,.5,.60,.22,.27
    mode = 'mask'
    if person:
        pts = np.asarray(person['points'])
        shoulders,hips = pts[5:7],pts[11:13]
        if shoulders[:,2].min()>.32:
            sx,sy = shoulders[:,:2].mean(0)
            center = np.clip((sx-x)/(r-x),.22,.78)
            top = np.clip((sy-y)/(b-y),.14,.38)
            span = np.clip(np.linalg.norm(shoulders[0,:2]-shoulders[1,:2])/(r-x),.34,.84)
            hip = center
            mode = 'shoulders'
            if hips[:,2].min()>.30:
                hx,hy = hips[:,:2].mean(0)
                hip = np.clip((hx-x)/(r-x),.20,.80)
                depth = np.clip((hy-sy)/(b-y),.18,.44)
                mode = 'shoulders_hips'
    along = (Y-top)/depth
    across = abs(X-(center+(hip-center)*along))/span
    torso = mask&(along>.01)&(along<.85)&(across<.54)
    core = torso&(along>.10)&(along<.70)&(across<.34)
    if torso.sum()<28:
        return None
    if core.sum()<16:
        core = torso
    first = describe(image,torso,scene)
    second = describe(image,core,scene)
    return np.r_[first,second],mode,float(core.sum())


def extract(out):
    assert data(out/'pose_settings.json')['pose']==digest(out/'pose.json')
    pose = {(r['sid'],r['frame']):r['people'] for r in data(out/'pose.json')}
    by_path,by_track = defaultdict(list),defaultdict(list)
    for row in segments():
        if row['kind'] not in MOTOS and row['kind']!='car':
            continue
        by_path[row['path']].append(row)
        by_track[row['sid']].append(row)
    dx = {}
    for sid,seq in by_track.items():
        seq.sort(key=lambda a:a['frame'])
        dx[sid] = (sum(seq[-1]['box'][::2])-sum(seq[0]['box'][::2]))*.5

    def process(path):
        im = cv2.imdecode(np.fromfile(ROOT/path,np.uint8),1)
        lut = correction(im).reshape(256,1,3)
        scene = np.percentile(cv2.LUT(im[::12,::12],lut).mean(axis=2),[10,50,90])
        result = []
        for row in by_path[path]:
            sid = row['sid']
            bike = row['kind'] in MOTOS
            (conf,vehicle),riders = associate(row,dx[sid])
            offset = row['offset']
            image,mask = patch(im,lut,row['box'],offset,vehicle,[o for _,o in riders])
            desc,coverage = panels(image,mask,scene,bike)
            quality = np.sqrt(row['quality'])*(.25+conf)*(.2+coverage)
            result.append((sid+'_color',quality,desc,'vehicle' if vehicle else 'box'))
            if not bike:
                continue
            people = list(pose[sid,row['frame']])
            for i,(score,obj) in enumerate(riders):
                rect = [v+offset[j%2] for j,v in enumerate(obj['box'])]
                person = max(people,key=lambda p:overlap(rect,p['box']),default=None)
                if person and overlap(rect,person['box'])>.40:
                    people.remove(person)
                else:
                    person = None
                pair = patch(im,lut,rect,offset,obj,[o for _,o in riders if o is not obj])
                if pair is None:
                    continue
                info = shirt(*pair,rect,person,scene)
                if info is None:
                    continue
                desc,mode,area = info
                quality = score*np.sqrt(row['quality']*area)*(.6 if mode=='mask' else 1)
                result.append((sid+'_shirt_color'+('_2' if i else ''),quality,desc,mode))
        return result

    cv2.setNumThreads(1)
    grouped = defaultdict(list)
    modes = Counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(process,by_path)):
            for key,quality,desc,mode in result:
                grouped[key].append((quality,desc,mode))
                modes[mode]+=1
            if i%600==0:
                print('Frames',i,len(by_path),flush=True)
    arrays,audit = {},[]
    for key,seq in grouped.items():
        chosen = sorted(seq,key=lambda item:-item[0])[:max(3,round(.6*len(seq)))]
        matrix = np.stack([a[1] for a in chosen])
        med = np.median(matrix,axis=0)
        # Track-level spread captures changes in apparent brightness as a vehicle moves.
        if '_shirt_' not in key:
            med = np.r_[med,np.percentile(matrix,80,axis=0)-np.percentile(matrix,20,axis=0)]
        assert np.isfinite(med).all()
        arrays[key] = med.astype('float32')
        audit.append(dict(key=key,available=len(seq),used=len(chosen),
                          pose_aligned=sum(a[2].startswith('shoulders') for a in chosen)))
    assert all(sid+'_color' in arrays for sid in by_track)
    np.savez_compressed(out/'regions.npz',**arrays)
    table(out/'regions.csv',audit)
    save(out/'extraction.json',dict(frames=len(by_path),vehicles=len(by_track),counts=modes,
        script=digest(Path(__file__)),settings=digest(out/'pose_settings.json'),features=digest(out/'regions.npz')))
    print(modes,flush=True)


if __name__=='__main__':
    extract(Path(sys.argv[1]))
