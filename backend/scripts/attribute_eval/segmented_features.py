"""Colour and reflectance statistics on segmented vehicles and rider regions."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from balanced_colors import correction
from refined_features import area, intersect
from train_reviewed import ROOT, MOTOS, data, digest, save, table


def overlap(a,b):
    common = intersect(a,b)
    return common/max(1,area(a)+area(b)-common)


def associate(row,dx):
    x,y,r,b = row['box']
    l,t = row['offset']
    box = [x-l,y-t,r-l,b-t]
    w,h = r-x,b-y
    bike = row['kind'] in MOTOS
    vehicles, people = [], []
    for obj in row['objects']:
        conf = obj['confidence']
        a,c,d,e = obj['box']
        if obj['cls'] in ((1,3) if bike else (2,5,7)):
            iou = overlap(box,obj['box'])
            if iou>.23:
                vehicles.append((iou*(.6+.4*conf),obj))
        elif bike and obj['cls']==0:
            cx = ((a+d)*.5-box[0])/w
            if (-.1<cx<1.1 and box[1]-.30*h<e<b-t+.22*h and c<box[1]+.17*h
                    and e-c>.45*h and d-a>4 and e-c>10):
                score = conf*(1-.65*abs(cx-.5))*(1-.28*abs(e-box[3])/h)
                people.append((score,obj))
    riders = []
    for score,obj in sorted(people,key=lambda it:-it[0]):
        if score>.115 and all(overlap(obj['box'],o['box'])<.66 for _,o in riders):
            riders.append((score,obj))
        if len(riders)==2:
            break
    if abs(dx)>.42*w:
        riders.sort(key=lambda it:sum(it[1]['box'][::2])*dx,reverse=True)
    else:
        riders.sort(key=lambda it:it[1]['box'][3],reverse=True)
    return max(vehicles,key=lambda it:it[0],default=(0,None)),riders


def describe(patch,mask,scene):
    pixels = patch[mask]
    if len(pixels)<6:
        return None
    hsv = cv2.cvtColor(pixels[:,None,:],cv2.COLOR_BGR2HSV)[:,0].astype(float)
    lab = cv2.cvtColor(pixels[:,None,:],cv2.COLOR_BGR2LAB)[:,0].astype(float)
    h,s,v = hsv.T
    c = s*v/255
    chrom = np.clip((c-12)/42,0,1)*np.clip((s-34)/55,0,1)
    bins = h/12
    left = bins.astype(int)
    f = bins-left
    hues = (np.bincount(left,weights=chrom*(1-f),minlength=15)+
            np.bincount((left+1)%15,weights=chrom*f,minlength=15))/len(v)
    light = np.bincount((v//24).astype(int),weights=1-chrom,minlength=11)/len(v)
    quant = np.percentile(np.column_stack([lab,s,v,c]),[5,20,40,60,80,92,98],axis=0)
    lo,mid,hi = scene
    rel = (quant[:,4]-mid)/max(40,hi-lo)
    glint = (quant[6,4]-quant[4,4])/255
    return np.r_[quant.ravel()/255,hues,light,rel,glint,v.std()/255,chrom.mean(),
                 np.mean(v<65),np.mean((s<50)&(v>175)),np.mean((s<35)&(v>224))]


def roi(im,row,rect,target,exclude,lut,scene,mode,preview=None,valid=None):
    l,t = row['offset']
    x,y,r,b = rect
    x,y = max(x,-l),max(y,-t)
    r,b = min(r,im.shape[1]-l),min(b,im.shape[0]-t)
    if min(r-x,b-y)<3:
        return None
    crop = im[t+y:t+b,l+x:l+r]
    mask = np.full(crop.shape[:2],int(target is None),np.uint8)
    for obj,val in [(target,1)]+[(obj,0) for obj in exclude]:
        if obj is not None:
            polygon = np.asarray(obj['polygon'],np.int32)-[x,y]
            cv2.fillPoly(mask,[polygon.astype('int32')],val)
    dim = 48
    image = cv2.resize(cv2.LUT(crop,lut),(dim,dim),interpolation=cv2.INTER_AREA)
    selected = cv2.resize(mask,(dim,dim),interpolation=cv2.INTER_NEAREST)>0
    yy,xx = np.mgrid[:dim,:dim]/dim
    if mode=='bike':
        keep = (yy>.12)&(yy<.74)&(abs(xx-.5)<.46)
        focus = (yy>.24)&(yy<.63)
    elif mode=='car':
        # Prefer smooth panels over edges, the central windscreen strip and wheels.
        keep = (yy>.05)&(yy<.82)&(abs(xx-.5)<.45)
        focus = ((yy<.26)|(yy>.49)|(abs(xx-.5)>.31))&(yy<.73)
    elif mode=='helmet':
        keep = (yy<.18)&(abs(xx-.5)<.43)
        focus = (yy<.12)
    else:
        keep = (yy>.18)&(yy<.52)&(abs(xx-.5)<.42)
        focus = (yy>.23)&(yy<.46)&(abs(xx-.5)<.29)
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edge = cv2.morphologyEx(gray,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    primary = keep&selected
    if valid is not None:
        primary &= valid
        if primary.sum()<20:
            return None
    if primary.sum()<20:
        if mode in ('helmet','shirt'):
            return None
        primary = keep
    core = primary&focus&(edge<65)
    if core.sum()<max(12,.12*primary.sum()):
        core = primary&focus
    first = describe(image,primary,scene)
    second = describe(image,core,scene)
    if preview is not None:
        preview(image, primary, primary if second is None else core, primary is keep)
    sharpness = np.clip(cv2.Laplacian(gray,cv2.CV_32F).std()/25,.5,1.6)
    return np.hstack([first,first if second is None else second]),float(sharpness)


def extract(out):
    settings = data(out/'segmentation.json')
    assert settings['segments']==digest(out/'segments.jsonl')
    paths,tracks = defaultdict(list),defaultdict(list)
    with (out/'segments.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            paths[row['path']].append(row)
            tracks[row['sid']].append(row)
    movement = {}
    for sid,seq in tracks.items():
        seq.sort(key=lambda r:r['frame'])
        movement[sid] = (sum(seq[-1]['box'][::2])-sum(seq[0]['box'][::2]))*.5

    def process(path):
        im = cv2.imdecode(np.fromfile(ROOT/path,np.uint8),1)
        lut = correction(im).reshape(256,1,3)
        scene = np.percentile(cv2.LUT(im[::12,::12],lut).mean(axis=2),[10,50,90])
        result = []
        for row in paths[path]:
            sid = row['sid']
            (score,vehicle),riders = associate(row,movement[sid])
            l,t = row['offset']
            x,y,r,b = row['box']
            mode = 'bike' if row['kind'] in MOTOS else 'car'
            regions = [('color',mode,[x-l,y-t,r-l,b-t],vehicle,[o for _,o in riders],score)]
            for idx,(conf,obj) in enumerate(riders):
                for key in ('helmet','shirt'):
                    field = key+'_color'+('_2' if idx else '')
                    regions.append((field,key,obj['box'],obj,[o for _,o in riders if o!=obj],conf))
            for field,mode,box,obj,exclude,conf in regions:
                desc = roi(im,row,box,obj,exclude,lut,scene,mode)
                if desc is None:
                    continue
                feat,sharpness = desc
                quality = (.22+conf)*sharpness*np.sqrt(row['quality'])
                result.append((sid,field,feat,quality,int(obj is not None)))
        return result

    cv2.setNumThreads(1)
    grouped = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(process,paths)):
            for sid,field,feat,quality,found in result:
                grouped[sid,field].append((quality,feat,found))
            if i%500==0:
                print('Feature frames',i,len(paths),flush=True)
    audit = []
    arrays = {'multi':{},'sharp':{}}
    for (sid,field),seq in grouped.items():
        ordered = sorted(seq,key=lambda item:-item[0])
        values = np.asarray([v for _,v,_ in ordered])
        assert np.isfinite(values).all()
        n = min(len(seq),max(3,round(.6*len(seq))))
        for name,arr in [('multi',values),('sharp',values[:n])]:
            arrays[name][sid+'_'+field] = np.median(arr,axis=0).astype('float32')
        audit.append(dict(sample_id=sid,field=field,views=len(seq),best_views=n,
                          detections=sum(found for _,_,found in ordered)))
    assert len(tracks)==567 and all((sid,'color') in grouped for sid in tracks)
    for name,arr in arrays.items():
        np.savez_compressed(out/(name+'.npz'),**arr)
    table(out/'regions.csv',audit)
    save(out/'regions.json',dict(frames=len(paths),tracks=len(tracks),script=digest(Path(__file__)),
        available=Counter(row['field'] for row in audit),
        segmented=sum(row['detections'] for row in audit if row['field']=='color')))


if __name__=='__main__':
    extract(Path(sys.argv[1]))
