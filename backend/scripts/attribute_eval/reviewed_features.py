"""Extract per-track appearance and rider geometry from detected boxes only."""
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from train_reviewed import ROOT, MOTOS, data, save


def appearance(im,valid=None):
    if valid is not None:
        # Use only downsampled pixels whose entire support is visible.
        valid=cv2.resize(valid.astype(np.float32),(24,24),interpolation=cv2.INTER_AREA)>.999
        if valid.sum()<6:
            return None
    im=cv2.resize(im,(24,24),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
    h,s,v=cv2.split(hsv)
    result=[]
    for mask in [np.s_[:,:],np.s_[3:20,5:19]]:
        if valid is not None:
            allowed = np.zeros_like(valid)
            allowed[mask] = valid[mask]
            mask = allowed if allowed.sum()>=6 else valid
        hh,ss,vv=h[mask],s[mask],v[mask]
        values=np.column_stack([lab[mask].reshape(-1,3),ss.ravel(),vv.ravel()])[:,None,:]
        result.extend(np.percentile(values,[10,25,50,75,90,96],axis=(0,1)).ravel()/255)
        sat=(ss>55)&(vv>55)
        result.extend(np.bincount(((hh.astype(int)+6)%180//12).ravel(),
                      weights=(sat*ss.astype(float)/255).ravel(),minlength=15)/hh.size)
        result.extend([sat.mean(),(vv<70).mean(),((ss<48)&(vv>175)).mean()])
    return np.asarray(result)


def associated(row):
    x,y,r,b=row['box']
    w,d=r-x,b-y
    people=[]
    for l,t,q,z,prob in row['people']:
        cx=((l+q)*.5-x)/w
        if (not -.09<cx<1.09 or not y-.31*d<z<=b+.17*d or
                t>y+.18*d or z-t<.46*d or t<y-1.53*d):
            continue
        score=prob*(1-.48*abs(cx-.5))*(1-.32*abs((z-b)/d))
        people.append((score,(l,t,q,z)))
    return sorted(people,reverse=True)[:3]


def clip(im,rect):
    h,w=im.shape[:2]
    l,t,r,b=np.rint(rect).astype(int)
    return im[np.clip(t,0,h-1):np.clip(b,1,h),np.clip(l,0,w-1):np.clip(r,1,w)]


def face_chest(im,p):
    x,y,r,b=p
    w,h=r-x,b-y
    def window(a,t,c,z):
        return clip(im,[x+a*w,y+t*h,x+c*w,y+z*h])
    return {'shirt_color':appearance(window(.15,.21,.85,.51)),
            'helmet_color':appearance(window(.18,0,.82,.20))}


def features(out):
    views=data(out/'views.json')
    people={(r['sid'],r['frame']):r for r in data(out/'people.json')}
    info={}
    by_path=defaultdict(list)
    per_track=defaultdict(lambda:defaultdict(list))
    for sid,frames in views.items():
        motion=np.array([np.mean([r['box'][0],r['box'][2]]) for r in frames])
        for row in frames:
            by_path[row['path']].append((row,motion[-1]-motion[0]))
    for i,(path,targets) in enumerate(by_path.items()):
        im=cv2.imdecode(np.fromfile(ROOT/path,np.uint8),1)
        for row,dx in targets:
            sid=row['sid']
            groups=per_track[sid]
            x,y,r,b=row['box']
            w,d=r-x,b-y
            obj=im[y:b,x:r]
            patch=cv2.resize(obj,(48,48),interpolation=cv2.INTER_AREA)
            groups['color'].append(np.hstack([appearance(patch),appearance(patch[2:30,4:44]),
                                              appearance(patch[19:42,5:43])]))
            if row['kind'] not in MOTOS:
                continue
            matches=associated(people[sid,row['frame']])
            conf=[s for s,_ in matches]+[0.,0.,0.]
            pairs=matches[:2]
            if len(pairs)>1:
                if abs(dx)>.42*w:
                    pairs.sort(key=lambda p:(p[1][0]+p[1][2])*dx,reverse=True)
                else:
                    pairs.sort(key=lambda p:p[1][3],reverse=True)
            contexts=[rect for _,rect in pairs]
            if not contexts:
                contexts=[(x,y-.85*d,r,b-.08*d)]
            for j,p in enumerate(contexts):
                for k,arr in face_chest(im,p).items():
                    groups[k+('_2' if j else '')].append(arr)
            # Preserve the fraction of frames with two plausible riders and separation.
            geometry=[min(2.5,w/d),conf[0],conf[1],conf[2],
                      float(conf[1]>.18),float(conf[1]>.4),float(conf[0]>.35)]
            for rect in contexts[:2]:
                l,t,q,z=rect
                geometry.extend([(q-l)/w,(z-t)/d,((l+q)/2-x)/w,(y-t)/d])
            geometry.extend([0.]*(15-len(geometry)))
            upper=clip(im,[x,y-.85*d,r,y+.20*d])
            gray=cv2.cvtColor(cv2.resize(upper,(32,24)),cv2.COLOR_BGR2GRAY)
            edges=cv2.Canny(gray,60,130)
            geometry.extend([gray.std()/100,edges.mean()/255])
            groups['riders'].append(np.array(geometry))
        if i%500==0:
            print('Feature images',i,len(by_path),flush=True)
    arrays={}
    for sid,groups in per_track.items():
        info[sid]=dict(frames=len(groups['color']),second_views=len(groups.get('helmet_color_2',[])))
        for key,arr in groups.items():
            if key=='riders':
                v=np.hstack([np.mean(arr,axis=0),np.max(arr,axis=0),np.std(arr,axis=0)])
            else:
                v=np.median(arr,axis=0)
            arrays[sid+'_'+key]=v.astype('float32')
    np.savez_compressed(out/'features.npz',**arrays)
    save(out/'feature_info.json',info)
    print('Tracks',len(info),'with second rider region',sum(bool(v['second_views']) for v in info.values()))


if __name__=='__main__':
    cv2.setNumThreads(1)
    features(Path(sys.argv[1]))
