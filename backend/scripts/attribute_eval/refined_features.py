"""Extract rider colours from pose regions with spatial ownership and occlusion masks."""
from collections import defaultdict
from pathlib import Path
import sys
import cv2
import numpy as np
from train_reviewed import ROOT, MOTOS, data, save
from reviewed_features import clip,appearance


def intersect(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def area(a):
    return max(1,(a[2]-a[0])*(a[3]-a[1]))


def head(person):
    x,y,r,b=person['box']
    points=np.array(person['points'])
    face=points[:5][points[:5,2]>.35,:2]
    w,h=r-x,b-y
    if len(face)>=2:
        cx=np.median(face[:,0])
        cy=np.median(face[:,1])
        eyespan=max(np.ptp(face[:,0]),.15*w)
        radius=np.clip(eyespan*.85,.15*w,.38*w)
        return [cx-radius,cy-radius*1.15,cx+radius,cy+radius*.75]
    return [x+.15*w,y,r-.15*w,y+.19*h]


def chest(person):
    x,y,r,b=person['box']
    p=np.array(person['points'])
    w,h=r-x,b-y
    shoulders=p[[5,6]]
    if min(shoulders[:,2])>.3:
        top=shoulders[:,:2].mean(0)
        sw=np.linalg.norm(shoulders[0,:2]-shoulders[1,:2])
        width=np.clip(sw*.85,w*.28,w*.85)
        hips=p[[11,12]]
        if min(hips[:,2])>.3:
            bottom=hips[:,:2].mean(0)
            length=np.clip((bottom[1]-top[1])*.76,h*.12,h*.35)
        else:
            length=h*.23
        return [top[0]-width*.48,top[1],top[0]+width*.48,top[1]+length]
    return [x+.22*w,y+.22*h,r-.22*w,y+.46*h]


def attach(p,bike):
    x,y,r,b=bike
    l,t,q,z=p['box']
    w,h=r-x,b-y
    pts=np.array(p['points'])
    hips=pts[[11,12]]
    hip=(hips[:,:2].mean(0) if min(hips[:,2])>.25 else np.array([(l+q)/2,t+.65*(z-t)]))
    cx=(hip[0]-x)/w
    hy=(hip[1]-y)/h
    face=head(p)
    if (not -.12<cx<1.12 or not -.7<hy<.9 or t>y+.25*h or
        z>b+.25*h or z-t<.42*h or t<y-1.8*h or face[1]>y+.18*h):
        return 0.
    return p['confidence']*max(0,1-.65*abs(cx-.5))*max(.1,1-.45*abs(hy-.1))


def select(people,box,neighbors):
    ranked=[]
    rejected=defaultdict(int)
    for p in people:
        sc=attach(p,box)
        if sc<.16:
            rejected['weak_geometry']+=1
            continue
        other=max([attach(p,b) for b in neighbors if b!=box]+[0.])
        if other>sc*1.08:
            rejected['other_vehicle']+=1
            continue
        ranked.append((sc,p))
    keep=[]
    for sc,p in sorted(ranked,key=lambda x:-x[0]):
        boxp=p['box']
        duplicate=False
        for _,q in keep:
            boxq=q['box']
            contain=intersect(boxp,boxq)/min(area(boxp),area(boxq))
            ha,hb=head(p),head(q)
            overlap=intersect(ha,hb)/min(area(ha),area(hb))
            if contain>.77 and overlap>.25:
                duplicate=True
        if duplicate:
            rejected['duplicate']+=1
        else:
            keep.append((sc,p))
    return keep[:3],dict(rejected)


def descriptor(im,region,exclude=(),kind='shirt'):
    x,y,r,b=np.rint(region).astype(int)
    h,w=im.shape[:2]
    x,y,r,b=max(0,x),max(0,y),min(w,r),min(h,b)
    if r-x<2 or b-y<2:
        return None
    patch=im[y:b,x:r]
    mask=np.zeros(patch.shape[:2],np.uint8)
    cv2.ellipse(mask,((r-x)//2,(b-y)//2),(max(1,(r-x)//2),max(1,(b-y)//2)),0,0,360,1,-1)
    for p in exclude:
        l,t,q,z=np.rint(p).astype(int)
        mask[max(0,t-y):max(0,z-y),max(0,l-x):max(0,q-x)]=0
    if mask.sum()<4:return None
    patch=cv2.resize(patch,(32,32),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(mask,(32,32),interpolation=cv2.INTER_NEAREST)>0
    if mask.sum()<4:return None
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    lab=cv2.cvtColor(patch,cv2.COLOR_BGR2LAB)
    hh,ss,vv=np.moveaxis(hsv,-1,0)
    chrom=(ss>60)&(vv>55)&mask
    lum=(ss<50)&mask
    features=[]
    for weight in [mask.astype(float),mask*(.25+ss/255.)]:
        total=max(1.e-6,weight.sum())
        for channel,bins,maximum in [(hh,18,180),(ss,8,256),(vv,8,256),
                                   (lab[:,:,1],8,256),(lab[:,:,2],8,256)]:
            features.extend(np.histogram(channel,bins=bins,range=(0,maximum),weights=weight)[0]/total)
    for selector in [mask,chrom if chrom.sum()>8 else mask,lum if lum.sum()>8 else mask]:
        values=np.column_stack([lab[selector],ss[selector],vv[selector]])
        features.extend(np.percentile(values,[10,35,50,70,90],axis=0).ravel()/255)
    features.extend([chrom.sum()/mask.sum(),lum.sum()/mask.sum(),np.mean(vv[mask]<65)])
    return np.asarray(features)


def vehicle(im,box,people,kind):
    x,y,r,b=box
    w,h=r-x,b-y
    windows=[[x,y,r,b],[x+.1*w,y+.18*h,r-.1*w,y+.79*h],
             [x+.08*w,y+.44*h,r-.08*w,y+.85*h]]
    result=[]
    for window in windows:
        a=descriptor(im,window,[p['box'] for _,p in people] if kind in MOTOS else [],'body')
        if a is None:a=descriptor(im,window)
        result.append(a)
    return np.hstack(result)


def run(out):
    views=data(out/'views.json')
    pose={(r['sid'],r['frame']):r for r in data(out/'pose.json')}
    paths=defaultdict(list)
    for sid,frames in views.items():
        dx=(frames[-1]['box'][0]+frames[-1]['box'][2]-frames[0]['box'][0]-frames[0]['box'][2])/2
        for row in frames:
            paths[row['path']].append((row,dx))
    sums=defaultdict(lambda:defaultdict(list))
    quality=defaultdict(lambda:defaultdict(list))
    evidence=[]
    counts=defaultdict(int)
    for idx,(path,rows) in enumerate(paths.items()):
        im=cv2.imdecode(np.fromfile(ROOT/path,np.uint8),1)
        neighbors=[r['box'] for r,_ in rows if r['kind'] in MOTOS]
        for row,dx in rows:
            sid=row['sid']
            x,y,r,b=row['box']
            w,h=r-x,b-y
            selected,reasons=select(pose[sid,row['frame']]['people'],row['box'],neighbors) if row['kind'] in MOTOS else ([],{})
            for k,v in reasons.items():counts[k]+=v
            sums[sid]['color'].append(vehicle(im,row['box'],selected,row['kind']))
            if row['kind'] not in MOTOS:continue
            # Use detected riders only. Missing keypoints cannot certify a single rider.
            pairs=selected[:2]
            if abs(dx)>.42*w:
                pairs.sort(key=lambda v:(v[1]['box'][0]+v[1]['box'][2])*dx,reverse=True)
            else:
                pairs.sort(key=lambda v:v[1]['box'][3],reverse=True)
            crops=[]
            for slot,(conf,p) in enumerate(pairs):
                for key,rect in [('shirt_color',chest(p)),('helmet_color',head(p))]:
                    # Exclude other detected heads from a rider's torso and helmet.
                    exclude=[head(other) for _,other in selected if other is not p]
                    arr=descriptor(im,rect,exclude,key)
                    if arr is None:continue
                    field=key+('_2' if slot else '')
                    sums[sid][field].append(arr)
                    quality[sid][field].append(conf*np.sqrt(max(1,area(rect))))
                    crops.append(dict(field=field,rect=rect,score=conf))
            conf=[sc for sc,_ in selected]+[0,0,0]
            geom=[w/h,float(len(selected)),conf[0],conf[1],conf[2],
                  float(conf[1]>.25),float(conf[1]>.45),float(conf[1]>.65)]
            for sc,p in selected[:2]:
                l,t,q,z=p['box']
                geom.extend([(q-l)/w,(z-t)/h,((l+q)/2-x)/w,(y-t)/h])
            geom.extend([0]*(16-len(geom)))
            if len(selected)>=2:
                ha,hb=[head(p) for _,p in selected[:2]]
                geom.extend([abs((ha[0]+ha[2]-hb[0]-hb[2])/2)/w,
                             abs((ha[1]+ha[3]-hb[1]-hb[3])/2)/h,
                             intersect(ha,hb)/min(area(ha),area(hb))])
            else:geom.extend([0,0,0])
            sums[sid]['riders'].append(np.asarray(geom))
            evidence.append(dict(sid=sid,frame=row['frame'],path=path,box=row['box'],
                                 selected=[dict(score=sc,**p) for sc,p in pairs],
                                 regions=crops,rejections=reasons))
        if idx%500==0:print('Refined features',idx,len(paths),flush=True)
    arrays={}
    for sid,group in sums.items():
        for key,seq in group.items():
            if key=='riders':
                array=np.hstack([np.mean(seq,axis=0),np.percentile(seq,75,axis=0),np.max(seq,axis=0)])
            elif key=='color':array=np.median(seq,axis=0)
            else:
                order=np.argsort(quality[sid][key])[::-1][:3]
                seq=np.asarray(seq)[order]
                array=np.median(seq,axis=0)
            arrays[sid+'_'+key]=array.astype('float32')
    np.savez_compressed(out/'features.npz',**arrays)
    save(out/'regions.json',evidence)
    save(out/'region_summary.json',dict(tracks=len(sums),rejections=counts,
        driver_regions=sum(sid+'_shirt_color' in arrays for sid in sums),
        passenger_regions=sum(sid+'_shirt_color_2' in arrays for sid in sums)))


if __name__=='__main__':
    cv2.setNumThreads(1)
    run(Path(sys.argv[1]))
