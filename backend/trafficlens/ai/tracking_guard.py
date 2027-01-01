"""Pixel and motion checks on public track identity, independent of attribute recognition."""
from collections import Counter
from math import hypot, log

import cv2
import numpy as np


def overlap(a, b):
    shared=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return shared/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-shared)


def profile(image, box):
    if image is None:
        return None
    x,y,r,b=map(float,box)
    dx,dy=.1*(r-x),.1*(b-y)
    crop=image[max(0,int(y+dy)):min(image.shape[0],int(b-dy)+1),
               max(0,int(x+dx)):min(image.shape[1],int(r-dx)+1)]
    if not crop.size or min(crop.shape[:2])<4:
        return None
    if max(crop.shape[:2])>64:
        scale=64/max(crop.shape[:2])
        crop=cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)
    colored=(s>=55)&(v>=45)
    def hist(indices,n):
        result=np.bincount(indices.ravel(),minlength=n).astype(float)
        return result/max(1.,result.sum())
    chroma=hist((h[colored].astype(int)//10)*4+np.minimum(s[colored]//64,3),72)
    neutral=hist(np.minimum(v[~colored]//16,15),16)
    # Hue is undefined for neutral pixels. Give those pixels separate value bins.
    bins=np.where(colored,h.astype(int)//10,18+np.minimum(v//32,7))
    spatial=np.concatenate([hist(part,26)/4 for row in np.array_split(bins,2) for part in np.array_split(row,2,axis=1)])
    gray=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(16,24),interpolation=cv2.INTER_AREA).astype(float)
    texture=None
    if gray.std()>=8:
        texture=(gray-gray.mean()).ravel()
        texture/=max(1.,float(np.linalg.norm(texture)))
    return dict(chroma=chroma,neutral=neutral,spatial=spatial,texture=texture,coverage=float(colored.mean()),pixels=int(bins.size))


def compare(a,b):
    if a is None or b is None:
        return None
    def bc(key): return float(np.sqrt(a[key]*b[key]).sum())
    chroma,neutral,spatial=bc('chroma'),bc('neutral'),bc('spatial')
    colored=min(a['coverage'],b['coverage'])>=.05
    mass=min(a['coverage'],b['coverage'])/max(.001,a['coverage'],b['coverage'])
    color_score=.60*chroma+.20*mass+.20*spatial if colored else .55*neutral+.45*spatial
    structure=None
    if a.get('texture') is not None and b.get('texture') is not None:
        structure=float(np.clip((1+np.dot(a['texture'],b['texture']))/2,0,1))
    score=color_score if structure is None else .5*color_score+.5*structure
    return dict(score=score,colorScore=color_score,structure=structure,chroma=chroma,neutral=neutral,spatial=spatial,coverageRatio=mass,
                reliable=min(a['pixels'],b['pixels'])>=64,usesChroma=colored)


def center(box): return np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])
def diagonal(box): return hypot(box[2]-box[0],box[3]-box[1])
def group(cls): return 'two' if cls in (1,3) else 'four' if cls in (2,5,7) else cls


def crossed_stopped_bike(record, box, appearance, second):
    """A passing bike can expand a parked bike's box before taking its ID."""
    h = record['history']
    if len(h) < 4 or second is None or h[0]['t'] is None or second-h[0]['t'] > 1.5:
        return False
    anchor = h[1]['box']
    scale = max(1., diagonal(anchor))
    if (np.linalg.norm(center(h[2]['box'])-center(anchor)) > .16*scale
            or overlap(h[0]['box'],anchor) < .27):
        return False
    if overlap(anchor,box) > .22 or np.linalg.norm(center(box)-center(anchor)) < .55*scale:
        return False
    middle = h[-1]['box']
    expanded = diagonal(middle) > 1.35*scale and overlap(anchor,middle) > .2
    changed = compare(h[0]['profile'],appearance)
    return bool(expanded and changed and changed['reliable'] and changed['score'] < .8)


def short_occlusion(record, box, f):
    """Reconnect short gaps only along a stable, independently observed path."""
    app = f['appearance']
    h = record['history']
    if not (app and app['reliable'] and f['missing'] and .22 <= f['gap'] <= .85
            and len(h) >= 2 and f['hasVelocity'] and not f['nearBorder']
            and .55 < f['areaRatio'] < 1.85 and f['shapeChange'] < .55
            and .65 <= f['travel'] < 2.8 and f['motionError'] <= .36
            and app['score'] >= .65 and app['colorScore'] >= .82 and app['spatial'] >= .8):
        return False
    step = center(h[-1]['box']) - center(h[-2]['box'])
    jump = center(box) - center(h[-1]['box'])
    return float(step @ jump) > .93 * np.linalg.norm(step) * np.linalg.norm(jump)


class IdentityGuard:
    """Bounded event-time history. A split starts a fresh identity and motion history."""
    def __init__(self,similarity=.8,timeout=3.,fps=2.,start=0):
        self.similarity,self.timeout,self.step=similarity,timeout,1/max(1.,fps)
        self.next=start
        self.records={}
        self.events=[]

    def competing_path(self, current, cls, box, appearance, second, dimensions, present):
        for key, other in self.records.items():
            if key == current or key in present or other['history'][-1]['cls'] != cls:
                continue
            t = other['history'][-1]['t']
            if t is None or not 0 < second-t <= .85:
                continue
            f = self.features(other,box,appearance,second,dimensions)
            if (f['hasVelocity'] and f['motionError'] < .42 and f['appearance']
                    and f['appearance']['score'] >= .63 and .5 < f['areaRatio'] < 2):
                return True
        return False

    def features(self,record,box,appearance,second,dimensions):
        history=record['history']; last=history[-1]
        gap=second-last['t'] if second is not None and last['t'] is not None else self.step
        # Timestamp-less and duplicate-time clients have no usable velocity evidence.
        temporal=second is not None and last['t'] is not None and gap>0
        gap=max(gap,self.step) if temporal else self.step
        old=last['box']; scale=max(1.,(diagonal(old)+diagonal(box))/2)
        velocities=[(center(b['box'])-center(a['box']))/(b['t']-a['t'])
                    for a,b in zip(history,history[1:]) if a['t'] is not None and b['t'] is not None and b['t']>a['t']]
        velocity=np.median(velocities[-3:],axis=0) if velocities else np.zeros(2)
        predicted=center(old)+velocity*gap
        error=float(np.linalg.norm(center(box)-predicted))/scale
        travel=float(np.linalg.norm(center(box)-center(old)))/scale
        area=lambda q:max(1.,(q[2]-q[0])*(q[3]-q[1]))
        ratio=area(box)/area(old)
        shape=abs(log(max(.01,(box[2]-box[0])/max(1,box[3]-box[1]))/
                      max(.01,(old[2]-old[0])/max(1,old[3]-old[1]))))
        missing=temporal and gap>1.5*self.step
        exited=False
        near=False
        if dimensions:
            w,h=dimensions
            near=bool(old[0]<.5*(old[2]-old[0]) or old[2]>w-.5*(old[2]-old[0]) or old[1]<.5*(old[3]-old[1]) or old[3]>h-.5*(old[3]-old[1]))
        if dimensions and velocities and missing:
            w,h=dimensions
            shift=velocity*gap
            exited=bool(near and (old[2]+shift[0]<0 or old[0]+shift[0]>w or old[3]+shift[1]<0 or old[1]+shift[1]>h))
        clipped=bool(dimensions and (box[0]<1 or box[1]<1 or box[2]>dimensions[0]-1 or box[3]>dimensions[1]-1))
        return dict(gap=gap,temporal=temporal,missing=missing,nearBorder=near,currentClipped=clipped,exitPredicted=exited,
                    iou=overlap(old,box),travel=travel,motionError=error,hasVelocity=bool(velocities),
                    areaRatio=ratio,shapeChange=shape,appearance=compare(last['profile'],appearance))

    def assign(self,inner,box,cls,confidence,appearance,second,dimensions,present):
        self.records={i:r for i,r in self.records.items() if second is None or r['history'][-1]['t'] is None
                      or second-r['history'][-1]['t']<self.timeout}
        previous=self.records.get(inner)
        features=self.features(previous,box,appearance,second,dimensions) if previous else None
        reason=None
        if previous:
            votes=Counter()
            for o in previous['history']:
                if o['cls'] is not None and o['confidence']>=.6: votes[group(o['cls'])]+=o['confidence']
            stable=votes.most_common(1)[0][0] if votes else None
            if confidence>=.7 and stable is not None and cls is not None and stable!=group(cls):
                reason='confident_class_change'
            elif features['exitPredicted']:
                reason='predicted_exit_after_gap'
            elif group(cls)=='two' and crossed_stopped_bike(previous,box,appearance,second):
                reason='passing_stopped_bike'
            else:
                f=features; app=f['appearance']
                bad=bool(app and app['reliable'] and app['score']<self.similarity)
                severe=bool(app and app['reliable'] and app['score']<.55)
                size_bad=not .45<=f['areaRatio']<=2.2 or f['shapeChange']>.65
                motion_bad=f['hasVelocity'] and f['motionError']>1.0
                displaced=f['iou']<.3 and f['travel']>.35
                # Require independent evidence. An exposure change on a stationary box is safe.
                spatial_change=severe and app['spatial']<.65 and f['travel']>.2
                # A clipped view changes the pixel distribution. Require stronger evidence to split it.
                clipped_view=f['currentClipped'] and f['areaRatio']<.85 and not severe and not motion_bad
                # At short intervals a detector can alternate body/occluded boxes. Pixel layout
                # then changes while colour and motion continue to support the same vehicle.
                short_continuity=bool(app and f['temporal'] and f['gap']<=.5 and not f['missing']
                    and .15<=f['areaRatio']<=6.7 and not severe
                    and ((f['hasVelocity'] and f['motionError']<=1 and f['travel']<=2.5 and app['colorScore']>=.7) or
                         (f['motionError']<.8 and f['travel']<.8 and app['colorScore']>=.85 and .3<=f['areaRatio']<=3.3)))
                # At a low sample rate, normal travel can remove all box overlap.
                # Use the observed velocity as independent continuity evidence;
                # displacement alone must not turn modest crop changes into an ID split.
                # Missing frames, severe appearance changes, class conflicts and exits
                # still pass through the normal checks.
                motion_continuity=bool(app and f['temporal'] and not f['missing']
                    and f['gap']<=max(.5,1.25*self.step) and f['hasVelocity']
                    and f['motionError']<=.75 and f['travel']<=2.5
                    and .25<=f['areaRatio']<=4.5 and f['shapeChange']<=1.
                    and not severe and (app['colorScore']>=.7 or
                        (app.get('structure') is not None and app['structure']>=.85 and app['colorScore']>=.6)))
                # Four-wheel detections can switch between cab and full body.
                # A coherent short-step trajectory plus matching chroma, neutral
                # tones and spatial colour layout can outweigh texture changes.
                crop_continuity=bool(app and group(cls)=='four' and f['temporal']
                    and f['gap']<=.5 and not f['missing'] and f['hasVelocity']
                    and f['motionError']<=.4 and f['travel']<=.8
                    and .3<=f['areaRatio']<=3.3 and f['shapeChange']<=.7
                    and not severe and app.get('usesChroma',False)
                    and app['chroma']>=.8 and app['neutral']>=.9 and app['spatial']>=.7)
                recovered = (cls == previous['history'][-1]['cls'] and group(cls)=='two'
                             and short_occlusion(previous,box,f)
                             and not self.competing_path(inner,cls,box,appearance,second,dimensions,present))
                if bad and not recovered and not clipped_view and not short_continuity and not motion_continuity and not crop_continuity and (displaced or size_bad or motion_bad or spatial_change) and (severe or f['travel']>.2):
                    reason='appearance_and_geometry'
                elif motion_bad and (f['missing'] or size_bad) and f['travel']>.5:
                    reason='motion_and_gap_or_shape'
                elif motion_bad and f['nearBorder'] and f['travel']>.35:
                    reason='motion_reversal_at_border'
        action='keep'; joined=None
        if reason != 'passing_stopped_bike' and (previous is None or reason is not None or features['missing'] or features['nearBorder']):
            candidates=[]
            for other,record in self.records.items():
                if other in present or cls!=record['history'][-1]['cls']: continue
                f=self.features(record,box,appearance,second,dimensions); app=f['appearance']
                bridge = (previous is None and group(cls)=='two' and confidence >= .3
                          and short_occlusion(record,box,f)
                          and not self.competing_path(other,cls,box,appearance,second,dimensions,present))
                appearance_ok=bool(app and app['reliable'] and (app['score']>=.93 or
                    (app['score']>=.85 and f['hasVelocity'] and f['motionError']<.4))) or bridge
                if (not f['temporal'] or f['gap']>=self.timeout or f['exitPredicted'] or
                    not .45<=f['areaRatio']<=2.2 or f['motionError']>1.5 or f['travel']>3 or
                    (f['motionError']>.65 and f['travel']>1.5) or not appearance_ok): continue
                candidates.append((.65*app['score']+.35*max(0,1-f['motionError']/1.5),other,f,bridge))
            candidates.sort(key=lambda x:x[0],reverse=True)
            margin = .08 if any(c[3] for c in candidates) else .03
            if candidates and (len(candidates)==1 or candidates[0][0]-candidates[1][0]>=margin):
                score,source,candidate_features,bridge=candidates[0]
                own_app=features['appearance'] if features else None
                own_score=(.65*own_app['score']+.35*max(0,1-features['motionError']/1.5)) if own_app else 0.
                better=previous is None or reason is not None or (candidate_features['motionError']+.25<features['motionError'] and score>own_score+.05)
                if better:
                    joined=source;features=candidate_features
                    previous=self.records.pop(joined);action='join';reason='unambiguous_motion_and_appearance'
        if previous is None or (reason and action!='join'):
            action='new' if previous is None else 'split'
            previous=dict(public=self.next,history=[])
            self.next+=1
        previous['history'].append(dict(t=second,box=np.array(box,dtype=float),cls=cls,confidence=confidence,profile=appearance))
        del previous['history'][:-4]
        self.records[inner]=previous
        self.events.append(dict(inner=inner,public=previous['public'],action=action,
            reason=reason or ('first_observation_or_timeout' if action=='new' else 'consistent'),
            joinedFrom=joined,features=features))
        return previous['public']
