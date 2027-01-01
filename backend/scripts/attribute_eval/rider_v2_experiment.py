"""Camera 1, 20s, 3 FPS only. Frozen detections and track IDs, before/after attributes."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
import inspect
import json
from math import sqrt
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from trafficlens.ai import riders as after
from trafficlens.ai.models import ClipImageEmbedder
from trafficlens.pipeline import riders as after_temporal
from trafficlens.pipeline.aggregation import direction_of,motion_of

BASE=Path('/reports/tracking-camera1-20s')
OUT=Path('/reports/rider-v2-camera1-3fps')
SOURCE=Path('/source')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def main():
    before=load('trafficlens.ai.riders_before',OUT/'before_ai_riders.py')
    before_temporal=load('trafficlens.pipeline.riders_before',OUT/'before_temporal_riders.py')
    tracked=json.loads((BASE/'after-3fps.json').read_bytes())['frames']
    cache=json.loads((BASE/'detections.json').read_bytes());cached={f['sourceFrame']:f for f in cache['frames']}
    frozen=json.loads((BASE/'comparison.json').read_bytes())
    guard=ROOT/'trafficlens/ai/tracking_guard.py'
    assert hashlib.sha256(guard.read_bytes()).hexdigest()==frozen['hashes']['/app/trafficlens/ai/tracking_guard.py']
    assert len(tracked)==60 and all(0<=f['seconds']<20 for f in tracked)
    images={};native={};OUT.joinpath('native').mkdir(exist_ok=True)
    for f in tracked:
        fid=f['sourceFrame'];path=SOURCE/f'img{fid:05d}.jpg'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==cached[fid]['sourceHash']
        images[fid]=cv2.imdecode(np.fromfile(BASE/'cache'/f'img{fid:05d}.jpg',np.uint8),cv2.IMREAD_COLOR)
        original=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        jpeg=cv2.imencode('.jpg',original,[cv2.IMWRITE_JPEG_QUALITY,cache['settings']['frame_jpeg_quality']])[1]
        native[fid]=cv2.imdecode(jpeg,cv2.IMREAD_COLOR)
        (OUT/'native'/f'img{fid:05d}.jpg').write_bytes(jpeg.tobytes())
    embedder=ClipImageEmbedder(cache['settings']['image_embed_model'],cache['settings']['device'])
    all_summaries={}
    for label,module,temporal in [('before',before,before_temporal),('after',after,after_temporal)]:
        observations=[];by_key={};context={};region_original=module.region
        def region(image,p,others,head):
            caller=inspect.currentframe().f_back.f_locals
            person=caller['person'];name='head' if head else 'shirt';d=caller['d']
            key=f"{context['sourceFrame']}:{d['trackNo']}:{caller['index']}"
            person['_auditKey']=key
            if key not in by_key:
                obs=dict(key=key,sourceFrame=context['sourceFrame'],seconds=context['seconds'],trackId=int(d['trackNo']),
                    personBox=list(map(float,p)),vehicleBox=list(map(float,d['bbox'])),regions={},person=person)
                by_key[key]=obs;observations.append(obs)
            if label=='before':
                x,y,r,b=p;w,h=r-x,b-y
                a,t,c,z=(.21,0.,.79,.26) if head else (.2,.29,.8,.56)
                box=[round(x+w*a),round(y+h*t),round(x+w*c),round(y+h*z)]
            else:box=list(module.region_box(p,head))
            result=region_original(image,p,others,head)
            by_key[key]['regions'][name]=dict(box=box,size=[box[2]-box[0],box[3]-box[1]],
                geometryAccepted=result[0] is not None,quality=float(result[1]),encoded=False)
            return result
        module.region=region
        if label=='before':
            classify_original=module.classify;hsv_original=module.hsv_color
            def classify(scores,names,threshold):
                caller=inspect.currentframe().f_back.f_locals
                result=classify_original(scores,names,threshold)
                reg=by_key[caller['person']['_auditKey']]['regions'][caller['name']]
                p=np.exp((scores-scores.max())*100.);p/=p.sum()
                reg['presence' if threshold==.72 else 'colorClip']=dict(value=result[0],confidence=result[1],scores=scores.tolist(),probabilities=p.tolist())
                return result
            def hsv(image):
                caller=inspect.currentframe().f_back.f_locals
                result=hsv_original(image);detail=after.hsv_details(image)
                assert detail['color']==result[0] and detail['confidence']==result[1]
                by_key[caller['person']['_auditKey']]['regions'][caller['name']]['colorHSV']=detail
                return result
            module.classify=classify;module.hsv_color=hsv
        encoder=module.RiderEncoder(embedder,**(dict(retain_diagnostics=True) if label=='after' else {}))
        encoder.prompts=embedder.embed_prompts(module.PROMPTS)
        history=defaultdict(dict);seen=defaultdict(list);budget={};wall=cpu=0.;encoded=0
        for begin in range(0,60,cache['settings']['ai_batch_size']):
            pending=[];batch=[]
            for f in tracked[begin:begin+cache['settings']['ai_batch_size']]:
                fid=f['sourceFrame'];c=cached[fid]
                det=[dict(trackNo=r['id'],cls={0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'}[r['cls']],
                    bbox=[round(x,1) for x in r['box']],conf=round(r['confidence'],4)) for r in f['detections']]
                context.update(sourceFrame=fid,seconds=f['seconds'])
                t,u=time.perf_counter(),time.process_time()
                if label=='before':module.collect(images[fid],c['yolo'],det,budget,pending)
                else:module.collect(images[fid],c['yolo'],det,budget,pending,source_image=native[fid])
                wall+=time.perf_counter()-t;cpu+=time.process_time()-u
                batch.append((c['offsetMs'],det))
            t,u=time.perf_counter(),time.process_time();encoder.describe(pending)
            wall+=time.perf_counter()-t;cpu+=time.process_time()-u
            if label=='before':chosen=pending
            else:
                selected={(id(d['person']),d['name']):d for d in encoder.last_diagnostics}
                chosen=[s for s in pending if (id(s[0]),s[1]) in selected]
            for person,name,patch,quality in chosen:
                obs=by_key[person['_auditKey']];reg=obs['regions'][name]
                reg['encoded']=True;reg['image']=f"{label}-{person['_auditKey'].replace(':','-')}-{name}.png"
                # Save after the timed calls, retaining exact pixels given to CLIP.
                cv2.imwrite(str(OUT/reg['image']),patch)
                if label=='after':
                    detail=selected[(id(person),name)]
                    reg['diagnostics']={k:v for k,v in detail.items() if k not in ('person','name')}
                encoded+=1
            for ms,det in batch:
                for d in det:
                    seen[d['trackNo']].append((ms,d['cls'],d['conf'],d['bbox']))
                    temporal.remember(history[d['trackNo']],ms,d['cls'],d.get('riderView'))
        tracks=[]
        for tid,rows in seen.items():
            counts=Counter()
            for _,kind,conf,_ in rows:counts[kind]+=conf
            if counts.most_common(1)[0][0]!='motorcycle' or len(rows)<cache['settings']['track_min_frames']:continue
            path=[[ms,(b[0]+b[2])/1920,(b[1]+b[3])/1080] for ms,_,_,b in rows]
            movement=[(ms,(b[0]+b[2])/2,(b[1]+b[3])/2,sqrt(max(1,b[2]-b[0])*max(1,b[3]-b[1]))) for ms,_,_,b in rows]
            direction=direction_of(path);s=cache['settings']
            motion=motion_of(movement,s['motion_still_speed'],s['motion_min_stop_seconds'])[0]
            t,u=time.perf_counter(),time.process_time();attrs=temporal.summarize('motorcycle',history[tid],direction,motion)
            wall+=time.perf_counter()-t;cpu+=time.process_time()-u
            tracks.append(dict(id=tid,frames=len(rows),direction=direction,motion=motion,attributes=attrs))
        people=[p for t in tracks for p in t['attributes']['people']]
        summary=dict(motorcycleTracks=len(tracks),countKnownTracks=sum(t['attributes'].get('count') is not None for t in tracks),
            tracksWithPeople=sum(bool(t['attributes']['people']) for t in tracks),
            driverKnownTracks=sum(any(p['role']=='driver' for p in t['attributes']['people']) for t in tracks),
            people=len(people),shirtKnownPeople=sum(bool(p.get('shirtColor')) for p in people),
            helmetStatusKnownPeople=sum(p['helmetStatus']!='unknown' for p in people),
            helmetColorKnownPeople=sum(bool(p.get('helmetColor')) for p in people),
            independentHSVShirt=sum(bool(p.get('methodVotes',{}).get('shirtColor',{}).get('hsv',{}).get('value')) and
                (p['methodVotes']['shirtColor']['hsv']['confidence'] or 0)>=.6 for p in people),
            independentCLIPShirt=sum(bool(p.get('methodVotes',{}).get('shirtColor',{}).get('clip',{}).get('value')) and
                (p['methodVotes']['shirtColor']['clip']['confidence'] or 0)>=.65 for p in people),
            encodedRegions=encoded,attributeSeconds=wall,attributeCPUSeconds=cpu)
        if label=='before':
            golden=json.loads(Path('/reports/rider-after-tracking/summary.json').read_bytes())['summaries']['3']
            for key in ['motorcycleTracks','countKnownTracks','driverKnownTracks','shirtKnownPeople','helmetStatusKnownPeople','helmetColorKnownPeople']:
                assert summary[key]==golden[key],(key,summary[key],golden[key])
        for obs in observations:
            if label=='after':
                for name,reg in obs['regions'].items():reg['selection']=obs['person']['regionEvidence'][name]
        (OUT/f'{label}-observations.json').write_text(json.dumps(observations,indent=2,allow_nan=False))
        (OUT/f'{label}-tracks.json').write_text(json.dumps(tracks,indent=2,allow_nan=False))
        all_summaries[label]=summary
        print(json.dumps(dict(variant=label,**summary)),flush=True)
        module.region=region_original
    assert hashlib.sha256(guard.read_bytes()).hexdigest()==frozen['hashes']['/app/trafficlens/ai/tracking_guard.py']
    (OUT/'comparison.json').write_text(json.dumps(dict(scope='camera1 only, 0 <= t < 20s, 3 FPS, 60 cached frames',
        nativeResolution=[1280,720],detectionResolution=[960,540],sourceJpegQuality=cache['settings']['frame_jpeg_quality'],
        note='Counts of predictions only. No independent ground truth accuracy evaluation. Timing excludes model/prompt load and image IO.',
        trackingHash=frozen['hashes']['/app/trafficlens/ai/tracking_guard.py'],summaries=all_summaries),indent=2))


if __name__=='__main__':main()
