"""Read cached camera-1 detections and improved track IDs at 1/3 FPS. No YOLO calls.

Instrumentation wraps existing attribute functions, retaining their exact return values.
Raw values are captured from function locals before thresholds discard them.
"""
from collections import Counter, defaultdict
import argparse
import hashlib
import inspect
from itertools import islice
import json
from math import sqrt
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT)]
from trafficlens.ai import riders
from trafficlens.ai.models import ClipImageEmbedder
from trafficlens.pipeline import riders as temporal
from trafficlens.pipeline.aggregation import direction_of, motion_of

BASE=Path('/reports/tracking-camera1-20s')
OUT=Path('/reports/rider-after-tracking')
original={name:getattr(riders,name) for name in ['region','collect','classify','hsv_color']}
original_vote=temporal.vote
current={}
people_by_object={}
all_people=[]
track_votes=[]


def traced_call(function,args):
    captured={}
    previous=sys.gettrace()
    def trace(frame,event,arg):
        if frame.f_code is function.__code__:
            if event=='return':captured.update(frame.f_locals)
            return trace
        return None
    sys.settrace(trace)
    try: result=function(*args)
    finally:sys.settrace(previous)
    return result,captured


def observation(caller):
    person=caller['person'];key=id(person)
    if key not in people_by_object:
        d=caller['d'];index=int(caller['index'])
        entry=current['association'][index]
        entry.update(trackId=int(d['trackNo']),vehicleBox=list(map(float,d['bbox'])),
                     associationConfidence=float(person['association']),regions={},_person=person)
        people_by_object[key]=entry
    return people_by_object[key]


def region(image,p,others,head):
    caller=inspect.currentframe().f_back.f_locals
    obs=observation(caller);name='head' if head else 'shirt'
    (patch,quality),loc=traced_call(original['region'],(image,p,others,head))
    box=list(map(int,loc['box']));l,t,r,b=box
    reasons=[]
    if min(r-l,b-t)<10:reasons.append('region_dimension_below_10px')
    if min(p[0],p[1])<1 or p[2]>=image.shape[1]-1 or p[3]>=image.shape[0]-1:reasons.append('person_box_touches_frame_border')
    occlusion=max([riders.intersection(box,o)/riders.area(box) for o in others] or [0.])
    if occlusion>.28:reasons.append('other_person_overlap_above_0.28')
    if 'sharpness' in loc:
        if loc['sharpness']<24:reasons.append('laplacian_variance_below_24')
        if loc['gray'].std()<7:reasons.append('gray_std_below_7')
        if not 14<loc['gray'].mean()<244:reasons.append('gray_mean_outside_14_244')
    record=dict(box=box,size=[r-l,b-t],geometryAccepted=patch is not None,quality=float(quality),
        rejectReasons=reasons,otherPersonOverlap=float(occlusion),encoderUsed=False,
        sharpness=float(loc['sharpness']) if 'sharpness' in loc else None,
        grayStd=float(loc['gray'].std()) if 'gray' in loc else None,
        grayMean=float(loc['gray'].mean()) if 'gray' in loc else None,
        _patch=patch.copy() if patch is not None else None)
    assert (patch is None)==bool(reasons)
    obs['regions'][name]=record
    return patch,quality


collect_lines,collect_start=inspect.getsourcelines(original['collect'])
continues=[collect_start+i for i,s in enumerate(collect_lines) if s.strip()=='continue']
append_line=collect_start+next(i for i,s in enumerate(collect_lines) if s.strip().startswith('pending.append('))
assert len(continues)==6


def collect_logged(image,raw,detections,budget,pending):
    candidates=[dict(rate=current['rate'],sourceFrame=current['sourceFrame'],seconds=current['seconds'],
        rawPersonIndex=i,personBox=list(map(float,p)),personConfidence=float(conf),
        associationReason='not_processed_no_eligible_tracked_vehicle',trackId=None,regions={})
        for i,(cls,conf,p) in enumerate(raw) if cls=='person']
    eligible=[p for p in candidates if p['personConfidence']>=.3]
    for p in candidates:
        if p['personConfidence']<.3:p['associationReason']='person_confidence_below_0.3'
    current['association']=eligible
    all_people.extend(candidates)
    def trace(frame,event,arg):
        if frame.f_code is not original['collect'].__code__:return None
        if event!='line':return trace
        loc=frame.f_locals;line=frame.f_lineno
        if line in continues[:3]:
            i=int(loc['index']);entry=eligible[i]
            entry['associationReason']=['association_score_below_0.62','raw_to_track_iou_below_0.55','ambiguous_vehicle_match'][continues.index(line)]
            entry['vehicleCandidates']=[dict(score=float(score),rawVehicleIndex=int(j)) for score,j in loc.get('matches',[])]
        elif line==continues[3]:
            for index,score,p in loc['group']:
                eligible[index]['associationReason']='group_ambiguous_or_duplicate_people'
        elif line==continues[5]:
            obs=observation(loc);r=obs['regions'][loc['name']]
            r['rejectReasons'].append('region_budget_exhausted_5' if loc['n']>=5 else 'quality_not_15pct_better_after_3')
            r['previousRegionCount']=int(loc['n']);r['previousBestQuality']=float(loc['best'])
        elif line==append_line:
            obs=observation(loc);obs['associationReason']='accepted'
            obs['regions'][loc['name']]['encoderUsed']=True
        return trace
    sys.settrace(trace)
    try:original['collect'](image,raw,detections,budget,pending)
    finally:sys.settrace(None)
    # Geometrically associated people can have both regions rejected before encoding.
    for entry in eligible:
        if entry.get('_person') is not None:entry['associationReason']='accepted'


def classify(scores,names,threshold):
    caller=inspect.currentframe().f_back.f_locals
    obs=people_by_object[id(caller['person'])];reg=obs['regions'][caller['name']]
    result,loc=traced_call(original['classify'],(scores,names,threshold))
    labels=list(names)
    if threshold==.72:labels=['helmet','no_helmet','cloth_cap_or_hood','blurred_or_obstructed_head']
    best,second=int(loc['best']),int(loc['second']);p=loc['p']
    reasons=[]
    if p[best]<threshold:reasons.append('top_probability_below_threshold')
    if p[best]-p[second]<.18:reasons.append('top_two_margin_below_0.18')
    if names[best] is None:reasons.append(labels[best])
    reg['allPromptCosines']=caller['scores'].tolist()
    reg['helmetStatus' if threshold==.72 else 'colorClip']=dict(labels=labels,cosines=scores.tolist(),
        probabilities=p.tolist(),top=labels[best],topProbability=float(p[best]),margin=float(p[best]-p[second]),
        threshold=threshold,result=result[0],rejectReasons=reasons)
    return result


def hsv_color(image):
    caller=inspect.currentframe().f_back.f_locals
    obs=people_by_object[id(caller['person'])];reg=obs['regions'][caller['name']]
    result,loc=traced_call(original['hsv_color'],(image,))
    reasons=[]
    if 'shares' not in loc:reasons.append('hsv_region_dimension_below_8px')
    else:
        best,second=int(loc['best']),int(loc['second'])
        if loc['shares'][best]<.4:reasons.append('hsv_share_below_0.4')
        if loc['shares'][best]-loc['shares'][second]<.15:reasons.append('hsv_margin_below_0.15')
    reg['hsv']=dict(labels=list(riders.PALETTE),shares=loc['shares'].tolist() if 'shares' in loc else None,
        result=result[0],confidence=float(result[1]),rejectReasons=reasons,
        unclassifiedPixelFraction=float((loc['buckets']<0).mean()) if 'buckets' in loc else None,
        inputSize=[image.shape[1],image.shape[0]],_patch=image.copy())
    return result


def vote(readings,minimum=2,consensus=.7):
    caller=inspect.currentframe().f_back
    result,loc=traced_call(original_vote,(readings,minimum,consensus))
    if caller.f_code is temporal.summarize.__code__:
        source=inspect.getframeinfo(caller).code_context
        method='hsv_fallback' if source and 'vote(hsv' in source[0] else 'combined'
        reasons=[]
        if not loc.get('weights'):reasons.append('no_accepted_observations')
        elif len(loc.get('support',[]))<minimum:reasons.append('support_below_minimum_2')
        elif loc.get('share',0)<consensus:reasons.append('conflicting_votes_below_consensus')
        track_votes.append(dict(attribute=caller.f_locals.get('key'),method=method,
            readings=[list(x) for x in readings],minimum=minimum,consensus=consensus,
            share=float(loc.get('share',0)),result=result[0],confidence=result[1],rejectReasons=reasons))
    return result


summary_lines,summary_start=inspect.getsourcelines(temporal.summarize)
unknown_lines=[summary_start+i for i,s in enumerate(summary_lines) if s.strip()=='return unknown']
unknown_reasons=['no_rider_views','fewer_than_2_valid_person_frames','count_support_below_60pct_or_larger_count_seen',
    'unstable_person_alignment_or_insufficient_time_support','association_strength_below_0.36']
assert len(unknown_lines)==len(unknown_reasons)


def summarize_logged(kind,views,direction,motion):
    outcome={'reason':None}
    def trace(frame,event,arg):
        if frame.f_code is temporal.summarize.__code__:
            if event=='line' and frame.f_lineno in unknown_lines:outcome['reason']=unknown_reasons[unknown_lines.index(frame.f_lineno)]
            return trace
        return None
    # vote() uses its own return-value probe. Count unknown branches occur before vote().
    sys.settrace(trace)
    try:result=temporal.summarize(kind,views,direction,motion)
    finally:sys.settrace(None)
    return result,outcome['reason']


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.output
    OUT.mkdir(exist_ok=False)
    cache=json.loads((BASE/'detections.json').read_bytes())
    fingerprints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [ROOT/'trafficlens/ai/riders.py',ROOT/'trafficlens/pipeline/riders.py',ROOT/'trafficlens/ai/tracking_guard.py']}
    previous=json.loads((BASE/'comparison.json').read_bytes())
    assert previous['hashes']['/app/trafficlens/ai/tracking_guard.py']==fingerprints[str(ROOT/'trafficlens/ai/tracking_guard.py')]
    settings=cache['settings']
    embedder=ClipImageEmbedder(settings['image_embed_model'],settings['device'])
    prompts=embedder.embed_prompts(riders.PROMPTS)
    riders.region=region;riders.classify=classify;riders.hsv_color=hsv_color;temporal.vote=vote
    summaries={}
    for rate in [1,3]:
        start_people=len(all_people)
        tracks=json.loads((BASE/f'after-{rate}fps.json').read_bytes())['frames']
        source={f['sourceFrame']:f for f in cache['frames']}
        budget={};observed=defaultdict(list);history=defaultdict(dict)
        encoder=riders.RiderEncoder(embedder);encoder.prompts=prompts
        duration=cpu=0.;region_count=0
        for begin in range(0,len(tracks),settings['ai_batch_size']):
            pending=[];batch=[]
            for f in tracks[begin:begin+settings['ai_batch_size']]:
                c=source[f['sourceFrame']]
                image=cv2.imdecode(np.fromfile(BASE/'cache'/f"img{f['sourceFrame']:05d}.jpg",np.uint8),cv2.IMREAD_COLOR)
                det=[dict(trackNo=r['id'],cls={0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'}[r['cls']],
                    bbox=[round(x,1) for x in r['box']],conf=round(r['confidence'],4)) for r in f['detections']]
                current.clear();current.update(rate=rate,sourceFrame=f['sourceFrame'],seconds=f['seconds'])
                t,u=time.perf_counter(),time.process_time()
                collect_logged(image,c['yolo'],det,budget,pending)
                duration+=time.perf_counter()-t;cpu+=time.process_time()-u
                batch.append((c['offsetMs'],det))
            t,u=time.perf_counter(),time.process_time();encoder.describe(pending)
            duration+=time.perf_counter()-t;cpu+=time.process_time()-u;region_count+=len(pending)
            for person,name,patch,quality in pending:
                reg=people_by_object[id(person)]['regions'][name]
                reg['prediction']={k:v for k,v in person.items() if k.startswith(('shirt','helmet'))}
                if name=='head' and 'hsv' not in reg:
                    reg['colorNotEvaluatedReason']='no_helmet_color_not_applicable' if reg.get('helmetStatus',{}).get('result')=='no_helmet' else 'helmet_status_not_confirmed'
                clip=reg.get('colorClip',{}).get('result')
                hue=reg.get('hsv',{}).get('result')
                if clip and hue and clip!=hue:reg['rejectReasons'].append('clip_hsv_color_disagreement')
            for ms,det in batch:
                for d in det:
                    tid=d['trackNo'];observed[tid].append((ms,d['cls'],d['conf'],d['bbox']))
                    temporal.remember(history[tid],ms,d['cls'],d.get('riderView'))
        final=[];motorcycle_ids=[]
        for tid,rows in observed.items():
            votes=Counter()
            for _,kind,conf,_ in rows:votes[kind]+=conf
            kind=votes.most_common(1)[0][0]
            if kind=='motorcycle':motorcycle_ids.append(tid)
            if kind!='motorcycle' or len(rows)<settings['track_min_frames']:continue
            path=[[ms,(b[0]+b[2])/1920,(b[1]+b[3])/1080] for ms,_,_,b in rows]
            movement=[(ms,(b[0]+b[2])/2,(b[1]+b[3])/2,sqrt(max(1,b[2]-b[0])*max(1,b[3]-b[1]))) for ms,_,_,b in rows]
            direction=direction_of(path)
            motion=motion_of(movement,settings['motion_still_speed'],settings['motion_min_stop_seconds'])[0]
            track_votes.clear();t,u=time.perf_counter(),time.process_time()
            attrs,reason=summarize_logged(kind,history[tid],direction,motion)
            duration+=time.perf_counter()-t;cpu+=time.process_time()-u
            final.append(dict(id=tid,frames=len(rows),direction=direction,motion=motion,attributes=attrs,
                              unknownReason=reason,votes=list(track_votes)))
        people=[p for t in final for p in t['attributes']['people']]
        summary=dict(sampleFPS=rate,frames=len(tracks),motorcycleTracks=len(final),
            motorcyclePublicIdsAllLengths=len(motorcycle_ids),
            countKnownTracks=sum(t['attributes'].get('count') is not None for t in final),
            driverKnownTracks=sum(any(p['role']=='driver' for p in t['attributes']['people']) for t in final),
            linkedPeople=len(people),shirtKnownPeople=sum(bool(p.get('shirtColor')) for p in people),
            helmetStatusKnownPeople=sum(p.get('helmetStatus') in ('helmet','no_helmet') for p in people),
            helmetColorKnownPeople=sum(p.get('helmetStatus')=='helmet' and bool(p.get('helmetColor')) for p in people),
            attributeSeconds=duration,attributeCPUSeconds=cpu,encodedRegions=region_count,
            rawPersonObservations=len(all_people)-start_people)
        summaries[str(rate)]=summary
        (OUT/f'tracks-{rate}fps.json').write_text(json.dumps(final,indent=2,allow_nan=False))
        print(json.dumps(summary),flush=True)
    # Write images and detailed diagnostics after timing the actual attribute calls.
    for i,obs in enumerate(all_people):
        obs.pop('_person',None);obs['observationId']=i
        for name,reg in obs['regions'].items():
            patch=reg.pop('_patch',None)
            if patch is not None:
                path=f"roi-{i}-{name}.png";cv2.imwrite(str(OUT/path),patch);reg['regionImage']=path
            hsv=reg.get('hsv')
            if hsv:
                patch=hsv.pop('_patch');path=f'roi-{i}-{name}-hsv.png'
                cv2.imwrite(str(OUT/path),patch);hsv['regionImage']=path
    assert all(fingerprints[str(p)]==hashlib.sha256(p.read_bytes()).hexdigest() for p in map(Path,fingerprints))
    meta=dict(scope='camera 1 only, 0 <= t < 20 seconds, cached 1/3 FPS detections and improved tracking IDs',
        counts='Motorcycle tracks with at least track_min_frames observations, confidence-weighted class voting. No embedding filter or cross-camera grouping.',
        timing='collect + CLIP region encoding + temporal summary, including diagnostic wrapper overhead. Excludes model/prompt load, image IO and saving diagnostics.',
        prompts=riders.PROMPTS,hashes=fingerprints,summaries=summaries)
    (OUT/'observations.json').write_text(json.dumps(all_people,indent=2,allow_nan=False))
    (OUT/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False))


if __name__=='__main__':main()
