"""Recheck temporal attribute voting from saved observations, with no model calls."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import sqrt
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from trafficlens.pipeline import riders
from trafficlens.pipeline.aggregation import direction_of,motion_of


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--tracking',type=Path,required=True);p.add_argument('--write',action='store_true');args=p.parse_args()
    out=args.directory
    obs=json.loads((out/'after-observations.json').read_bytes());old=json.loads((out/'after-tracks.json').read_bytes())
    frames=json.loads((args.tracking/'after-3fps.json').read_bytes())['frames']
    cache=json.loads((args.tracking/'detections.json').read_bytes());source={f['sourceFrame']:f for f in cache['frames']}
    settings=cache['settings'];by_frame=defaultdict(list);history=defaultdict(dict);seen=defaultdict(list)
    for o in obs:by_frame[o['sourceFrame'],o['trackId']].append(o['person'])
    start=time.perf_counter()
    for f in frames:
        ms=source[f['sourceFrame']]['offsetMs']
        for d in f['detections']:
            tid=d['id'];kind={0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'}[d['cls']]
            box=[round(x,1) for x in d['box']];seen[tid].append((ms,kind,round(d['confidence'],4),box))
            if kind in ('motorcycle','bicycle'):
                riders.remember(history[tid],ms,kind,dict(ambiguous=False,people=by_frame[f['sourceFrame'],tid]))
    result=[]
    for tid,rows in seen.items():
        votes=Counter()
        for _,kind,conf,_ in rows:votes[kind]+=conf
        if votes.most_common(1)[0][0]!='motorcycle' or len(rows)<settings['track_min_frames']:continue
        path=[[ms,(b[0]+b[2])/1920,(b[1]+b[3])/1080] for ms,_,_,b in rows]
        movement=[(ms,(b[0]+b[2])/2,(b[1]+b[3])/2,sqrt(max(1,b[2]-b[0])*max(1,b[3]-b[1]))) for ms,_,_,b in rows]
        direction=direction_of(path);motion=motion_of(movement,settings['motion_still_speed'],settings['motion_min_stop_seconds'])[0]
        result.append(dict(id=tid,frames=len(rows),direction=direction,motion=motion,
            attributes=riders.summarize('motorcycle',history[tid],direction,motion)))
    duration=time.perf_counter()-start
    if not args.write:
        assert result==old,'Reconstruction differs from actual observations'
        print('Reconstructed every track attribute exactly, without inference.')
        return
    if not (out/'after-tracks-initial.json').exists():(out/'after-tracks-initial.json').write_text(json.dumps(old,indent=2))
    (out/'after-tracks.json').write_text(json.dumps(result,indent=2))
    meta=json.loads((out/'comparison.json').read_bytes());summary=meta['summaries']['after']
    people=[p for t in result for p in t['attributes']['people']]
    summary.update(shirtKnownPeople=sum(bool(p.get('shirtColor')) for p in people),
        helmetStatusKnownPeople=sum(p['helmetStatus']!='unknown' for p in people),
        helmetColorKnownPeople=sum(bool(p.get('helmetColor')) for p in people))
    summary['temporalRefinementSeconds']=duration
    meta['finalAttributeCodeHashes']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
        [ROOT/'trafficlens/ai/riders.py',ROOT/'trafficlens/pipeline/riders.py']}
    meta['temporalRefinement']='Only repeated-conflict abstention changed after the timed encoding pass. All encoded observations reused.'
    (out/'comparison.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(dict(shirtKnownPeople=summary['shirtKnownPeople'],temporalSeconds=duration)))


if __name__=='__main__':main()
