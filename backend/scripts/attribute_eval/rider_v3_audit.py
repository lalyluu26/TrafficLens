"""Inspect only saved camera 1 / 20 seconds / 3 FPS detections and rider views."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trafficlens.ai.riders import association, intersection, area, iou


def metrics(p, b):
    x,y,r,z=p;l,t,right,bottom=b;w=max(1,right-l);h=max(1,bottom-t)
    cx=((x+r)/2-l)/w;hip=(y+.62*(z-y)-t)/h;covered=intersection(p,b)/area(p);ratio=(z-y)/h
    failed=[]
    if not .02<=cx<=.98:failed.append('horizontal')
    if not -.4<=hip<=.75:failed.append('hip')
    if z>bottom+.08*h:failed.append('feet_below_bike')
    if y>t+.14*h:failed.append('head_too_low')
    if covered<.14:failed.append('overlap')
    if not .42<=ratio<=3.5:failed.append('height_ratio')
    return dict(cx=cx,hip=hip,covered=covered,heightRatio=ratio,failed=failed)


def render_candidates(rows, base, out):
    from PIL import Image, ImageDraw, ImageFont
    chosen = [r for r in rows if not r['metrics']['failed'] and (r['bestRawToTrackIoU'] or 0) > .55][:8]
    if not chosen:return
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
    except OSError:font=ImageFont.load_default(size=14)
    result=Image.new('RGB',(1200,300*((len(chosen)+2)//3)),'white');draw=ImageDraw.Draw(result)
    for index,row in enumerate(chosen):
        image=Image.open(base/'cache'/f"img{row['sourceFrame']:05d}.jpg").convert('RGB')
        p,b=row['personBox'],row['bikeBox']
        left=max(0,int(min(p[0],b[0])-15));top=max(0,int(min(p[1],b[1])-15))
        right=min(image.width,int(max(p[2],b[2])+15));bottom=min(image.height,int(max(p[3],b[3])+15))
        crop=image.crop((left,top,right,bottom));paint=ImageDraw.Draw(crop)
        for box,color in [(p,'yellow'),(b,'cyan')]:
            paint.rectangle((box[0]-left,box[1]-top,box[2]-left,box[3]-top),outline=color,width=1)
        scale=min(370/crop.width,235/crop.height)
        crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.NEAREST)
        x,y=(index%3)*400,(index//3)*300
        result.paste(crop,(x,y+50))
        draw.text((x+4,y+4),f"ID {row['trackId']} t={row['seconds']:.2f}s person conf={row['confidence']:.2f}",font=font,fill='black')
        draw.text((x+4,y+24),f"association={row['bestRawAssociation']:.3f}; yellow person, cyan bike",font=font,fill='black')
    result.save(out/'association-review.png')


def main():
    base=Path('performance_logs/tracking-camera1-20s');previous=Path('performance_logs/rider-v2-camera1-3fps')
    out=Path('performance_logs/rider-v3-camera1-3fps')
    tracked=json.loads((base/'after-3fps.json').read_bytes())['frames']
    cached={f['sourceFrame']:f for f in json.loads((base/'detections.json').read_bytes())['frames']}
    old=json.loads((previous/'after-tracks.json').read_bytes());old_map={t['id']:t for t in old}
    observed=defaultdict(list)
    for o in json.loads((previous/'after-observations.json').read_bytes()):observed[o['sourceFrame'],o['trackId']].append(o)
    counts=Counter();details=[];rejected=[]
    for frame in tracked:
        source=frame['sourceFrame'];raw=cached[source]['yolo']
        motorcycles=[(s,b) for c,s,b in raw if c=='motorcycle' and s>=.3]
        for d in frame['detections']:
            tid=d['id']
            if d['cls']!=3 or tid not in old_map:continue
            visible=observed[source,tid];near=[]
            for index,(c,conf,p) in enumerate(raw):
                if c!='person':continue
                m=metrics(p,d['box'])
                # Generous audit window, never used as an association decision.
                if not (-.15<=m['cx']<=1.15 and -.9<=m['hip']<=1.1 and m['covered']>.03):continue
                matching=sorted([(association(p,b),s,b) for s,b in motorcycles],reverse=True)
                best=matching[0] if matching else None
                is_linked=any(iou(p,[v*3/4 for v in o['personBox']])>.95 for o in visible)
                row=dict(sourceFrame=source,seconds=frame['seconds'],trackId=tid,rawIndex=index,
                    confidence=conf,personBox=p,bikeBox=d['box'],metrics=m,linked=is_linked,
                    bestRawAssociation=best[0] if best else None,
                    bestRawToTrackIoU=iou(best[2],d['box']) if best else None)
                near.append(row)
                if not is_linked and conf>=.3:rejected.append(row)
            if visible:state='accepted_people'
            elif not any(c=='person' for c,_,_ in raw):state='no_person_detection_in_frame'
            elif not near:state='no_nearby_person_detection'
            elif all(p['confidence']<.3 for p in near):state='nearby_person_low_confidence'
            else:state='nearby_person_rejected'
            counts[state]+=1
            details.append(dict(trackId=tid,sourceFrame=source,seconds=frame['seconds'],state=state,
                accepted=len(visible),nearbyCandidates=len(near),allPeople=sum(c=='person' for c,_,_ in raw)))
    tracks=[]
    for old_t in old:
        rows=[r for r in details if r['trackId']==old_t['id']]
        tracks.append(dict(trackId=old_t['id'],actualFrames=old_t['frames'],riderFrames=len(rows),
            oldReason=old_t['attributes'].get('countReason','known'),
            validPersonFrames=sum(bool(r['accepted']) for r in rows),states=dict(Counter(r['state'] for r in rows))))
    no_two=[t for t in tracks if t['oldReason']=='fewer_than_2_valid_person_frames']
    summary=dict(frameStates=dict(counts),tooFewTracksByValidFrames=dict(Counter(t['validPersonFrames'] for t in no_two)),
        tooFewTracksActualFrames=dict(Counter(t['actualFrames'] for t in no_two)),
        rejectedGeometry=dict(Counter(f for r in rejected for f in r['metrics']['failed'])),
        rejectedCandidates=len(rejected))
    (out/'count-audit.json').write_text(json.dumps(dict(summary=summary,tracks=tracks,frames=details,rejected=rejected),indent=2))
    render_candidates(rejected,base,out)
    print(json.dumps(summary))


if __name__=='__main__':main()
