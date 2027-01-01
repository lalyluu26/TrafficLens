"""Render cached attribute diagnostics. Never invokes a model."""
import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args();out=args.directory
    meta=json.loads((out/'summary.json').read_bytes())
    observations=json.loads((out/'observations.json').read_bytes())
    assert set(meta['summaries'])=={'1','3'}
    diagnostics={}
    for rate in [1,3]:
        people=[p for p in observations if p['rate']==rate]
        tracks=json.loads((out/f'tracks-{rate}fps.json').read_bytes())
        regions=[r for p in people for r in p['regions'].values()]
        classified=[r for r in regions if r['encoderUsed']]
        shirts=[p for p in people if p['regions'].get('shirt',{}).get('encoderUsed')]
        track_map={t['id']:t for t in tracks}
        agreed=[p for p in shirts if p['regions']['shirt'].get('prediction',{}).get('shirtColor')]
        reasons=Counter(reason for r in regions for reason in r['rejectReasons'])
        clip_reasons=Counter(reason for r in classified for field in ['helmetStatus','colorClip']
                             for reason in r.get(field,{}).get('rejectReasons',[]))
        status=Counter(r['helmetStatus']['top'] for r in classified if 'helmetStatus' in r)
        diagnostics[str(rate)]=dict(association=Counter(p['associationReason'] for p in people),
            headAttempted=sum('head' in p['regions'] for p in people),
            headEncoded=sum(p['regions'].get('head',{}).get('encoderUsed',False) for p in people),
            shirtAttempted=sum('shirt' in p['regions'] for p in people),
            shirtEncoded=sum(p['regions'].get('shirt',{}).get('encoderUsed',False) for p in people),
            regionRejectReasons=reasons,clipRejectReasons=clip_reasons,headTopLabels=status,
            shirtClipHSVAgreements=len(agreed),
            agreedShirtTrackUnknownReasons=Counter(track_map[p['trackId']]['unknownReason'] if p['trackId'] in track_map else 'not_eligible_motorcycle_track' for p in agreed),
            hsvFallbackStrengthRejected=[dict(trackId=t['id'],strength=v['confidence'],threshold=.6) for t in tracks for v in t['votes']
                if v['method']=='hsv_fallback' and v['result'] and v['confidence']<.6],
            countUnknownReasons=Counter(t['unknownReason'] for t in tracks if t['unknownReason']),
            voteRejectReasons=Counter(reason for t in tracks for v in t['votes'] for reason in v['rejectReasons']))
    (out/'diagnostic-summary.json').write_text(json.dumps(diagnostics,indent=2))
    # Prefer actual encoded head/shirt regions, then rejected head examples. One observation per track.
    def rank(p):
        head=p['regions'].get('head',{});shirt=p['regions'].get('shirt',{})
        return (bool(head.get('encoderUsed')),bool(shirt.get('encoderUsed')),
                len(head.get('helmetStatus',{}).get('rejectReasons',[])),shirt.get('quality',0))
    selected=[];used=set()
    for rate in [1,3]:
        candidates=sorted([p for p in observations if p['rate']==rate and p.get('trackId') is not None and p['regions']],key=rank,reverse=True)
        both=[p for p in candidates if p['regions'].get('head',{}).get('encoderUsed') and p['regions'].get('shirt',{}).get('encoderUsed')]
        picked=[]
        for p in both:
            if p['trackId'] in used:continue
            picked.append(p);used.add(p['trackId'])
            if len(picked)==3:break
        fallback=[p for p in candidates if p['regions'].get('shirt',{}).get('encoderUsed') and not p['regions'].get('head',{}).get('encoderUsed')]+candidates
        for p in fallback:
            if p['trackId'] in used:continue
            picked.append(p);used.add(p['trackId'])
            if len(picked)==4:break
        selected.extend(picked);used.clear()
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
    except OSError:font=ImageFont.load_default(size=15)
    canvas=Image.new('RGB',(2*780,4*420+60),'white');d=ImageDraw.Draw(canvas)
    d.text((12,8),'Actual cached observations | yellow person, cyan vehicle, magenta head, green shirt',font=font,fill='black')
    d.text((12,30),'Head/shirt tiles show exact CLIP crops only when encoded. Rejected regions were NOT sent to CLIP.',font=font,fill='black')
    for index,p in enumerate(selected):
        x,y=(index%2)*780,(index//2)*420+60
        source=args.cache/f"img{p['sourceFrame']:05d}.jpg"
        im=Image.open(source).convert('RGB');box=p['personBox'];vehicle=p['vehicleBox']
        l=max(0,int(min(box[0],vehicle[0])-15));t=max(0,int(min(box[1],vehicle[1])-15))
        r=min(im.width,int(max(box[2],vehicle[2])+15));b=min(im.height,int(max(box[3],vehicle[3])+15))
        context=im.crop((l,t,r,b));paint=ImageDraw.Draw(context)
        for rect,color in [(vehicle,'cyan'),(box,'yellow')]+[(reg['box'],'magenta' if name=='head' else 'lime') for name,reg in p['regions'].items()]:
            paint.rectangle((rect[0]-l,rect[1]-t,rect[2]-l,rect[3]-t),outline=color,width=1)
        factor=min(320/max(1,context.width),290/max(1,context.height))
        context=context.resize((max(1,round(context.width*factor)),max(1,round(context.height*factor))),Image.Resampling.NEAREST)
        canvas.paste(context,(x+8,y+48))
        d.text((x+8,y+5),f"{p['rate']} FPS | t={p['seconds']:.3f}s | track {p['trackId']} | observation {p['observationId']}",font=font,fill='black')
        for j,name in enumerate(['head','shirt']):
            reg=p['regions'].get(name,{})
            xx,yy=x+350+j*210,y+48
            size=reg.get('size',['?','?']);encoded=reg.get('encoderUsed',False)
            d.text((xx,yy),f"{name} {size[0]}x{size[1]} px",font=font,fill='black')
            if encoded:
                patch=Image.open(out/reg['regionImage']).convert('RGB');patch.thumbnail((180,130))
                factor=min(180/patch.width,130/patch.height)
                patch=patch.resize((round(patch.width*factor),round(patch.height*factor)),Image.Resampling.NEAREST)
                canvas.paste(patch,(xx,yy+25));d.text((xx,yy+163),'ACTUAL CLIP INPUT',font=font,fill='darkgreen')
            else:
                d.rectangle((xx,yy+25,xx+180,yy+155),outline='gray')
                d.text((xx+5,yy+65),'NOT ENCODED',font=font,fill='darkred')
            task=reg.get('helmetStatus' if name=='head' else 'colorClip')
            if task:
                label={'blurred_or_obstructed_head':'blurred/obstructed','cloth_cap_or_hood':'cap/hood'}.get(task['top'],task['top'])
                d.text((xx,yy+187),f"CLIP {label}",font=font,fill='black')
                d.text((xx,yy+208),f"p={task['topProbability']:.3f} gap={task['margin']:.3f}",font=font,fill='black')
            hsv=reg.get('hsv')
            if hsv and hsv['shares']:
                best=max(range(len(hsv['shares'])),key=lambda k:hsv['shares'][k])
                d.text((xx,yy+231),f"HSV {hsv['labels'][best]} {hsv['shares'][best]:.3f}",font=font,fill='black')
            reasons=reg.get('rejectReasons',[])
            if reasons:
                reason=reasons[0].replace('region_dimension_below_10px','size < 10 px').replace('quality_not_15pct_better_after_3','budget: insufficient quality gain')
                for k in range(0,len(reason),25):d.text((xx,yy+255+18*(k//25)),reason[k:k+25],font=font,fill='darkred')
        d.text((x+8,y+367),'ROI coordinates and all raw scores are saved in observations.json',font=font,fill='black')
    canvas.save(out/'evidence.png')
    (out/'evidence-selection.json').write_text(json.dumps([dict(observationId=p['observationId'],rate=p['rate'],
        trackId=p['trackId'],sourceFrame=p['sourceFrame']) for p in selected],indent=2))
    lines=['# Thuộc tính người sau cải tiến Tracking','',
        'Chỉ camera 1, 0 ≤ t < 20 giây. Dùng lại detection và ID sau cải tiến ở 1/3 FPS, không gọi YOLO hoặc chạy lại Tracking. Thuật toán và ngưỡng thuộc tính giữ nguyên.','',
        '| Chỉ số | 1 FPS | 3 FPS |','|---|---:|---:|']
    rows=[('Track xe máy có ít nhất 2 frame','motorcycleTracks'),('Mọi ID xe máy, kể cả 1 frame','motorcyclePublicIdsAllLengths'),
        ('Track xác định số người','countKnownTracks'),('Track xác định người lái','driverKnownTracks'),
        ('Người được liên kết trong track đã tổng hợp','linkedPeople'),('Người xác định màu áo','shirtKnownPeople'),
        ('Người xác định trạng thái mũ','helmetStatusKnownPeople'),('Người xác định màu mũ','helmetColorKnownPeople'),
        ('Thời gian thuộc tính (giây)','attributeSeconds')]
    for label,key in rows:
        values=[meta['summaries'][str(rate)][key] for rate in [1,3]]
        values=[f'{v:.3f}' if isinstance(v,float) else str(v) for v in values]
        lines.append(f'| {label} | {values[0]} | {values[1]} |')
    lines+=['','Track dùng cấu hình track_min_frames hiện có và bỏ phiếu loại xe theo confidence detection. Không lọc theo embedding hay gộp danh tính qua camera. Người được đếm theo từng track, có thể lặp phương tiện thật nếu Tracking còn bị chia ID.',
        '', 'Thời gian gồm liên kết/cắt vùng, CLIP và tổng hợp theo track, có overhead log chẩn đoán. Không gồm nạp model, mã hóa prompt, đọc ảnh và ghi ảnh/log.',
        '', 'Các mức unknown có lý do riêng trong observations.json, tracks-1fps.json và tracks-3fps.json. HSV null nghĩa là thuật toán không đi đến bước HSV cho vùng đó, không phải một dự đoán màu mới. Vùng không qua điều kiện kích thước/chất lượng hoặc budget không được đưa vào CLIP.',
        '', 'Ảnh evidence.png chọn tối đa tám quan sát người trên các track khác nhau. Ô “ACTUAL CLIP INPUT” là ảnh cắt thật đã mã hóa. Ô “NOT ENCODED” chưa đi vào model. Khung trên ảnh ngữ cảnh cũng hiển thị vùng hình học bị từ chối, với lý do đi kèm. Chưa có nhãn chuẩn để chấm độ chính xác.']
    (out/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(summaries=meta['summaries'],diagnostics=diagnostics),indent=2))


if __name__=='__main__':main()
