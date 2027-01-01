"""Render the 3 FPS attribute comparison from saved results, without running a model."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--tracking',type=Path,required=True)
    parser.add_argument('--baseline-probe',type=Path,required=True)
    args=parser.parse_args();out=args.directory
    experiment=json.loads((out/'comparison.json').read_bytes())
    runs={name:json.loads((out/f'{name}-tracks.json').read_bytes()) for name in ['before','after']}
    observations={name:json.loads((out/f'{name}-observations.json').read_bytes()) for name in ['before','after']}
    previous=json.loads((args.baseline_probe/'diagnostic-summary.json').read_bytes())['3']
    tracked=json.loads((args.tracking/'after-3fps.json').read_bytes())['frames']
    frame_ids=defaultdict(list)
    for f in tracked:
        for d in f['detections']:
            if d['cls']==3:
                frame_ids[d['id']].append(f['sourceFrame'])
                if len(frame_ids[d['id']])>36:del frame_ids[d['id']][12]
    observed_counts=Counter((o['trackId'],o['sourceFrame']) for o in observations['after'])
    count_detail=[]
    for t in runs['after']:
        fs=frame_ids[t['id']];counts=[observed_counts[t['id'],f] for f in fs]
        valid=[n for n in counts if 1<=n<=6];votes=Counter(valid)
        n,support=votes.most_common(1)[0] if votes else (None,0)
        count_detail.append(dict(trackId=t['id'],reason=t['attributes'].get('countReason'),
            riderViewFrames=len(fs),framesWithPeople=len(valid),countVotes=dict(votes),
            supportFraction=support/len(fs) if fs else None,
            lowSupport=bool(fs and support<.6*len(fs)),largerCountObserved=bool(n and any(x>n for x in valid))))
    region_stats={}
    for name,obs in observations.items():
        shirts=[o['regions']['shirt'] for o in obs if o['regions'].get('shirt',{}).get('encoded')]
        heads=[o['regions']['head'] for o in obs if o['regions'].get('head',{}).get('encoded')]
        if name=='before':
            clip=sum(bool(r.get('colorClip',{}).get('value')) for r in shirts)
            hsv=sum(bool(r.get('colorHSV',{}).get('color')) for r in shirts)
        else:
            clip=sum(bool(r['diagnostics'].get('colorClip',{}).get('value')) for r in shirts)
            hsv=sum(bool(r['diagnostics'].get('colorHSV',{}).get('color')) for r in shirts)
        region_stats[name]=dict(encodedShirts=len(shirts),clipColorAcceptedObservations=clip,
            hsvColorAcceptedObservations=hsv,encodedHeads=len(heads))
    diagnostic=dict(beforeCountReasons=previous['countUnknownReasons'],associationReasons=previous['association'],
        afterCountReasons=Counter(t['attributes'].get('countReason','known') for t in runs['after']),
        countDetails=count_detail,regionMethods=region_stats,
        note='Association rules and inputs are unchanged. Reasons count frame observations, not ground truth riders.')
    conditional=[r for r in count_detail if r['reason']=='count_support_below_60pct_or_larger_count_seen']
    diagnostic['countSupportDetail']=dict(lowSupportOnly=sum(r['lowSupport'] and not r['largerCountObserved'] for r in conditional),
        lowSupportAndLargerCount=sum(r['lowSupport'] and r['largerCountObserved'] for r in conditional),
        largerCountOnly=sum(not r['lowSupport'] and r['largerCountObserved'] for r in conditional))
    (out/'diagnosis.json').write_text(json.dumps(diagnostic,indent=2))
    before={o['key']:o for o in observations['before']};track_map={t['id']:t for t in runs['after']}
    colored={t['id'] for t in runs['after'] if any(p.get('shirtColor') for p in t['attributes']['people'])}
    def rank(o):
        return (o['trackId'] in colored,o['regions'].get('shirt',{}).get('encoded',False),
                o['regions'].get('head',{}).get('encoded',False),o['regions'].get('shirt',{}).get('quality',0))
    chosen=[];used=set()
    candidates=[o for o in observations['after'] if o['key'] in before and o['trackId'] in track_map]
    # Include one abstention alongside accepted colours, rather than selecting
    # only successful predictions for the visual audit.
    conflicts={t['id'] for t in runs['after'] if any(
        p.get('shirtColorUnknownReason')=='repeated_method_disagreement' for p in t['attributes']['people'])}
    conflict_candidates=[o for o in candidates if o['trackId'] in conflicts]
    if conflict_candidates:
        o=max(conflict_candidates,key=rank)
        chosen.append(o);used.add(o['trackId'])
    for o in sorted(candidates,key=rank,reverse=True):
        if o['trackId'] in used:continue
        chosen.append(o);used.add(o['trackId'])
        if len(chosen)==8:break
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
    except OSError:font=ImageFont.load_default(size=15)
    canvas=Image.new('RGB',(1600,len(chosen)*285+65),'white');draw=ImageDraw.Draw(canvas)
    draw.text((10,8),'Camera 1, 3 FPS | Native source 1280x720; detection 960x540 | crop display enlarged only',font=font,fill='black')
    draw.text((10,31),'Context: yellow person, cyan vehicle, magenta OLD ROI, green NEW ROI. Crop tiles state whether CLIP encoded them.',font=font,fill='black')
    for index,o in enumerate(chosen):
        y=65+index*285;old=before[o['key']]
        frame=Image.open(out/'native'/f"img{o['sourceFrame']:05d}.jpg").convert('RGB')
        p=o['personBox'];bike=[v*4/3 for v in o['vehicleBox']]
        l=max(0,int(min(p[0],bike[0])-12));t=max(0,int(min(p[1],bike[1])-12))
        r=min(1280,int(max(p[2],bike[2])+12));b=min(720,int(max(p[3],bike[3])+12))
        context=frame.crop((l,t,r,b));paint=ImageDraw.Draw(context)
        rectangles=[(p,'yellow'),(bike,'cyan')]
        rectangles += [([v*4/3 for v in reg['box']],'magenta') for reg in old['regions'].values()]
        rectangles += [(reg['box'],'lime') for reg in o['regions'].values()]
        for box,color in rectangles:paint.rectangle((box[0]-l,box[1]-t,box[2]-l,box[3]-t),outline=color,width=1)
        scale=min(340/context.width,215/context.height)
        context=context.resize((max(1,round(context.width*scale)),max(1,round(context.height*scale))),Image.Resampling.NEAREST)
        canvas.paste(context,(10,y+48))
        attr=track_map[o['trackId']]['attributes']
        colors=[p.get('shirtColor') for p in attr['people'] if p.get('shirtColor')]
        draw.text((10,y+5),f"t={o['seconds']:.3f}s | ID {o['trackId']} | count {attr.get('count','unknown')} | shirt {','.join(colors) or 'unknown'}",font=font,fill='black')
        for j,(label,name,obs) in enumerate([('OLD','head',old),('OLD','shirt',old),('NEW','head',o),('NEW','shirt',o)]):
            x=380+j*300;reg=obs['regions'][name];size=reg['size']
            draw.text((x,y+8),f'{label} {name} {size[0]}x{size[1]} px',font=font,fill='black')
            if reg.get('encoded'):
                crop=Image.open(out/reg['image']).convert('RGB')
                draw.text((x,y+228),'actual CLIP input',font=font,fill='darkgreen')
            else:
                src=frame if label=='NEW' else Image.open(args.tracking/'cache'/f"img{o['sourceFrame']:05d}.jpg").convert('RGB')
                crop=src.crop(tuple(reg['box']))
                draw.text((x,y+228),'candidate; NOT encoded',font=font,fill='darkred')
            scale=min(240/max(1,crop.width),180/max(1,crop.height))
            crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.NEAREST)
            canvas.paste(crop,(x,y+40))
            if label=='NEW':
                selection=reg.get('selection',{})
                draw.text((x,y+249),str(selection.get('reason') or 'selected'),font=font,fill='black')
    canvas.save(out/'before-after.png')
    (out/'evidence-selection.json').write_text(json.dumps([o['key'] for o in chosen],indent=2))
    lines=['# Thuộc tính người, camera 1, 20 giây, 3 FPS','',
        'Cùng 60 frame, detection và ID Tracking đã lưu. Không chạy lại YOLO hoặc Tracking. Ảnh nguồn 1280×720 được mã hóa cùng chất lượng JPEG 80, thay ảnh 960×540 cho crop thuộc tính. Không phóng to ảnh trước crop.','',
        '| Chỉ số đầu ra | Trước | Sau |','|---|---:|---:|']
    labels=[('Track xe máy ≥2 frame','motorcycleTracks'),('Track biết số người','countKnownTracks'),
        ('Track có hồ sơ người','tracksWithPeople'),('Track biết người lái','driverKnownTracks'),
        ('Bản ghi người','people'),('Người có dự đoán màu áo','shirtKnownPeople'),
        ('Người có dự đoán trạng thái mũ','helmetStatusKnownPeople'),('Người có dự đoán màu mũ','helmetColorKnownPeople'),
        ('HSV độc lập, bản ghi áo đủ bằng chứng','independentHSVShirt'),('CLIP độc lập, bản ghi áo đủ bằng chứng','independentCLIPShirt'),
        ('Vùng được mã hóa','encodedRegions'),('Thời gian thuộc tính, giây','attributeSeconds')]
    for label,key in labels:
        values=[experiment['summaries'][mode][key] for mode in ['before','after']]
        lines.append(f"| {label} | {values[0]:.3f} | {values[1]:.3f} |" if isinstance(values[0],float) else f'| {label} | {values[0]} | {values[1]} |')
    lines+=['','Đây là số lượng dự đoán, không phải độ chính xác. Không có nhãn chuẩn độc lập cho thí nghiệm này. Hai phương pháp độc lập có thể trùng bản ghi và khác với kết quả hợp nhất.',
        '', 'Số người vẫn chỉ biết ở 4/63 track. Nguyên nhân các track còn lại giữ nguyên: 37 thiếu hai frame có người hợp lệ, 21 không đạt điều kiện hỗ trợ số người, 1 có liên kết yếu. Trong nhóm 21 có 18 chỉ thiếu tỷ lệ hỗ trợ, 2 vừa thiếu tỷ lệ vừa từng thấy số người lớn hơn, 1 chỉ từng thấy số người lớn hơn. Không nới ngưỡng số người. Các thuộc tính riêng vẫn được lưu khi có nhóm quan sát người đủ chắc chắn.',
        '', 'Trong 521 detection người gốc (có cả người đi bộ), 129 dưới confidence 0,3; 203 không đạt hình học ghép người/xe; 6 không khớp khung xe đang track; 1 mơ hồ; 5 frame chưa có xe đủ điều kiện; 177 lượt được ghép. Xem diagnosis.json để đối chiếu theo track.',
        '', 'Prompt mờ/rõ đã tách khỏi lớp có/không mũ. Hai nhóm prompt trạng thái phải đồng ý và qua cùng ngưỡng 0,72, rồi nhất quán qua nhiều frame. Mũ vẫn chưa có dự đoán cuối, không ép kết luận từ chất lượng ảnh hoặc một prompt riêng.',
        '', 'Bản trước được phát lại bằng mã chụp trước thay đổi và khớp các bộ đếm của chẩn đoán trước. Thời gian gồm liên kết/crop, mã hóa vùng và tổng hợp, không gồm nạp model/prompt, chuẩn bị ảnh nguồn hoặc đọc ghi ảnh. Đây là phép đo một lượt, chưa đại diện toàn ứng dụng.',
        '', 'Ảnh before-after.png có tối đa tám quan sát, phân biệt crop thực sự được mã hóa và vùng ứng viên không được mã hóa. Chỉ kiểm tra trực quan, không dùng các ảnh đã chọn để công bố accuracy.']
    (out/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(regionMethods=region_stats,countReasons=diagnostic['afterCountReasons'],selectedObservations=len(chosen))))


if __name__=='__main__':main()
