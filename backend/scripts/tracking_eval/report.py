"""Summarize a visually verified tracking audit and render before/after evidence."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/aifix')]
from aifix_overlay.patches import colour_histogram
from trafficlens.ai.tracking_guard import profile, compare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();out=args.directory
    experiment=json.loads((out/'comparison.json').read_bytes())
    expected=experiment.get('hashes',{}).get('/app/trafficlens/ai/tracking_guard.py')
    if expected and expected!=hashlib.sha256((ROOT/'trafficlens/ai/tracking_guard.py').read_bytes()).hexdigest():
        raise ValueError('Tracking code changed after the comparison. Replay the cached detections first.')
    refs=json.loads((out/'audit-reference.json').read_bytes())
    data={f'{name}-{fps}fps':json.loads((out/f'{name}-{fps}fps.json').read_bytes())
          for fps in [1,3,5] for name in ['before','after']}
    metrics={}
    def get(key,observation):
        f=next(f for f in data[key]['frames'] if f['sourceFrame']==observation['sourceFrame'])
        return next((r for r in f['detections'] if r['input']==observation['input']),None)
    for key in data:
        subjects={s['subject']:[r['id'] if (r:=get(key,o)) else None for o in s['observations']] for s in refs['subjects']}
        sets={name:set(ids)-{None} for name,ids in subjects.items()}
        pairs=[(a,b) for a,b in combinations(sets,2) if sets[a]&sets[b]]
        fragments={name:len(ids)-1 for name,ids in sets.items() if len(ids)>1}
        metrics[key]=dict(mergePairs=len(pairs),mergeDetails=pairs,extraFragments=sum(fragments.values()),
            fragmentedSubjects=fragments,missedObservations=sum(v.count(None) for v in subjects.values()),
            controlBreaks=sum(len(sets[s['subject']])>1 for s in refs['subjects'] if s['control']),subjects=subjects)
    report=dict(subjects=len(refs['subjects']),observations=sum(len(s['observations']) for s in refs['subjects']),runs=metrics,
        note='Visually verified development audit on selected observations only, not complete or independent ground truth.')
    (out/'audit-metrics.json').write_text(json.dumps(report,indent=2))
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
    except OSError:font=ImageFont.load_default(size=15)
    def crop(observation):
        im=Image.open(out/'cache'/f"img{observation['sourceFrame']:05d}.jpg").convert('RGB')
        l,t,r,b=observation['box'];x,y=max(0,int(l-25)),max(0,int(t-45))
        view=im.crop((x,y,min(960,int(r+25)),min(540,int(b+20))))
        d=ImageDraw.Draw(view);d.rectangle((l-x,t-y,r-x,b-y),outline='yellow',width=2)
        return view
    names=['red motorcycle','pink rider white motorcycle','moving cyan motorcycle','gray helmet black motorcycle',
           'yellow helmet motorcycle','white car A','white car B','white car B']
    seconds=[8,9,10,13,14,17,18,19]
    selected=[next(o for s in refs['subjects'] if s['subject']==name for o in s['observations'] if o['seconds']==t)
              for name,t in zip(names,seconds)]
    canvas=Image.new('RGB',(170+8*220,6*235+50),'white');draw=ImageDraw.Draw(canvas)
    draw.text((10,10),'Camera 1, same detections | Yellow boxes from saved detection cache | Public IDs shown below',font=font,fill='black')
    for row,(fps,name) in enumerate((fps,name) for fps in [1,3,5] for name in ['before','after']):
        key=f'{name}-{fps}fps';draw.text((8,row*235+65),f'{fps} FPS\n{name.upper()}',font=font,fill='black')
        for col,o in enumerate(selected):
            r=get(key,o);v=crop(o);v.thumbnail((210,155))
            x,y=170+col*220,row*235+50;canvas.paste(v,(x+(220-v.width)//2,y+65))
            draw.text((x+5,y+4),f"t={o['seconds']}s",font=font,fill='black')
            draw.text((x+5,y+23),f"Byte {r['byteId']} -> ID {r['id']}" if r else 'unconfirmed',font=font,fill='black')
    canvas.save(out/'before-after.png')
    # Five controls plus the two similar white cars expose identity fragmentation.
    controls=[s for s in refs['subjects'] if s['control']]+[s for s in refs['subjects'] if s['subject']=='white car B']
    canvas=Image.new('RGB',(5*300,len(controls)*265),'white');draw=ImageDraw.Draw(canvas)
    for row,s in enumerate(controls):
        for col,o in enumerate(s['observations']):
            v=crop(o);v.thumbnail((285,150));x,y=col*300,row*265
            canvas.paste(v,(x+5,y+108));draw.text((x+5,y+3),s['subject'],font=font,fill='black')
            for j,fps in enumerate([1,3,5]):
                a,b=get(f'before-{fps}fps',o),get(f'after-{fps}fps',o)
                label=f"t={o['seconds']}s {fps}FPS: {a['id'] if a else '?'} -> {b['id'] if b else '?'}"
                draw.text((x+5,y+24+23*j),label,font=font,fill='black')
    canvas.save(out/'fragmentation-controls.png')
    # Explain the former histogram coefficient using its actual neutral-bin contribution.
    a,b=selected[4],selected[5]
    images=[cv2.imdecode(np.fromfile(out/'cache'/f"img{o['sourceFrame']:05d}.jpg",np.uint8),cv2.IMREAD_COLOR) for o in [a,b]]
    hist=[colour_histogram(im,o['box']) for im,o in zip(images,[a,b])]
    contribution=np.sqrt(hist[0]*hist[1]).reshape(8,4,4)
    old=float(contribution.sum());neutral=float(contribution[:,0,:].sum())
    description=dict(seconds=[14,17],oldSimilarity=old,neutralContribution=neutral,neutralFraction=neutral/old,
        newComparison=compare(*[profile(im,o['box']) for im,o in zip(images,[a,b])]),
        note='Old saturation bin 0 covers S<64. Such pixels have unreliable hue and include vehicle/background grays.')
    (out/'histogram-analysis.json').write_text(json.dumps(description,indent=2))
    lines=['# Kết quả đối chứng Tracking camera 1','',
        f"Đoạn 0–20 giây, {report['subjects']} phương tiện và {report['observations']} quan sát được kiểm tra bằng ảnh. Đây là đoạn phát triển, chưa phải tập kiểm thử độc lập.",'',
        '| FPS mẫu | Frame | Cặp gộp trước/sau | Mảnh ID dư trước/sau | Detection dùng chung (s) | Tracking trước/sau (s) | CPU tracking trước/sau (s) | RSS trước/sau (MiB) |',
        '|---|---|---|---|---|---|---|---|']
    for fps in [1,3,5]:
        a,b=(experiment['runs'][f'{name}-{fps}fps'] for name in ['before','after'])
        c,d=(metrics[f'{name}-{fps}fps'] for name in ['before','after'])
        lines.append(f"| {fps} | {a['frames']} | {c['mergePairs']}/{d['mergePairs']} | {c['extraFragments']}/{d['extraFragments']} | {a['cachedDetectionSeconds']:.3f} | {a['trackingSeconds']:.3f}/{b['trackingSeconds']:.3f} | {a['trackingCPUSeconds']:.3f}/{b['trackingCPUSeconds']:.3f} | {a['peakRSSMiB']:.2f}/{b['peakRSSMiB']:.2f} |")
    lines+=['','Một ID gộp nhiều phương tiện tạo nhiều cặp sai. Mảnh dư là số ID phân biệt của một phương tiện trừ một, chỉ tính trên các mốc đã kiểm tra. Tham chiếu nằm riêng trong audit-reference.json, không ghi vào dataset.',
        '',f'Histogram cũ cho điểm {old:.3f} ở cặp xe máy/ô tô tại giây 14/17. Các bin bão hòa thấp đóng góp {neutral/old:.1%} vào điểm này. Chúng bao gồm vùng trung tính của xe và nền, có hue ít ý nghĩa.',
        '', 'Ở 1 FPS còn một cặp ô tô trắng gần biên bị gộp. Chưa thể kết luận hết lỗi trên toàn video. Các quỹ đạo đối chứng không phát sinh thêm mảnh ID tại các mốc đã kiểm tra.',
        '', 'Mỗi cấu hình chạy trong tiến trình riêng, giới hạn 2 lõi CPU, RAM 4 GiB. CPU 100% tương ứng một lõi. RSS gồm ảnh cache và thư viện của tiến trình tracking, không gồm model AI. Tracking loại trừ đọc ảnh. Detection loại trừ tải model và chuẩn bị JPEG. Chi phí cộng hai bước không phải thời gian toàn ứng dụng. Đây là số đo một lượt.',
        '', 'Ảnh trước/sau nằm trong before-after.png. Ảnh kiểm tra tách quá mức nằm trong fragmentation-controls.png. Không đổi FPS mặc định, nhận diện thuộc tính người, ReID hoặc tìm kiếm. Chưa commit.']
    (out/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    for fps in [1,3,5]:
        a,b=metrics[f'before-{fps}fps'],metrics[f'after-{fps}fps']
        print(f"{fps} FPS: merged pairs {a['mergePairs']} -> {b['mergePairs']}, extra fragments {a['extraFragments']} -> {b['extraFragments']}, control breaks {a['controlBreaks']} -> {b['controlBreaks']}")
    print(f'Old histogram neutral contribution: {neutral/old:.1%}')


if __name__=='__main__':main()
