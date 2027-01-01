"""Visual identity proposals for the existing sparse GT boxes, never using ByteTrack output."""
import copy
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from label_frames import validate

ROOT=Path('backend/data/detection-labeling/dot3-0060-0080')
# Keys are 1-based box positions in the previously approved detection batch.
MOTOS={
2:[1],3:[1,2],4:[1,2],5:[2,4,3],6:[2,4,3,6,5],7:[3,4,5,6,7,8],
8:[3,4,5,6,7,8,10],9:[4,6,5,9,7,8,10,11],
10:[5,6,9,8,7,10,11,14,12],11:[9,8,7,10,11,12,13,14,15,17],
12:[10,11,12,13,14,15,17,16],13:[10,11,13,12,14,15,16,17,19],
14:[13,12,14,15,16,17,18,19],15:[14,15,16,17,18,19,20,21],
16:[16,17,18,19,20,21],17:[19,21,20],18:[21,20,22],19:[20,22],20:[22,23,24]}
CARS={12:[1],13:[1],14:[1],15:[1],16:[1],17:[1,2],18:[1,2],19:[1,2,3],20:[1,3]}
FLAGS={
6:'KIỂM TRA ID: hai xe nhỏ sát nhau ở lề trái; kiểm tra điểm nối motorcycle_005/006.',
7:'KIỂM TRA ID: các xe nhỏ cạnh mái che; đối chiếu liên tục ID motorcycle_007/008.',
9:'KIỂM TRA ID: motorcycle_009 mới tách khỏi nhóm xe; kiểm tra có xuất hiện ở ảnh trước không.',
11:'KIỂM TRA ID: motorcycle_017 ở xa/che khuất, kiểm tra nối sang ảnh 12.',
12:'KIỂM TRA ID: kiểm tra hai chuỗi motorcycle_016 và motorcycle_017 ở lề trái.',
13:'KIỂM TRA ID: motorcycle_019 ở xa; đối chiếu với ảnh 14 trước khi xác nhận.',
20:'KIỂM TRA ID: box f20_o5 hiện là motorcycle theo nhãn đã chốt nhưng có ô tô phía sau và xe máy phía trước. Giữ box/loại cũ, ID motorcycle_024 chỉ là tạm; xem lại loại và phạm vi box. Kiểm tra motorcycle_023 bị che ở lề trái.'}


def main():
    url='http://127.0.0.1:8768'
    current=json.load(urllib.request.urlopen(url+'/api/labels'))
    before=copy.deepcopy(current)
    reference=json.loads((ROOT/'tracking-assistant-draft.json').read_text(encoding='utf-8'))
    proposals={}
    for frame in current['frames']:
        number=frame['frame_id']
        mi,ci=0,0
        for obj in frame['objects']:
            cls=obj['class']
            if cls=='motorcycle':
                token=f'motorcycle_{MOTOS[number][mi]:03d}'; mi+=1
            elif cls=='car':
                token=f'car_{CARS[number][ci]:03d}'; ci+=1
            else: token=cls+'_001'
            proposals[(number,obj['id'])]=token
        assert mi==len(MOTOS.get(number,[])) and ci==len(CARS.get(number,[])), 'Boxes changed; inspect rather than reuse the old mapping'
    # Respect any IDs entered by the user, including an alternate name for a proposed track.
    aliases={}
    for frame in current['frames']:
        for obj in frame['objects']:
            if obj.get('track_id'):
                token=proposals[(frame['frame_id'],obj['id'])]
                aliases.setdefault(token,set()).add(obj['track_id'])
    if any(len(values)>1 for values in aliases.values()):
        raise ValueError('User IDs differ from proposal; reconcile manually before writing')
    aliases={key:next(iter(values)) for key,values in aliases.items()}
    added=0
    for frame in current['frames']:
        changed=False
        for obj in frame['objects']:
            if not obj.get('track_id'):
                token=proposals[(frame['frame_id'],obj['id'])]
                obj['track_id']=aliases.get(token,token)
                added+=1; changed=True
        if changed: frame['reviewed']=False
        if frame['frame_id'] in FLAGS:
            frame['reviewed']=False
            if FLAGS[frame['frame_id']] not in frame.get('review_notes',''):
                frame['review_notes']=frame.get('review_notes','')+'\n'+FLAGS[frame['frame_id']]
    validate(current,reference)
    for old,new in zip(before['frames'],current['frames']):
        for a,b in zip(old['objects'],new['objects']):
            assert a['bbox']==b['bbox'] and a['class']==b['class']
            if a.get('track_id'): assert a['track_id']==b['track_id']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    backup=ROOT/f'tracking-before-prefill-{stamp}.json'
    backup.write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf-8')
    fresh=json.load(urllib.request.urlopen(url+'/api/labels'))
    if fresh!=before: raise ValueError('Labels changed during preparation; not overwriting')
    request=urllib.request.Request(url+'/api/labels',data=json.dumps(current).encode(),headers={'Content-Type':'application/json'})
    json.load(urllib.request.urlopen(request))
    saved=json.load(urllib.request.urlopen(url+'/api/labels'))
    assert all(o.get('track_id') for f in saved['frames'] for o in f['objects'])
    summary={'assigned_boxes':sum(len(f['objects']) for f in saved['frames']),
             'added_ID_assignments':added,'proposed_unique_IDs':len({o['track_id'] for f in saved['frames'] for o in f['objects']}),
             'preserved_existing_IDs':sum(bool(o.get('track_id')) for f in before['frames'] for o in f['objects']),
             'reviewed_frames':sum(f['reviewed'] for f in saved['frames']),
             'needs_attention':FLAGS,'source':'manual visual continuity using source images and rider/vehicle appearance; not tracker output',
             'detection_boxes_and_classes_changed':False,'tracking_metrics_computed':False,'backup':backup.name}
    (ROOT/'tracking-prefill-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
