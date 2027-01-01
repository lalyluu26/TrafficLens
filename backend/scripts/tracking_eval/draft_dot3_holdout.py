"""Manual visual box/ID proposals, [80,100), made without detector/tracker output.

Creates unreviewed staging labels only. It cannot approve GT or compute scores.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/detector_eval'))
from label_frames import validate

DATA = ROOT/'data/detection-labeling/dot3-0080-0100'
# Each trajectory maps frame_id to a box containing visible vehicle pixels.
# Rider-only edge fragments are not motorbike GT; flagged ignore proposals need review.
TRACKS = {
 'car_001': {1:[231,205,325,272],2:[276,244,404,340],3:[349,317,540,466]},
 'car_002': {1:[149,156,198,212],2:[145,175,225,239],3:[168,200,263,282],4:[194,240,323,353],
             5:[246,306,436,476],6:[384,437,575,480]},
 'car_003': {1:[166,129,197,162],2:[160,132,201,175],3:[155,143,208,192],4:[158,157,222,209],
             5:[165,172,236,235],6:[181,195,267,267],7:[201,222,304,316],8:[214,255,348,370],
             9:[241,294,419,449],10:[294,344,530,480],11:[434,423,697,480]},
 'car_004': {1:[181,121,215,149],2:[188,125,229,158],3:[205,132,253,168],4:[233,143,290,184],
             5:[272,159,342,205],6:[328,180,408,240],7:[402,212,510,292],8:[535,265,706,379]},
 'car_005': {4:[138,145,167,175],5:[128,155,173,196],6:[120,172,186,218],7:[127,193,205,248],
             8:[142,220,229,286],9:[155,243,267,334],10:[177,267,319,379],11:[236,303,419,457],
             12:[332,390,578,480]},
 'truck_001': {4:[143,89,170,133],5:[136,90,181,146],6:[124,93,197,152],7:[133,97,212,169],
               8:[132,99,223,180],9:[135,103,238,196],10:[141,94,279,203],11:[179,86,350,223],
               12:[235,92,468,266],13:[313,109,662,349],14:[439,133,848,480],15:[673,172,848,480]},
 'bus_001': {14:[750,173,848,221]},
 'motorcycle_001': {1:[317,296,402,390]},
 'motorcycle_002': {1:[147,214,181,252],2:[162,246,199,295],3:[184,302,227,364],4:[245,395,308,480]},
 'motorcycle_003': {3:[159,185,187,213],4:[168,219,203,251],5:[200,261,239,305],6:[253,313,306,387],
                    7:[352,427,418,480]},
 'motorcycle_004': {3:[127,188,149,211],4:[129,209,153,239],5:[140,244,180,281],6:[179,290,220,341],
                    7:[222,354,275,430]},
 'motorcycle_005': {5:[105,200,127,233],6:[108,237,138,276],7:[124,288,157,338],8:[153,365,207,425]},
 'motorcycle_006': {6:[101,205,119,230],7:[99,221,131,260],8:[89,252,126,304],9:[87,305,127,370],
                    10:[116,389,173,473]},
 'motorcycle_007': {7:[85,213,108,238],8:[85,221,110,254],9:[90,268,127,311],10:[106,310,153,365],
                    11:[168,395,230,480]},
 'motorcycle_008': {8:[79,193,104,227],9:[74,218,102,252],10:[76,239,107,275],11:[105,259,141,310],
                    12:[134,305,184,379],13:[183,394,249,480]},
 'motorcycle_009': {8:[108,182,129,207],9:[123,204,147,230],10:[142,219,169,252],11:[185,245,222,287],
                    12:[264,292,307,351],13:[359,387,418,462]},
 'motorcycle_010': {7:[130,206,147,224],8:[134,227,158,255],9:[155,253,177,283],
                    11:[264,293,305,316],12:[373,362,435,398]},
 'motorcycle_011': {5:[140,146,160,164],6:[161,169,183,192],7:[184,189,206,215],8:[199,208,228,243],
                    9:[231,242,261,277],10:[283,275,323,314],11:[417,326,478,403]},
 'motorcycle_012': {10:[13,207,34,233],11:[28,215,59,253],12:[53,249,91,305],13:[93,323,142,393],
                    14:[159,427,225,480]},
 'motorcycle_013': {12:[41,174,67,208],13:[81,219,110,262],14:[130,284,165,340],15:[209,409,267,480]},
 'motorcycle_014': {12:[50,142,70,161],13:[67,175,86,195],14:[104,205,126,233],15:[152,247,181,283],
                    16:[237,308,273,356],17:[358,402,416,480]},
 'motorcycle_015': {13:[97,173,118,195],14:[140,212,164,235],15:[202,258,232,298],16:[313,344,360,405]},
 'motorcycle_016': {17:[77,225,95,249],18:[103,248,132,284],19:[139,273,176,316],20:[186,322,233,385]},
}
IGNORES = {
 1:[[831,331,848,440]],
 2:[[488,405,612,480]],
 8:[[305,433,390,480]],
 9:[[273,450,342,480]],
 12:[[710,439,848,480]],
 13:[[522,436,596,480]],
}
FLAGS = {
 1:'Kiểm tra box/ID ô tô ở xa; liên tục với ảnh 2–4. Xe máy chở hàng: khoanh phần xe và hàng gắn xe nhìn thấy.',
 3:'Xe máy 003/004 vừa ló khỏi mái che: kiểm tra box phần xe và có nên dùng vùng bỏ qua cho mảnh quá nhỏ.',
 4:'Truck đầu kéo + container là một xe. Taxi 005 bắt đầu hiện ra. Đối chiếu xe máy 003/004.',
 6:'Ô tô 002 chỉ còn phần nóc ở mép dưới; kiểm tra phạm vi box. Xe máy 006 mới ló bên mái che.',
 7:'Kiểm tra nối xe máy 006/007 ở lề trái, và 010 bị taxi che. Xe máy 003 bị cắt mép dưới.',
 8:'Kiểm tra nhóm xe máy 006–010 và vùng xám rider-only ở mép dưới.',
 10:'Xe máy 010 bị taxi che gần hết: chưa gán box tại ảnh này; cần xác định phần xe nào còn nhìn thấy.',
 11:'Ô tô 003 chỉ còn nóc ở mép dưới. Xe máy 010 sau taxi bị che: kiểm tra box nháp nhỏ.',
 12:'Xe máy 014 ở xa sau mái che: kiểm tra có nhầm với 015 hay không. Mép phải dưới có mảnh bị cắt cần duyệt vùng xám.',
 14:'Bus 001 ở đường phía sau cây, khác làn chính, chỉ rõ ở một ảnh: kiểm tra loại xe và phạm vi box; không đủ để kết luận khả năng giữ ID bus.',
 17:'Xe máy 016 vừa ló khỏi mái che; đối chiếu với ảnh 18–20.',
}


def main():
    manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['interval_seconds'] == [80., 100.] and len(manifest['frames']) == 20
    for name in ['annotations-assistant-draft.json', 'tracking-assistant-draft.json']:
        if (DATA/name).exists():
            raise FileExistsError('Do not overwrite visual proposals or user work')
    identity = hashlib.sha256(json.dumps({'source':manifest['source_sha256'],
                 'interval':manifest['interval_seconds'], 'frames':manifest['frames']}, sort_keys=True).encode()).hexdigest()
    doc = dict(status='assistant_visual_draft_needs_user_review', classes=manifest['classes'],
               bbox_format='xyxy in original image pixels', dataset_sha256=identity,
               review_title='Đợt 3 · 01:20–01:40 · 20 ảnh kiểm tra thêm', preview_clip=manifest['preview_clip'],
               review_instructions='Nhãn box và ID nháp do trợ lý xem ảnh gốc, chưa được duyệt. Kiểm tra cả xe bị thiếu, loại xe, box, vùng xám và ID. Cùng xe ở nhiều ảnh phải dùng cùng ID. Chưa dùng đầu ra YOLO/ByteTrack làm GT.',
               annotation_origin='assistant manual visual proposals before running detector/tracker on this segment',
               inference_used_for_annotations=False, frames=[])
    for source in manifest['frames']:
        number=source['frame_id']; objects=[]
        for tid, boxes in TRACKS.items():
            if number not in boxes:
                continue
            cls=tid.rsplit('_',1)[0]
            objects.append(dict(id=f'f{number}_o{len(objects)+1}', **{'class':cls}, bbox=boxes[number],
                                track_id=tid, source='assistant_visual_draft_pending_review'))
        doc['frames'].append(dict(source, reviewed=False, objects=objects,
            ignored_regions=[dict(bbox=b,reason='Visual proposal: ambiguous edge fragment; review before scoring') for b in IGNORES.get(number,[])],
            review_notes=FLAGS.get(number,'Kiểm tra đầy đủ box và cùng ID giữa các ảnh; chưa duyệt.')))
    tracking=copy.deepcopy(doc); tracking['annotation_mode']='tracking'
    validate(tracking, tracking)
    detection=copy.deepcopy(doc)
    for f in detection['frames']:
        for o in f['objects']:
            o.pop('track_id')
    validate(detection, detection)
    for name,value in [('tracking-assistant-draft.json',tracking),('annotations-assistant-draft.json',detection)]:
        (DATA/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(frames=20, boxes=sum(len(f['objects']) for f in doc['frames']),
                         identities=len(TRACKS), reviewed=0, inference_used=False),ensure_ascii=False))


if __name__=='__main__': main()
