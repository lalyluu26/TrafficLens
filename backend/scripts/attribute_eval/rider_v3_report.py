"""Summarize saved camera-1 rider-v3 results without model calls."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('performance_logs/rider-v3-camera1-3fps'))
    args = parser.parse_args();out = args.directory
    before = json.loads((out/'before-replay.json').read_bytes())
    after = json.loads((out/'after-replay.json').read_bytes())
    deployed = json.loads((out/'deployed-replay.json').read_bytes())
    assert deployed['summary'] == after['summary']
    for a,b in zip(deployed['tracks'],after['tracks'],strict=True):
        assert a['id'] == b['id']
        for key in ('shirtColor','helmetStatus'):
            assert [p.get(key) for p in a['attributes']['people']] == [p.get(key) for p in b['attributes']['people']]
    cohort = json.loads((out/'method-cohort.json').read_bytes())
    audit = json.loads((out/'count-audit.json').read_bytes())
    metrics = json.loads((out/'comparison.json').read_bytes())
    measured = json.loads((out/'measured-comparison.json').read_bytes()) if (out/'measured-comparison.json').exists() else None
    old = {t['id']:t for t in before['tracks']}
    assert set(before['observations']) == set(after['observations'])
    for key,p in before['observations'].items():
        for attr in ('helmetStatus','helmetColor','helmetColorHsv','helmetColorClip'):
            assert p.get(attr) == after['observations'][key].get(attr), (key,attr)
    for name,h in json.loads((out/'unchanged-hashes.json').read_bytes()).items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == h, name
    transitions = Counter()
    detail = []
    for t in after['tracks']:
        a=t['attributes'];b=old[t['id']]['attributes'];e=a.get('countEvidence',{})
        assert b.get('count') is None or a.get('count') == b['count'], 'A prior count changed'
        transitions[b.get('countReason','known'),a.get('countReason','known')] += 1
        detail.append(dict(trackId=t['id'],actualFrames=t['frames'],retainedFrames=a['frames'],
            beforeCount=b.get('count'),afterCount=a.get('count'),beforeReason=b.get('countReason'),
            afterReason=a.get('countReason'),usableFrames=e.get('usableFrames'),
            agreeingFrames=e.get('agreeingFrames'),coverage=e.get('coverage'),supportFraction=e.get('supportFraction')))
    frame_states=Counter();partial_reasons=Counter()
    for row in after['views']:
        if row['trackId'] not in old:continue
        e=row['view']['countEvidence'];frame_states[e['state']] += 1
        if e['state']=='partial':partial_reasons[e['reason']] += 1
    with (out/'count-by-track.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(detail[0]));writer.writeheader();writer.writerows(detail)
    with (out/'method-by-person.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','observations','hsv','clip','combined','selective']);writer.writeheader()
        writer.writerows(dict(id=r['id'],observations=len(r['keys']),**{m:r[m] for m in ('hsv','clip','combined','selective')}) for r in cohort)
    contribution=dict(clipAddsOverHSV=[r['id'] for r in cohort if r['combined'] is not None and r['hsv'] is None],
        combinedAbstainsOnHSV=[r['id'] for r in cohort if r['combined'] is None and r['hsv'] is not None],
        selectiveDiffers=[r['id'] for r in cohort if r['selective'] != r['combined']])
    diagnostic=dict(frameStates=frame_states,partialReasons=partial_reasons,methodContribution=contribution,
        deployment=dict(selectiveShirtClipDefault=False,summary=deployed['summary'],
                        clipRegions=sum(map(len,deployed['requests'])),reason='Timing did not establish a gain'),
        countTransitions=[dict(before=a,after=b,tracks=n) for (a,b),n in transitions.items()],
        checks=dict(trackingAndFPSHashesUnchanged=True,helmetReadingsUnchanged=True,oldCountPredictionsPreserved=True),
        note='Counts of predictions, not accuracy. Visual observations do not constitute independent ground truth.')
    (out/'diagnosis.json').write_text(json.dumps(diagnostic,indent=2))
    paths=['backend/trafficlens/ai/riders.py','backend/trafficlens/pipeline/riders.py','backend/trafficlens/ai/engine.py']
    (out/'final-code-hashes.json').write_text(json.dumps({name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in paths},indent=2))
    lines=['# Đếm người và chi phí thuộc tính trên camera 1','',
        'Phạm vi cố định 60 frame trong 20 giây ở 3 FPS. Dùng lại detection, ID Tracking, ảnh nguồn và điểm HSV/CLIP tương thích theo hash pixel. Không gọi YOLO, không chạy Tracking. Prompt và kết quả từng vùng đầu/mũ được đối chiếu giữ nguyên. Không đổi FPS mặc định. Cách đếm mới được áp dụng, còn HSV chính chỉ giữ ở chế độ thử nghiệm (selective_shirt_clip mặc định false) vì chưa chứng minh tăng tốc.','',
        '37 track thiếu dữ liệu gồm 25 track không có frame liên kết người hợp lệ và 12 track chỉ có một frame. Số frame thực tế của nhóm này từ 2 đến 17; chỉ 8 track có đúng hai frame. Việc không phát hiện được người gần xe khác với một quan sát đủ bằng chứng về số người. Lịch sử cũ còn bị giới hạn 36 quan sát, ví dụ track 10 có 59 frame thực tế.','',
        'Mẫu số cũ gồm toàn bộ lịch sử, kể cả frame không có người liên kết. Bản mới chỉ dùng frame có bằng chứng đủ điều kiện, lưu riêng tỷ lệ frame có bằng chứng. Giữ ngưỡng đồng thuận 60%, ít nhất hai frame, kiểm tra một-một, thời gian liên tục và từ chối khi có số người lớn hơn chưa giải quyết. Frame mơ hồ, người bị cắt biên, liên kết yếu hoặc còn ứng viên chưa ghép không xác nhận tổng số.','',
        '| Chỉ số dự đoán | Trước | Sau |','|---|---:|---:|']
    for title,key in [('Track xe máy','motorcycleTracks'),('Track có số người','countKnownTracks'),('Bản ghi người','people'),('Người có màu áo','shirtKnownPeople'),('Người có trạng thái mũ','helmetKnownPeople')]:
        lines.append(f"| {title} | {before['summary'][key]} | {after['summary'][key]} |")
    lines += ['', 'Bốn dự đoán số người cũ đều được giữ. Có thêm 12 dự đoán, toàn bộ là một người. Đây là tăng số kết luận, chưa có nhãn chuẩn để đánh giá độ chính xác hay phát hiện đếm thiếu hành khách. Xem `count-by-track.csv` cho từng track.','',
        'Rà soát hình học tìm được năm ứng viên vượt các ràng buộc riêng lẻ nhưng không đạt điểm ghép 0,62 (khoảng 0,51–0,60); ảnh có vẻ là người ngồi xe. Một trường hợp điểm cao bị loại vì ghép mơ hồ. Chưa nới ngưỡng hình học: các ứng viên đơn lẻ/yếu chưa đủ xác nhận tổng số hoặc phân biệt người ở xe bên cạnh. `association-review.png` và `count-audit.json` giữ bằng chứng, không dùng như nhãn chuẩn.','',
        '| Phương pháp trên cùng 22 bản ghi người | Có dự đoán áo |','|---|---:|']
    for title,key in [('HSV độc lập','hsv'),('CLIP độc lập','clip'),('Kết hợp trước','combined'),('HSV chính, CLIP chọn lọc','selective')]:
        lines.append(f"| {title} | {sum(r[key] is not None for r in cohort)} |")
    lines += ['', 'Hai phương pháp không cho cùng tập kết quả. CLIP bổ sung áo xanh lá cho bản ghi 6:0 mà HSV chưa đủ bằng chứng; kết hợp giữ unknown ở 36:0 khi HSV nghiêng trắng và CLIP lặp nhãn khác. Tám kết quả của nhánh chọn lọc trùng kết hợp trên tập này. Không có kết luận phương pháp nào chính xác hơn. Xem `method-by-person.csv` và `method-cohort.json` để kiểm tra cùng quan sát.','',
        'HSV tính trước. Chỉ bỏ CLIP lặp lại cho màu có sắc mạnh, nhất quán theo thời gian và có lượt kiểm tra CLIP không mâu thuẫn. Màu trung tính, nhiều người, hình học đổi, HSV yếu hoặc mâu thuẫn vẫn gọi CLIP; nếu lượt kiểm tra cùng batch mâu thuẫn thì xử lý cả crop đã tạm hoãn. Không điều chỉnh ngưỡng nhận diện màu.','',
        '| Số vùng gọi CLIP trong thử nghiệm HSV chính | Trước | Thử nghiệm |','|---|---:|---:|']
    for title,key in [('Áo','shirt'),('Đầu, giữ nguyên','head')]:lines.append(f"| {title} | {metrics['encodedRegions']['before'][key]} | {metrics['encodedRegions']['after'][key]} |")
    if measured:
        lines += ['', 'Cấu hình mặc định đã chốt giữ đủ 143 crop CLIP (78 áo, 65 đầu); dự đoán số người/màu áo khớp bảng trên. Dữ liệu mặc định được xác minh bằng cache trong `deployed-replay.json`. Thời gian bên dưới chỉ đối chứng nhánh HSV chính thử nghiệm.','',
                  '| Chi phí, trung vị hai lượt | Trước | Thử nghiệm |','|---|---:|---:|']
        for title,key in [('Thời gian thuộc tính (giây)','attributeSeconds'),('Trong đó CLIP (giây)','modelSeconds'),('CPU CLIP (giây CPU)','modelCPUSeconds')]:
            values=[median(t[key] for t in measured['timings'][v]) for v in ('before','after')]
            lines.append(f'| {title} | {values[0]:.3f} | {values[1]:.3f} |')
        ranges=[(min(t['attributeSeconds'] for t in measured['timings'][v]),max(t['attributeSeconds'] for t in measured['timings'][v])) for v in ('before','after')]
        lines += ['', f'Khoảng thời gian hai lượt trước {ranges[0][0]:.3f}–{ranges[0][1]:.3f} giây, sau {ranges[1][0]:.3f}–{ranges[1][1]:.3f} giây.']
        lines += ['', 'Đo bằng CLIP hiện có trên chính các crop cache, chỉ mã hóa lại để tính chi phí; quyết định dự đoán vẫn dùng điểm đã lưu. Thứ tự trước/sau/sau/trước, sau warm-up; container giới hạn hai CPU và RAM 4 GiB. Không gồm tải model, chuẩn bị ảnh nguồn, đọc ghi ảnh, truyền mạng hoặc toàn ứng dụng. Chỉ giảm 5/143 vùng CLIP vì giữ nguyên mũ và các ca màu khó. Dao động lớn, chưa chứng minh nhánh HSV chính nhanh hơn; không suy rộng từ đoạn ngắn này.']
    else:
        lines += ['', 'Chưa đo model thật trong báo cáo này. Thời gian lookup cache không đại diện chi phí CLIP; không dùng để tuyên bố tăng tốc.']
    (out/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(countKnown=after['summary']['countKnownTracks'],frameStates=frame_states,methodContribution=contribution,measuredModel=bool(measured))))


if __name__=='__main__':main()
