"""Freeze-first temporal validation: prepare context, predict, then score reviewed GT.

Prediction does not open annotation files. score refuses drafts/unreviewed frames.
"""
import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

from evaluate_manual_tracking import ROOT, read, write, sha256, score as score_metrics


def prepare(args):
    import av
    import cv2
    import numpy as np
    manifest=read(args.data/'manifest.json')
    protocol=read(args.data/'holdout-protocol.json')
    assert sha256(args.source)==manifest['source_sha256']==protocol['source_sha256_video']
    output=args.data/'context-5fps'
    output.mkdir(exist_ok=False)
    (output/'images').mkdir()
    start,end=manifest['interval_seconds']; rate=protocol['tracker_sample_fps']
    anchors={round(f['target_time_seconds'],7): f for f in manifest['frames']}
    frames=[]; first=None
    with av.open(str(args.source)) as container:
        for number,frame in enumerate(container.decode(video=0),1):
            if frame.time is None: raise ValueError('Missing presentation time')
            if first is None: first=frame.time
            second=frame.time-first; target=start+len(frames)/rate
            if second>=end or target>=end: break
            if second+1e-7<target: continue
            image=frame.to_ndarray(format='bgr24')
            anchor=anchors.get(round(target,7))
            if anchor:
                expected=cv2.imdecode(np.fromfile(args.data/anchor['image'],np.uint8),cv2.IMREAD_COLOR)
                assert anchor['source_frame_id_1based']==number
                assert abs(anchor['source_time_seconds']-second)<1e-7 and np.array_equal(expected,image)
            name=f'images/frame_{len(frames)+1:04d}.png'
            ok,png=cv2.imencode('.png',image); assert ok
            png.tofile(output/name)
            frames.append(dict(frame=len(frames)+1,anchor=anchor['frame_id'] if anchor else None,image=name,
                               source_time_seconds=second,source_frame_id_1based=number,image_sha256=sha256(output/name)))
    assert len(frames)==round((end-start)*rate) and sum(f['anchor'] is not None for f in frames)==20
    write(output/'manifest.json',dict(frames=frames,sample_fps=rate,scored_anchor_fps=1,
          source_sha256=manifest['source_sha256'],anchors_pixel_identical=True))
    print(json.dumps(dict(context_frames=len(frames),anchors=20,labels_read=False)))


def predict(args):
    import cv2
    import numpy as np
    import supervision as sv
    import torch
    from ultralytics import YOLO
    from trafficlens.ai.engine import TrackerFactory,CLASS_IDS,ID_CLASSES
    from aifix_overlay import patches

    protocol=read(args.data/'holdout-protocol.json')
    assert all(sha256(ROOT/k)==v for k,v in protocol['source_sha256'].items()), 'Frozen candidate changed'
    assert sha256(args.weights)==protocol['checkpoint_sha256']
    source=read(args.data/'context-5fps/manifest.json')
    assert source['sample_fps']==5 and source['anchors_pixel_identical']
    output=args.output or args.data/'holdout-predictions-v3'
    if output.exists() and any(output.iterdir()): raise FileExistsError('Use an empty prediction directory')
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2); cv2.setNumThreads(1)
    model=YOLO(str(args.weights))
    options=dict(imgsz=960,device='cpu',conf=.001,iou=.7,max_det=300,rect=True,verbose=False,classes=[2,3,5,7])
    first=cv2.imread(str(args.data/'context-5fps'/source['frames'][0]['image']))
    for _ in range(3): model.predict(first,**options)
    c=protocol['configuration']
    tracker=patches.LowFpsTrackerFactory(TrackerFactory(5,c['lost_seconds']),c['iou_buffer'],c['high_conf'],c['activation'],c['split']).create()
    byte_ids=[]; original=tracker.tracker.update

    def capture(detections,**kwargs):
        result=original(detections,**kwargs)
        byte_ids[:]=list(map(int,result.tracker_id))
        return result

    tracker.tracker.update=capture
    frames=[];raw=[];detection_ms=[];tracking_ms=[]
    for f in source['frames']:
        path=args.data/'context-5fps'/f['image']
        assert sha256(path)==f['image_sha256']
        image=cv2.imread(str(path)); assert image is not None
        started=time.perf_counter();result=model.predict(image,**options)[0]
        detection_ms.append((time.perf_counter()-started)*1000)
        predictions=[dict(**{'class':model.names[int(cls)]},confidence=float(conf),box=box)
                     for box,conf,cls in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist(),result.boxes.cls.tolist(),strict=True)]
        raw.append(dict(frame=f['frame'],anchor=f['anchor'],source_time_seconds=f['source_time_seconds'],predictions=predictions))
        selected=[p for p in predictions if p['confidence']>=c['detector_confidence']]
        detections=sv.Detections(xyxy=np.array([p['box'] for p in selected],np.float32).reshape(-1,4),
            confidence=np.array([p['confidence'] for p in selected],np.float32),
            class_id=np.array([CLASS_IDS[p['class']] for p in selected],dtype=int))
        patches.CURRENT_FRAME['image']=image
        started=time.perf_counter();tracked=tracker.update(detections,timestamp=f['source_time_seconds'])
        tracking_ms.append((time.perf_counter()-started)*1000)
        rows=[dict(track_id=int(tid),byte_id=byte_ids[i],box=list(map(float,box)),confidence=float(conf),
                   **{'class':ID_CLASSES[int(cls)]})
              for i,(box,conf,cls,tid) in enumerate(zip(tracked.xyxy,tracked.confidence,tracked.class_id,tracked.tracker_id,strict=True)) if tid>=0]
        frames.append(dict(frame=f['frame'],anchor=f['anchor'],source_time_seconds=f['source_time_seconds'],
                           tracker_inputs=len(selected),predictions=rows,input_cleanup_events=list(tracker.input_cleanup_events),
                           guard_events=list(tracker._guard.events) if len(tracked) else []))
        if len(frames)%10==0: print(f'Holdout prediction {len(frames)}/{len(source["frames"])}',flush=True)
    (output/'raw-detections.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw),encoding='utf-8')
    write(output/'predictions.json',dict(annotation_state='not_read_not_scored',candidate=protocol['candidate'],
        configuration=dict(c,tracker_input_frames=len(frames),scored_frames=20),
        all_frames=frames,frames=[dict(f,frame=f['anchor']) for f in frames if f['anchor']],
        holdout_protocol_sha256=sha256(args.data/'holdout-protocol.json'),source_sha256=protocol['source_sha256'],
        checkpoint_sha256=protocol['checkpoint_sha256'],raw_detection_sha256=sha256(output/'raw-detections.jsonl'),
        versions={x:importlib.metadata.version(x) for x in ['trackers','supervision','numpy','scipy','ultralytics','torch']},
        timing=dict(tracker_mean_ms=statistics.mean(tracking_ms),tracker_median_ms=statistics.median(tracking_ms),
                    detector_mean_ms=statistics.mean(detection_ms),scope='CPU 2 threads, 100 frames; separate detector/tracker timers exclude image IO'),
        notes=['Prediction ran without reading GT objects or using annotation coordinates.',
               'No quality metrics computed until UI review of all 20 frames is complete.']))
    print(json.dumps(dict(predicted_frames=len(frames),scored=False)),flush=True)


def require_review(data):
    from label_frames import validate
    if not (data/'tracking-user.json').exists():
        raise ValueError('Nhãn mới chưa được duyệt: mở http://127.0.0.1:8769 và kiểm tra đủ 20 ảnh.')
    reviewed=validate(read(data/'tracking-user.json'),read(data/'tracking-assistant-draft.json'))
    if not all(f['reviewed'] for f in reviewed['frames']):
        count=sum(f['reviewed'] for f in reviewed['frames'])
        raise ValueError(f'Mới duyệt {count}/20 ảnh. Chưa chấm điểm bằng nhãn nháp.')
    return reviewed


def score(args):
    reviewed=require_review(args.data)
    prediction_path=args.data/'holdout-predictions-v3/predictions.json'
    predicted=read(prediction_path)
    assert predicted['holdout_protocol_sha256']==sha256(args.data/'holdout-protocol.json')
    approval=args.data/'chat-approval.json'
    if approval.exists():
        record=read(approval)
        if record['approved_tracking_user_sha256']!=sha256(args.data/'tracking-user.json'):
            raise ValueError('Nhãn đã đổi sau khi xác nhận; cần duyệt lại phiên bản mới.')
        reviewed['approval_method']='user_explicit_chat_confirmation_after_review'
        reviewed['approval_record_sha256']=sha256(approval)
    else:
        reviewed['approval_method']='all_frames_reviewed_in_tracking_UI'
    reviewed['annotation_origin']='assistant manual visual proposals with user review/confirmation and any edits; not independently double annotated'
    detection=copy.deepcopy(reviewed);detection.pop('annotation_mode',None)
    for f in detection['frames']:
        for o in f['objects']: o.pop('track_id')

    def immutable_write(path,value):
        payload=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')
        if path.exists() and path.read_bytes()!=payload: raise FileExistsError('Final labels already exist with another revision')
        path.write_bytes(payload)

    immutable_write(args.data/'final-annotations.json',detection)
    reviewed['detection_annotation_sha256']=sha256(args.data/'final-annotations.json')
    immutable_write(args.data/'final-tracking-annotations.json',reviewed)
    output=args.data/'evaluation-v3';output.mkdir(exist_ok=True)
    replay=dict(predicted,annotation_sha256=sha256(args.data/'final-tracking-annotations.json'),
                detection_annotation_sha256=sha256(args.data/'final-annotations.json'),
                prediction_cache_sha256=sha256(prediction_path),annotation_state='user_reviewed')
    replay.pop('all_frames')
    write(output/'replay.json',replay)
    score_metrics(SimpleNamespace(data=args.data,output=output))
    subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).with_name('audit_manual_tracking.py')),
                    '--output',str(output)],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','predict','score'])
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        {'prepare':prepare,'predict':predict,'score':score}[args.phase](args)
    except ValueError as exc:
        parser.exit(2,str(exc)+'\n')


if __name__=='__main__': main()
