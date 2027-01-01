"""Frozen round3/round4 regression on two local UA-DETRAC sequences.

Same source frames and raw YOLO cache, operating at 5 FPS. Only car/van and
bus are scored. No tuning, GT changes, services or database operations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import importlib.metadata
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parent
sys.path.insert(0,str(ROOT/'scripts/detector_eval'))
from evaluate_yolov8n import load_sequence, ignored, sha256, iou

SEQUENCES=('MVI_20011','MVI_20032')
SCORED_CLASSES=('car','bus')
SOURCES=('trafficlens/ai/engine.py','scripts/aifix/aifix_overlay/patches.py',
         'trafficlens/ai/tracking_guard.py','trafficlens/ai/continuity.py','trafficlens/ai/tracking_inputs.py')


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def write(path,data): path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def sampled_numbers(numbers,source_fps=25,sample_fps=5):
    """First source frame at/after k/sample_fps from source frame 1, t=0."""
    if not 0 < sample_fps <= source_fps: raise ValueError('Invalid sample rate')
    next_target=0.;result=[]
    for number in numbers:
        seconds=(number-1)/source_fps
        if seconds+1e-8>=next_target:
            result.append(number);next_target+=1/sample_fps
    return result


def prepare(args):
    import cv2
    import numpy as np
    out=args.output
    if out.exists(): raise FileExistsError('Use a new benchmark directory')
    out.mkdir(parents=True)
    previous=ROOT/'data/detection-labeling/dot3-0060-0080'
    variants={}
    for name,folder,conf in [('v3','tracking-round3',.25),('v4','tracking-round4-final',.1)]:
        run=previous/folder;meta=read(run/'replay.json');runtime=out/'runtime'/name
        # Copy only Python sources; there are no environment files or credentials.
        for package,origin in [('trafficlens',ROOT/'trafficlens'),('aifix_overlay',ROOT/'scripts/aifix/aifix_overlay')]:
            for path in origin.rglob('*.py'):
                if '__pycache__' in path.parts: continue
                target=runtime/package/path.relative_to(origin)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        source_hashes={}
        for relative in SOURCES:
            frozen=run/'source-snapshot'/relative
            assert sha256(frozen)==meta['source_sha256'][relative]
            destination=runtime/relative.replace('scripts/aifix/','')
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(frozen,destination)
            source_hashes[relative]=sha256(destination)
        variants[name]=dict(input_confidence=conf,source_sha256=source_hashes,
             runtime_python_sha256={p.relative_to(runtime).as_posix():sha256(p) for p in sorted(runtime.rglob('*.py'))},
             source_run=str(run.relative_to(ROOT)),checkpoint_sha256=meta['checkpoint_sha256'],
             name='ByteTrack + BIoU + ID guard + cross-class duplicate filter'+(' + gated weak recovery + crop continuity' if name=='v4' else ''))
    assert variants['v3']['checkpoint_sha256']==variants['v4']['checkpoint_sha256']==sha256(args.weights)
    sequences={}
    for name in SEQUENCES:
        folder=args.raw/name
        frames,regions,images=load_sequence(folder)
        numbers=sorted(frames)
        assert numbers==list(range(1,len(images)+1))
        identity_class={}
        for number,targets in frames.items():
            ids=[g['id'] for g in targets]
            assert len(ids)==len(set(ids)), 'Duplicate GT identity in source frame'
            for g in targets:
                assert np.isfinite(g['box']).all() and g['box'][2]>g['box'][0] and g['box'][3]>g['box'][1]
                assert identity_class.setdefault(g['id'],g['class'])==g['class']
        selected=sampled_numbers(numbers)
        samples=[]
        for k,number in enumerate(selected,1):
            image=folder/f'img{number:05d}.jpg'
            pixels=cv2.imdecode(np.fromfile(image,np.uint8),cv2.IMREAD_COLOR)
            assert pixels is not None and pixels.shape[:2]==(540,960)
            samples.append(dict(frame=k,source_frame=number,source_seconds=(number-1)/25,
                                image=f'{name}/{image.name}',image_sha256=sha256(image),
                                targets=[g for g in frames[number] if g['class'] in SCORED_CLASSES]))
        sequences[name]=dict(total_source_frames=len(images),selected_frames=len(samples),
                             width=960,height=540,ignored_regions=regions,samples=samples,
                             xml_sha256=sha256(folder/(name+'.xml')),
                             all_source_box_types=dict(Counter(g['raw_type'] for f in frames.values() for g in f)),
                             source_IDs=len(identity_class),scored_IDs_before_ignore=len({g['id'] for f in samples for g in f['targets']}))
    write(out/'protocol.json',dict(status='frozen_before_inference',source_fps=25,source_fps_basis='project scripts/eval/eval_common.py VIDEO_FPS=25; JPGs do not carry PTS',
          sample_fps=5,sample_rule='first source frame at/after each 0.2s from source frame 1 at t=0',
          sequences=sequences,variants=variants,scored_classes=SCORED_CLASSES,
          tracker_input_classes=['car','bus','motorcycle','truck'],checkpoint_sha256=sha256(args.weights),
          detector_options=dict(imgsz=960,conf=.001,iou=.7,max_det=300,rect=True,classes=[2,3,5,7]),
          tracker_settings=dict(fps=5,lost_seconds=3,iou_buffer=.5,high_conf=.3,activation=.25,split=.8),
          ignored_policy='GT and output predictions >=50% inside one source ignored rectangle excluded after tracking',
          notes=['Original XML unchanged; car+van map to car; only car/bus outputs are scored.',
                 'Four vehicle classes enter tracker as in dot3 protocol; truck/motorcycle GT/output are not scored.',
                 'Variants run in fresh processes with frozen source snapshots and a shared raw detection cache.',
                 'Local two-sequence subset with known missing/unmatched GT and ignored-boundary issues; not official UA-DETRAC benchmark.',
                 'No new GT review or parameter tuning on these sequences in this experiment.']))
    print(json.dumps({s:d['selected_frames'] for s,d in sequences.items()}))


def verify_sources(out,variant):
    p=read(out/'protocol.json');runtime=out/'runtime'/variant
    for relative,digest in p['variants'][variant]['runtime_python_sha256'].items():
        assert sha256(runtime/relative.replace('\\','/'))==digest, 'Frozen runtime changed'
    return p,runtime


def detect(args):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    p=read(args.output/'protocol.json')
    assert sha256(args.weights)==p['checkpoint_sha256']
    destination=args.output/'raw-detections.jsonl'
    if destination.exists(): raise FileExistsError(destination)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    model=YOLO(str(args.weights))
    options=dict(p['detector_options'],device='cpu',verbose=False)
    first=p['sequences'][SEQUENCES[0]]['samples'][0]
    image=cv2.imread(str(args.raw/first['image']))
    for _ in range(3): model.predict(image,**options)
    records=[];timing=[]
    for name,seq in p['sequences'].items():
        assert sha256(args.raw/name/(name+'.xml'))==seq['xml_sha256']
        for f in seq['samples']:
            image_path=args.raw/f['image'];assert sha256(image_path)==f['image_sha256']
            image=cv2.imread(str(image_path));assert image is not None
            start=time.perf_counter();result=model.predict(image,**options)[0]
            timing.append((time.perf_counter()-start)*1000)
            detections=[dict(**{'class':model.names[int(c)]},confidence=float(conf),box=box)
                        for box,conf,c in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist(),result.boxes.cls.tolist(),strict=True)]
            records.append(dict(sequence=name,frame=f['frame'],source_frame=f['source_frame'],
                                source_seconds=f['source_seconds'],predictions=detections))
            if len(records)%20==0: print(f'Detected {len(records)}/221',flush=True)
    destination.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
    write(args.output/'detector-provenance.json',dict(protocol_sha256=sha256(args.output/'protocol.json'),
          raw_cache_sha256=sha256(destination),checkpoint_sha256=p['checkpoint_sha256'],frames=len(records),
          versions={x:importlib.metadata.version(x) for x in ['torch','ultralytics','numpy']},
          detector_mean_ms=statistics.mean(timing),scope='CPU batch1, 2 threads, 3 warmups; excludes image IO'))
    print(json.dumps(dict(detected=len(records),raw_cache_sha256=sha256(destination))),flush=True)


def replay(args):
    import cv2
    import numpy as np
    p,runtime=verify_sources(args.output,args.variant)
    sys.path[:0]=[str(runtime)]
    from trafficlens.ai.engine import TrackerFactory,CLASS_IDS,ID_CLASSES
    from aifix_overlay import patches
    import supervision as sv
    assert Path(patches.__file__).resolve().is_relative_to(runtime.resolve())
    for package in ['trafficlens.ai.engine','trafficlens.ai.tracking_guard','trafficlens.ai.tracking_inputs']:
        assert Path(sys.modules[package].__file__).resolve().is_relative_to(runtime.resolve())
    provenance=read(args.output/'detector-provenance.json')
    cache=args.output/'raw-detections.jsonl'
    assert sha256(cache)==provenance['raw_cache_sha256'] and provenance['protocol_sha256']==sha256(args.output/'protocol.json')
    destination=args.output/f'replay-{args.variant}.json'
    if destination.exists(): raise FileExistsError(destination)
    raw=defaultdict(dict)
    for line in cache.read_text(encoding='utf-8').splitlines():
        row=json.loads(line);assert row['frame'] not in raw[row['sequence']]
        raw[row['sequence']][row['frame']]=row
    result={};times=[];cv2.setNumThreads(1)
    for name,seq in p['sequences'].items():
        settings=p['tracker_settings']
        tracker=patches.LowFpsTrackerFactory(TrackerFactory(5,3.),.5,.3,.25,.8).create()
        inner_ids=[];original=tracker.tracker.update

        def capture(detections,**kwargs):
            value=original(detections,**kwargs);inner_ids[:]=list(map(int,value.tracker_id));return value

        tracker.tracker.update=capture
        frames=[]
        for f in seq['samples']:
            row=raw[name][f['frame']]
            assert row['source_frame']==f['source_frame'] and row['source_seconds']==f['source_seconds']
            image_path=args.raw/f['image'];assert sha256(image_path)==f['image_sha256']
            image=cv2.imread(str(image_path));assert image is not None
            selected=[d for d in row['predictions'] if d['confidence']>=p['variants'][args.variant]['input_confidence']]
            det=sv.Detections(xyxy=np.array([d['box'] for d in selected],np.float32).reshape(-1,4),
                 confidence=np.array([d['confidence'] for d in selected],np.float32),
                 class_id=np.array([CLASS_IDS[d['class']] for d in selected],dtype=int))
            patches.CURRENT_FRAME['image']=image
            started=time.perf_counter();tracked=tracker.update(det,timestamp=f['source_seconds']);times.append((time.perf_counter()-started)*1000)
            predictions=[dict(track_id=int(tid),byte_id=inner_ids[i],**{'class':ID_CLASSES[int(cls)]},
                              confidence=float(conf),box=list(map(float,box)))
                         for i,(box,conf,cls,tid) in enumerate(zip(tracked.xyxy,tracked.confidence,tracked.class_id,tracked.tracker_id,strict=True)) if tid>=0]
            assert len({x['track_id'] for x in predictions})==len(predictions)
            frames.append(dict(frame=f['frame'],source_frame=f['source_frame'],source_seconds=f['source_seconds'],
                               predictions=predictions,tracker_input_count=len(selected),
                               cleanup_events=list(tracker.input_cleanup_events),
                               weak_recovery_events=list(getattr(tracker,'weak_recovery_events',[])),
                               guard_events=list(tracker._guard.events) if len(tracked) else []))
        result[name]=frames
        print(f'Replayed {args.variant} {name}: {len(frames)}',flush=True)
    write(destination,dict(variant=args.variant,protocol_sha256=sha256(args.output/'protocol.json'),
         detector_cache_sha256=sha256(cache),configuration=p['variants'][args.variant],sequences=result,
         timing=dict(mean_tracker_ms=statistics.mean(times),median_tracker_ms=statistics.median(times),frames=len(times),
                     scope='one CPU replay; tracker+guard+filters, excludes detection and image IO'),
         versions={x:importlib.metadata.version(x) for x in ['trackers','supervision','numpy','scipy']}))


def mot_row(frame,tid,box,conf=1):
    x,y,r,b=box;return [frame,tid,x,y,r-x,b-y,conf,1,1,-1]


def compare_replays(args):
    for variant in ['v3','v4']:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'replay','--variant',variant,
                        '--raw',str(args.raw),'--output',str(args.output)],check=True)


def score(args):
    import numpy as np
    sys.path.insert(0,str(ROOT/'data/tracking-eval-runtime'))
    import trackeval
    p=read(args.output/'protocol.json');all_rows=[];scoring_info={}
    for scope in ['vehicles_all','car','bus']:
        mot=args.output/'trackeval'/scope;seq_info={};excluded={}
        for name,seq in p['sequences'].items():
            selected=[];gt_removed=0
            for f in seq['samples']:
                eligible=[g for g in f['targets'] if scope=='vehicles_all' or g['class']==scope]
                kept=[g for g in eligible if not ignored(g['box'],seq['ignored_regions'])]
                gt_removed+=len(eligible)-len(kept);selected.append((f,kept))
            gt_dir=mot/'gt'/name/'gt';gt_dir.mkdir(parents=True,exist_ok=True)
            with (gt_dir/'gt.txt').open('w',newline='',encoding='utf-8') as h:
                writer=csv.writer(h)
                for f,targets in selected:
                    for g in targets: writer.writerow(mot_row(f['frame'],g['id'],g['box']))
            (gt_dir.parent/'seqinfo.ini').write_text(f'[Sequence]\nname={name}\nimDir=img1\nframeRate=5\nseqLength={len(selected)}\nimWidth=960\nimHeight=540\nimExt=.jpg\n',encoding='utf-8')
            seq_info[name]=len(selected);excluded[name]={'GT_ignored':gt_removed}
        for variant in ['v3','v4']:
            run=read(args.output/f'replay-{variant}.json')
            assert run['protocol_sha256']==sha256(args.output/'protocol.json')
            folder=mot/'trackers'/variant/'data';folder.mkdir(parents=True,exist_ok=True)
            for name,frames in run['sequences'].items():
                assert len(frames)==seq_info[name]
                filtered=0;outside_scope=0
                with (folder/f'{name}.txt').open('w',newline='',encoding='utf-8') as h:
                    writer=csv.writer(h)
                    for f in frames:
                        for d in f['predictions']:
                            if d['class'] not in SCORED_CLASSES or (scope!='vehicles_all' and d['class']!=scope):
                                outside_scope+=1;continue
                            if ignored(d['box'],p['sequences'][name]['ignored_regions']):
                                filtered+=1;continue
                            writer.writerow(mot_row(f['frame'],d['track_id']+1,d['box'],d['confidence']))
                excluded[name][variant]=dict(output_ignored=filtered,output_outside_scope=outside_scope)
        ec={**trackeval.Evaluator.get_default_eval_config(),'USE_PARALLEL':False,'PRINT_RESULTS':False,
            'PRINT_CONFIG':False,'TIME_PROGRESS':False,'OUTPUT_SUMMARY':True,'OUTPUT_DETAILED':True,'PLOT_CURVES':False}
        dc={**trackeval.datasets.MotChallenge2DBox.get_default_dataset_config(),'GT_FOLDER':str(mot/'gt'),
            'TRACKERS_FOLDER':str(mot/'trackers'),'TRACKERS_TO_EVAL':['v3','v4'],'SKIP_SPLIT_FOL':True,
            'DO_PREPROC':False,'SEQ_INFO':seq_info,'PRINT_CONFIG':False}
        metrics=[trackeval.metrics.HOTA(),trackeval.metrics.CLEAR({'PRINT_CONFIG':False}),trackeval.metrics.Identity({'PRINT_CONFIG':False})]
        raw,messages=trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)],metrics)
        fields={'HOTA':['HOTA','DetA','AssA','LocA'],'CLEAR':['MOTA','IDSW','Frag','CLR_TP','CLR_FP','CLR_FN','CLR_Pr','CLR_Re'],
                'Identity':['IDF1','IDP','IDR','IDTP','IDFP','IDFN'],'Count':['Dets','GT_Dets','IDs','GT_IDs']}
        for variant in ['v3','v4']:
            assert messages['MotChallenge2DBox'][variant]=='Success'
            for name in [*SEQUENCES,'COMBINED_SEQ']:
                values=raw['MotChallenge2DBox'][variant][name]['pedestrian']
                row=dict(variant=variant,scope=scope,sequence=name)
                for family,names in fields.items():
                    for field in names:
                        v=values[family][field];row[field]=float(np.mean(v)) if hasattr(v,'__len__') else float(v)
                all_rows.append(row)
        scoring_info[scope]=excluded
    write(args.output/'metrics.json',dict(rows=all_rows,ignored=scoring_info,trackeval_version=importlib.metadata.version('trackeval'),
          protocol_sha256=sha256(args.output/'protocol.json'),raw_cache_sha256=sha256(args.output/'raw-detections.jsonl'),
          scorer_sha256=sha256(Path(__file__)),metric_sha256={type(m).__name__:sha256(Path(sys.modules[type(m).__module__].__file__)) for m in metrics},
          notes=['COMBINED_SEQ combines the two source sequences within each scope; scopes must not be added together.',
                 'vehicles_all is class-agnostic car/bus tracking; per-class rows require the right output class.',
                 'HOTA mean over alpha .05:.05:.95; CLEAR/Identity IoU .5; metrics stored as fractions.',
                 'No parameter tuning or GT editing performed for this two-sequence comparison.']))
    with (args.output/'metrics.csv').open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    print(json.dumps([r for r in all_rows if r['scope']=='vehicles_all'],indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','detect','replay','compare-replays','score'])
    parser.add_argument('--raw',type=Path,default=REPO/'tools/annotation/work/raw')
    parser.add_argument('--weights',type=Path,default=ROOT/'data/yolov8n-kaggle-20261231/yolov8n.pt')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--variant',choices=['v3','v4'])
    args=parser.parse_args()
    if args.phase=='replay' and args.variant is None: parser.error('replay requires --variant')
    {'prepare':prepare,'detect':detect,'replay':replay,'compare-replays':compare_replays,'score':score}[args.phase](args)


if __name__=='__main__':main()
