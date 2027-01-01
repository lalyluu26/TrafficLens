"""Reproduce TrackEval CLEAR matches and create a read-only local UA viewer."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from urllib.parse import quote

from compare_ua_tracking import SEQUENCES,SCORED_CLASSES,read,write,ignored,sha256
from audit_manual_tracking import audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--raw',type=Path,required=True)
    args=parser.parse_args();p=read(args.output/'protocol.json');metrics=read(args.output/'metrics.json')
    results={};viewer={}
    for name,seq in p['sequences'].items():
        rows=[]
        for f in seq['samples']:
            targets=[dict(track_id=str(g['id']),**{'class':g['class']},bbox=g['box'])
                     for g in f['targets'] if not ignored(g['box'],seq['ignored_regions'])]
            rows.append(dict(frame=f['frame'],source_frame=f['source_frame'],source_seconds=f['source_seconds'],
                             image=quote(os.path.relpath(args.raw/f['image'],args.output).replace('\\','/'),safe='/'),
                             gt=targets,ignored=seq['ignored_regions'],variants={}))
        viewer[name]=rows
    for variant in ['v3','v4']:
        run=read(args.output/f'replay-{variant}.json');results[variant]={}
        for name in SEQUENCES:
            result_frames=[]
            for f,r in zip(viewer[name],run['sequences'][name],strict=True):
                assert f['frame']==r['frame']
                predictions=[d for d in r['predictions'] if d['class'] in SCORED_CLASSES
                             and not ignored(d['box'],p['sequences'][name]['ignored_regions'])]
                result_frames.append(dict(frame=f['frame'],gt=f['gt'],predictions=predictions))
            audits={}
            for scope in ['vehicles_all','car','bus']:
                frames=[dict(f,gt=[g for g in f['gt'] if scope=='vehicles_all' or g['class']==scope],
                             predictions=[d for d in f['predictions'] if scope=='vehicles_all' or d['class']==scope]) for f in result_frames]
                checked=audit(frames)
                official=next(r for r in metrics['rows'] if r['variant']==variant and r['sequence']==name and r['scope']==scope)
                assert checked['counts']=={key:int(official['IDSW' if key=='IDSW' else 'CLR_'+key]) for key in ['TP','FP','FN','IDSW']}, (variant,name,scope,checked['counts'])
                audits[scope]=checked
            results[variant][name]=audits
            switches=defaultdict(list)
            for s in audits['vehicles_all']['switches']:switches[s['frame']].append(s)
            for v,f in zip(viewer[name],result_frames,strict=True):
                v['variants'][variant]=dict(predictions=f['predictions'],switches=switches[f['frame']])
    write(args.output/'identity-audit.json',results)
    template=Path(__file__).with_name('ua_tracking_review.html').read_text(encoding='utf-8')
    (args.output/'review.html').write_text(template.replace('__DATA__',json.dumps(viewer,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')
    write(args.output/'audit-verification.json',dict(status='PASS',comparisons=12,
        reproduced_fields=['CLEAR TP','CLEAR FP','CLEAR FN','IDSW'],scopes=['vehicles_all','car','bus'],
        sequences=SEQUENCES,variants=['v3','v4'],scorer_sha256=sha256(Path(__file__))))
    print('PASS: 12 sequence/scope/variant CLEAR comparisons; read-only viewer saved')


if __name__=='__main__':main()
