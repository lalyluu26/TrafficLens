"""Freeze candidate and prepare a temporal holdout without approving its labels."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/detection-labeling/dot3-0080-0100'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    previous=ROOT/'data/detection-labeling/dot3-0060-0080'
    development=json.loads((previous/'manifest.json').read_text(encoding='utf-8'))
    candidate=json.loads((previous/'tracking-round3/replay.json').read_text(encoding='utf-8'))
    assert development['source_sha256']==manifest['source_sha256']
    assert development['interval_seconds'][1]<=manifest['interval_seconds'][0]
    source_hashes={k:v for k,v in candidate['source_sha256'].items() if k.startswith('trafficlens/') or k.endswith('/patches.py')}
    for key,value in source_hashes.items():
        assert sha(ROOT/key)==value, 'Candidate changed since round3'
    protocol=dict(candidate='round3-crossclass-duplicate-filter',status='frozen_before_holdout_inference',
        configuration=candidate['configuration'],source_sha256=source_hashes,
        checkpoint_sha256=candidate['checkpoint_sha256'],development_interval=development['interval_seconds'],
        holdout_interval=manifest['interval_seconds'],source_sha256_video=manifest['source_sha256'],
        candidate_frozen_before_prediction=True,gt_status='manual_visual_draft_pending_user_review',
        scored_frames=20,tracker_sample_fps=5,scored_sample_fps=1,
        annotation_draft_sha256=sha(DATA/'tracking-assistant-draft.json'),
        limitations=['Temporal nonoverlap only: same video, camera and possibly vehicles; not a new-camera independent test.',
                     'No official score until the new labels are reviewed. Assistant visual GT has not been double annotated.',
                     'If tuned on this segment later, it becomes development data and another holdout is needed.'])
    path=DATA/'holdout-protocol.json'
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    for key in source_hashes:
        target=DATA/'frozen-candidate'/key
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/key,target)
    (DATA/'run-tracking-labeling.cmd').write_text('@echo off\ncd /d "%~dp0"\n"..\\..\\..\\.venv\\Scripts\\python.exe" "..\\..\\..\\scripts\\detector_eval\\label_frames.py" --data . --mode tracking --port 8769\npause\n',encoding='utf-8')
    (DATA/'score-reviewed-tracking.cmd').write_text('@echo off\ncd /d "%~dp0"\n"..\\..\\..\\.venv\\Scripts\\python.exe" -X utf8 "..\\..\\..\\scripts\\tracking_eval\\evaluate_tracking_holdout.py" score --data .\npause\n',encoding='utf-8')
    print(json.dumps(dict(candidate=protocol['candidate'],frames=20,labels_reviewed=False,source_modules=len(source_hashes))))


if __name__=='__main__': main()
