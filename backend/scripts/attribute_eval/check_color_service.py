"""Smoke test a running local AI worker without modifying the library or the index."""
import argparse
import base64
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import urllib.request
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from trafficlens.pipeline.aggregation import TrackAggregator
from trafficlens.pipeline.messages import FrameMessage
from trafficlens.pipeline.processor import BatchProcessor


def run(port,images):
    def call(path,payload=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/'+path,headers={'Content-Type':'application/json'},
                                     data=None if payload is None else json.dumps(payload).encode())
        with urllib.request.urlopen(req,timeout=150) as response:
            return json.load(response)

    health = call('health')
    if not health.get('trained_colors') or health.get('active_run') or health.get('color_error'):
        raise RuntimeError('Worker is busy or the trained model is unavailable')
    name = 'color-check-'+uuid.uuid4().hex
    start = datetime.now(timezone.utc)
    processor = object.__new__(BatchProcessor)
    processor.aggregator = TrackAggregator(3,2)
    counts = Counter()
    frames = [dict(runId=name,frameNo=i,offsetMs=200*i,jpegB64=base64.b64encode(p.read_bytes()).decode())
              for i,p in enumerate(images)]
    try:
        results = call('v1/detect',dict(frames=frames))['frames']
        for result in results:
            ms = result['offsetMs']
            frame = FrameMessage(run_id=name,camera_id='smoke',source_id='smoke',mode='offline',
                frame_no=result['frameNo'],offset_ms=ms,event_time=(start+timedelta(milliseconds=ms)).isoformat(),
                produced_at=start.timestamp(),width=result['width'],height=result['height'])
            processor._observe(frame,result['detections'])
            for det in result['detections']:
                counts['paint_views']+=int('paintView' in det)
                for p in det.get('riderView',{}).get('people',[]):
                    counts['rider_views']+=int('trainedColors' in p)
        tracks = processor.aggregator.flush(name)
        counts['tracks'] = len(tracks)
        for track in tracks:
            counts['trained_paint']+=int((track.color_evidence or {}).get('method')==health['trained_colors'])
            for person in (track.attributes or {}).get('people',[]):
                for field in ('shirtColor','helmetColor'):
                    counts[field]+=int(person.get(field+'Method')==health['trained_colors'])
        print(health['trained_colors'],dict(counts))
        assert len(results)==len(images) and counts['trained_paint']>0
        assert call('health')['trained_colors']==health['trained_colors']
    finally:
        call('v1/runs/release',dict(runId=name))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('port',type=int)
    parser.add_argument('images',type=Path,nargs='+')
    args=parser.parse_args()
    run(args.port,args.images)
