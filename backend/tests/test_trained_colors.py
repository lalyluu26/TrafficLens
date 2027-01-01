"""Use the packaged heads and deterministic detections with a temporary index and database."""
import json
import base64
import cv2
import pickle
from datetime import datetime, timezone

import numpy as np
import pytest

from helpers import PipelineHarness, add_source
from trafficlens.ai.track_colors import classifiers, fusion, pack, paint, predict, rider_colors
from trafficlens.ai.track_colors import runtime
from trafficlens.db.models import RunRow, TrackRow
from trafficlens.pipeline.messages import FrameMessage
from trafficlens.repositories.tracks import TrackQuery, TrackRepository
from trafficlens.schemas.state import RiderFilter


def view(name):
    _,models = classifiers()
    model = models[name]
    vector = model['mu']+model['sd']*model['z'][0]*10
    return dict(base=pack(vector[:-162]), segment=pack(vector[-162:]), quality=1., minimum=0.)


def test_asset_validation_and_confidence():
    manifest,models = classifiers()
    assert len(models)==5
    for name,sha in manifest['weights'].items():
        runtime.checked_file(name+'.pt',sha)
    with pytest.raises(ValueError):
        runtime.checked_file('bike.npz','invalid')
    reading = view('car')
    color,confidence,detail = paint('car',[reading])
    assert detail['method']==manifest['version'] and 0<confidence<=1
    assert color==predict('car',[reading])[0][0]
    assert paint('car',[dict(reading,minimum=1.)]) is None
    assert paint('bus',[reading]) is None
    assert paint('motorcycle',[]) is None
    assert fusion({'red':.9,'white':.1},{'white':.51,'red':.49})['red']>.8


def test_hanging_bag_and_person_are_removed_from_both_branches():
    frame = np.full((48,48,3),45,np.uint8)
    frame[14:34,30:37] = [0,0,230]
    frame[:13,12:25] = [30,180,30]
    objects = [dict(cls=3,confidence=.95,box=[0,0,48,48],polygon=[[0,0],[47,0],[47,47],[0,47]]),
               dict(cls=0,confidence=.95,box=[12,0,25,13],polygon=[[12,0],[25,0],[25,13],[12,13]])]
    row = dict(box=[0,0,48,48],offset=[0,0],kind='motorcycle',objects=objects)
    det = {}
    runtime.observe(frame,det,row,[],np.tile(np.arange(256,dtype=np.uint8)[:,None,None],(1,1,3)),[0,90,255],.4)
    v = det["paintView"]
    assert len(base64.b64decode(v["base"])) == 288*4
    strip = cv2.imdecode(np.frombuffer(base64.b64decode(v["preview"]["png"]),np.uint8),-1)
    for x in (0,48,96):
        assert strip[20,x+33,3] == strip[10,x+18,3] == 0
    frame[14:34,4:36] = [0,0,230]
    assert not runtime.hanging_items(frame)[20,18]


def test_rider_helmet_requires_independent_presence_and_repeat():
    p = dict(methodVotes={},helmetStatus='unknown')
    row = dict(trainedColors={'helmetColor':view('helmet_color'),'shirtColor':view('shirt_color')})
    rider_colors(p,[row])
    assert 'shirtColor' not in p
    rider_colors(p,[row,row])
    assert 'shirtColor' in p and 'helmetColor' not in p
    p['helmetStatus']='helmet'
    rider_colors(p,[row,row])
    assert p['helmetColorMethod']==classifiers()[0]['version']
    assert 'trainedColors' not in json.dumps(p)


def test_extractor_no_person_only_or_duplicate_matches(monkeypatch):
    boxes = [dict(sourceBox=[0,0,20,40]),dict(sourceBox=[1,0,21,40])]
    assert runtime._match([0,0,20,40],boxes,'sourceBox') is None
    runtime_model = object.__new__(runtime.TrackColors)
    runtime_model.device='cpu'
    runtime_model.error=None
    runtime_model.seg=object()
    runtime_model.pose=None
    seen=[]
    def segment(_,crops,device):
        for crop in crops:
            seen.append(crop.shape)
            yield [dict(cls=2,box=[10,10,50,50],confidence=.95,
                        polygon=[[10,10],[50,10],[50,50],[10,50]])]
    monkeypatch.setattr(runtime,'_segment',segment)
    frame=np.full((80,80,3),172,np.uint8)
    state={}
    for i in range(70):
        det=dict(trackNo=1,bbox=[20,20,60,60],cls='car')
        runtime_model.collect(frame,[det,dict(det,_noBody=True)],state,.4)
        if i==0:
            assert paint('car',[dict(det['paintView'], minimum=0.)])
            png = det['paintView']['preview']['png']
            strip = cv2.imdecode(np.frombuffer(base64.b64decode(png), np.uint8), -1)
            assert strip.shape == (48,144,4)
            assert (strip[:,:48,3] == 255).all()
            assert (strip[:,96:,3] <= strip[:,48:96,3]).all()
            assert strip[:,96:,3].any() and not strip[:,48:96,3].all()
            json.dumps(det)
    assert not runtime_model.error and len(seen)==10


def test_checkpoint_storage_and_rider_search(client, container, bus):
    now = datetime(2026,12,30,tzinfo=timezone.utc)
    source=add_source(container,'colors.mp4',10)
    with container.ctx.db.session() as s:
        s.add(RunRow(id='color-run',camera_id='CAM-01',source_id=source,mode='streaming',
                     status='playing',elapsed=4,indexed=4,start_at=now))
    processor=PipelineHarness(container,bus).processor
    paint_view = view('bike')
    paint_view['preview'] = {'png': 'sample'}
    shirt = view('shirt_color')
    shirt['torso'] = pack(classifiers()[1]['torso']['mu'])
    helmet = view('helmet_color')
    for i in range(3):
        frame=FrameMessage(run_id='color-run',camera_id='CAM-01',source_id=source,frame_no=i,
            mode='streaming',offset_ms=i*500,produced_at=1,event_time=now.isoformat(),
            width=320,height=200,jpeg_b64='frame')
        person=dict(x=.5,y=.1,height=.9,association=.92,helmetStatus=['helmet',.9,1.],
                    trainedColors={'shirtColor':shirt,'helmetColor':helmet})
        det=dict(cls='motorcycle',trackNo=12,bbox=[10+i*25,50,90+i*25,140],conf=.99,quality=.8,
                 paintView=paint_view,riderView=dict(people=[person],ambiguous=False),
                 crop=dict(embedding=[1.]+[0.]*511))
        processor._observe(frame,[json.loads(json.dumps(det))])
        processor.aggregator=pickle.loads(pickle.dumps(processor.aggregator))
    track,=processor.aggregator.flush('color-run')
    assert track.color==paint('motorcycle',[paint_view])[0]
    person,=track.attributes['people']
    assert person['shirtColor']==predict('shirt_color',[shirt])[0][0]
    assert person['helmetColor']==predict('helmet_color',[helmet])[0][0]
    processor.sink.write([track])
    reply = client.get(f'/api/media/tracks/{track.track_id}/color-views')
    assert reply.status_code == 200
    assert [v['offsetMs'] for v in reply.json()['views']] == [0,500,1000]
    from trafficlens.services.results import ResultMapper
    with container.ctx.db.session() as s:
        stored=s.get(TrackRow,track.track_id)
        assert 'views' not in ResultMapper(container.ctx).to_result(stored,None,None,None).color_evidence
        assert stored.color_evidence['method']==classifiers()[0]['version']
        rule=RiderFilter(shirt_color=[person['shirtColor']],helmet_color=[person['helmetColor']])
        results=TrackRepository(s).query(TrackQuery(riders=[rule]))
        assert [t.id for t in results]==[track.track_id]
