"""Attribute integration contracts using database fixtures and arrays, no video/model execution."""
import base64
from datetime import datetime, timezone
from threading import Event
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pytest

from helpers import add_source
from test_rider_attributes import track
from trafficlens.db.models import RunRow, TrackRow
from trafficlens.nlq.parser import RuleBasedParser
from trafficlens.pipeline.messages import ControlMessage, FrameMessage
from trafficlens.pipeline.processor import BatchProcessor
from trafficlens.repositories.riders import columns, replace_people
from trafficlens.repositories.tracks import TrackQuery, TrackRepository
from trafficlens.schemas.state import RiderFilter
from trafficlens.services.offline import OfflineRunner
from trafficlens.simulator.player import VirtualCameraPlayer

NOW = datetime(2026,12,30,tzinfo=timezone.utc)


def attrs(shirt='red', helmet='unknown', status='unknown'):
    return dict(status=status,frames=10,countReason='fewer_than_2_valid_person_frames',
                countEvidence=dict(totalFrames=10,usableFrames=1,frameStates={'usable':1,'missing':9},coverage=.1),
                people=[dict(role='unknown',observations=2,associationConf=.8,shirtColor=shirt,helmetStatus=helmet)])


def insert(session, tid, attributes, source_id='source'):
    row=track(tid,attributes);row.source_id=source_id
    session.add(row)
    if attributes is not None:replace_people(session,tid,attributes)
    return row


def test_database_api_search_keeps_partial_attributes_and_count_evidence(client,container):
    source_id=add_source(container,'fixture.mp4',20)
    with container.ctx.db.session() as session:
        session.add(RunRow(id='run',camera_id='CAM-01',source_id=source_id,mode='streaming',
                          status='playing',elapsed=20,indexed=20,start_at=NOW))
        insert(session,'partial',attrs(),source_id)
    def command(payload):
        response=client.post('/api/commands',json=payload)
        assert response.status_code==204,response.text
    command(dict(type='search.update',patch=dict(query='xe may co nguoi ao do chua ro co doi mu')))
    command(dict(type='search.execute',history=False))
    cards=client.get('/api/state').json()['results']
    assert [c['id'] for c in cards]==['partial']
    card=cards[0]
    assert card['riderStatus']=='unknown' and 'riderCount' not in card
    assert card['riders'][0]['shirtColor']=='red' and card['riders'][0]['role']=='unknown'
    assert card['riders'][0]['helmetStatus']=='unknown'
    assert card['riderEvidence']['countReason']=='fewer_than_2_valid_person_frames'
    assert card['riderEvidence']['countEvidence']['coverage']==.1
    with container.ctx.db.session() as session:
        assert session.get(TrackRow,'partial').rider_evidence['countEvidence']['usableFrames']==1


def test_unknown_filters_distinguish_unprocessed_bare_head_and_unknown_helmet_color(container):
    with container.ctx.db.session() as session:
        insert(session,'partial',attrs())
        insert(session,'bare',attrs(shirt='blue',helmet='no_helmet'))
        insert(session,'helmet',attrs(shirt=None,helmet='helmet'))
        insert(session,'legacy',None)
        insert(session,'inapplicable',dict(status='not_applicable',people=[]))
        repo=TrackRepository(session)
        def ids(count=None,**rule):
            return {t.id for t in repo.query(TrackQuery(rider_count=count,riders=[RiderFilter(**rule)] if rule else []))}
        assert ids(count='unknown')=={'partial','bare','helmet'}
        assert ids(helmet_status='unknown')=={'partial'}
        assert ids(helmet_status='no_helmet')=={'bare'}
        assert ids(helmet_color=['unknown'])=={'helmet'}
        assert ids(shirt_color=['red','unknown'])=={'partial','helmet'}
        assert ids(helmet_color=['black','unknown'])=={'helmet'}


@pytest.mark.parametrize('word,value',[
    ('trắng','white'),('đen','black'),('xám','gray'),('bạc','silver'),('đỏ','red'),
    ('xanh dương','blue'),('xanh lá','green'),('vàng','yellow'),('cam','orange'),
    ('nâu','brown'),('khác','other'),('không xác định','unknown'),
])
def test_search_keeps_all_colours_even_without_dataset_samples(word,value):
    rule=RuleBasedParser({},['CAM-01']).parse(f'xe máy có người áo {word} đội mũ {word}',NOW).filters.riders[0]
    assert rule.shirt_color==[value] and rule.helmet_color==[value]
    assert rule.helmet_status=='helmet'


@pytest.mark.parametrize('mode',['offline','streaming'])
@pytest.mark.parametrize('native',[False,True])
def test_native_and_legacy_frame_fields_reach_ai_without_model_calls(mode,native):
    captured=[]
    processor=object.__new__(BatchProcessor)
    processor.settings=SimpleNamespace(ai_retries=1)
    processor.ai=SimpleNamespace(detect=lambda payload: captured.extend(payload) or [])
    frame=FrameMessage(run_id='r',camera_id='CAM-01',source_id='s',mode=mode,frame_no=0,offset_ms=0,
                       event_time=NOW.isoformat(),produced_at=1,jpeg_b64='detector-image',
                       source_jpeg_b64='native-image' if native else None)
    assert processor._detect_with_retry('r',[frame])==[]
    assert captured[0]['jpegB64']=='detector-image'
    assert captured[0].get('sourceJpegB64')==('native-image' if native else None)


def decoded_shape(value):
    return cv2.imdecode(np.frombuffer(base64.b64decode(value),np.uint8),cv2.IMREAD_COLOR).shape


def test_streaming_encoder_keeps_original_pixels_separate(settings):
    settings.frame_max_width=160
    player=object.__new__(VirtualCameraPlayer)
    player.settings=settings
    player.control=ControlMessage(action='start',run_id='r',camera_id='CAM-01',source_id='s',mode='streaming')
    frame=player._encode(np.zeros((120,240,3),np.uint8),0,0,NOW)
    assert decoded_shape(frame.jpeg_b64)==(80,160,3)
    assert decoded_shape(frame.source_jpeg_b64)==(120,240,3)


def test_offline_frame_builder_keeps_original_pixels_without_reading_a_video(settings,monkeypatch):
    settings.frame_max_width=160
    class Capture:
        n=0
        def isOpened(self):return True
        def grab(self):self.n+=1;return self.n==1
        def get(self,prop):return 0 if prop==cv2.CAP_PROP_POS_MSEC else 1
        def retrieve(self):return True,np.zeros((120,240,3),np.uint8)
        def release(self):pass
    monkeypatch.setattr(cv2,'VideoCapture',lambda _:Capture())
    runner=object.__new__(OfflineRunner)
    runner.ctx=SimpleNamespace(settings=settings)
    runner.cache=SimpleNamespace(path=lambda _: 'unused-fixture')
    runner.stop=Event()
    frames=list(runner._frames(SimpleNamespace(id='r',camera_id='CAM-01',source_id='s',start_at=NOW),
                               SimpleNamespace(object_key='unused',duration=1),SimpleNamespace(fps=3)))
    assert len(frames)==1
    assert decoded_shape(frames[0].jpeg_b64)==(80,160,3)
    assert decoded_shape(frames[0].source_jpeg_b64)==(120,240,3)


@pytest.mark.parametrize('enabled',[False,True])
def test_official_prediction_frames_forward_native_pixels(settings,tmp_path,monkeypatch,enabled):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/attribute_eval'))
    from predict import frames
    settings.frame_max_width=160;settings.rider_attributes=enabled
    ok, image = cv2.imencode('.jpg', np.zeros((120,240,3),np.uint8))
    assert ok
    image.tofile(tmp_path/'img00001.jpg')
    payload=next(frames(tmp_path,30,3,settings))
    assert decoded_shape(payload['jpegB64'])==(80,160,3)
    assert ('sourceJpegB64' in payload)==enabled
    if enabled:assert decoded_shape(payload['sourceJpegB64'])==(120,240,3)


@pytest.mark.parametrize('native',[None,'native-pixels'])
def test_backfill_keeps_optional_native_pixels(monkeypatch,native):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/dualbranch'))
    from dualbranch_overlay.backfill import frame_input
    frame=SimpleNamespace(frame_no=2,offset_ms=666,jpeg_b64='detection-pixels',source_jpeg_b64=native)
    payload=frame_input('attributes_test',frame)
    assert payload['runId']=='attributes_test' and payload['jpegB64']=='detection-pixels'
    assert payload.get('sourceJpegB64')==native
