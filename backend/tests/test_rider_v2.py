from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
from sqlalchemy import select

from trafficlens.ai.riders import collect, region_box, RiderEncoder, PALETTE, PROMPTS
from trafficlens.pipeline.riders import summarize
from trafficlens.pipeline.images import attribute_source
from trafficlens.repositories.riders import columns, replace_people
from trafficlens.db.models import RiderRow, TrackRow
from trafficlens.services.results import ResultMapper
from trafficlens.repositories.tracks import TrackQuery, TrackRepository
from trafficlens.schemas.state import RiderFilter


def person(x, color):
    return dict(x=x,y=.1,height=1.,association=.9,shirtColorClip=[color,.9,1.])


def test_unknown_count_keeps_separate_stable_people():
    a,b=person(.25,'white'),person(.75,'red')
    views={'motorcycle':[(0,dict(ambiguous=False,people=[a,b])),
                         (333,dict(ambiguous=False,people=[b,a])),
                         (666,dict(ambiguous=False,people=[])),
                         (999,dict(ambiguous=False,people=[]))]}
    result=summarize('motorcycle',views,'ltr','moving')
    assert result['status']=='unknown' and 'count' not in result
    assert len(result['people'])==2
    assert {p['shirtColor'] for p in result['people']}=={'white','red'}
    assert all(p['role']=='unknown' and 'riderIndex' not in p for p in result['people'])


def test_ambiguous_crossing_cannot_combine_colors_and_helmets():
    views={'motorcycle':[(0,dict(ambiguous=False,people=[person(.4,'white'),person(.6,'red')])),
                        (333,dict(ambiguous=True,people=[person(.5,'white'),person(.5,'red')]))]}
    assert not summarize('motorcycle',views,'ltr','moving')['people']


def test_repeated_clip_alternative_blocks_conflicting_hsv_only_prediction():
    p=dict(x=.5,y=.1,height=1.,association=.9,
           shirtColorHsv=['white',.75,1.],shirtColorClip=['other',.53,1.])
    result=summarize('motorcycle',{'motorcycle':[(t,dict(ambiguous=False,people=[p])) for t in (0,333)]},'ltr','moving')
    person=result['people'][0]
    assert 'shirtColor' not in person
    assert person['shirtColorUnknownReason']=='repeated_method_disagreement'


def test_native_roi_uses_source_pixels_and_uniform_scale():
    native=np.random.default_rng(7).integers(0,255,(480,800,3),dtype=np.uint8)
    detection=native[::2,::2]
    raw=[('motorcycle',.94,(20,100,160,200)),('person',.95,(64,32,104,156))]
    det=[dict(cls='motorcycle',bbox=raw[0][2],trackNo=1)]
    pending=[]
    collect(detection,raw,det,{},pending,source_image=native)
    assert len(pending)==2
    p=det[0]['riderView']['people'][0]
    assert p['sourceBox']==[128.,64.,208.,312.]
    for _,name,crop,_ in pending:
        box=region_box(p['sourceBox'],name=='head')
        assert np.array_equal(crop,native[box[1]:box[3],box[0]:box[2]])


def test_quality_selection_prefers_later_larger_regions_and_accepts_future_improvement():
    from trafficlens.ai.riders import RegionSample
    encoder=RiderEncoder(None);budget={};samples=[]
    for quality in [.1,.2,.3,.4,.5]:
        p={'regionEvidence':{'shirt':{}}}
        samples.append(RegionSample(p,'shirt',np.zeros((10,10,3)),quality,budget,(1,'shirt',0)))
    assert set(encoder.select(samples))=={2,3,4}
    later=RegionSample({'regionEvidence':{'shirt':{}}},'shirt',np.zeros((10,10,3)),.8,budget,(1,'shirt',0))
    assert encoder.select([later])==[0]


def test_helmet_quality_prompt_does_not_compete_with_presence_and_two_templates_must_agree():
    n=len(PALETTE);basis=np.eye(len(PROMPTS))
    vector=basis[2*n]+basis[2*n+3]+basis[2*n+7]+basis[n]
    fake=SimpleNamespace(embed_prompts=lambda _:basis,embed_images=lambda _:np.array([vector]))
    encoder=RiderEncoder(fake);p={}
    encoder.describe([(p,'head',np.zeros((20,20,3),np.uint8),1.)])
    assert p['helmetStatus'][0]=='helmet'
    fake.embed_images=lambda _:np.array([basis[2*n]+basis[2*n+4]])
    p={};encoder.describe([(p,'head',np.zeros((20,20,3),np.uint8),1.)])
    assert 'helmetStatus' not in p


def test_partial_people_are_persisted_and_loaded_when_count_unknown(container):
    now=datetime.now(timezone.utc)
    attrs={'status':'unknown','people':[dict(role='unknown',observations=2,associationConf=.9,
                shirtColor='red',shirtColorConf=.9,helmetStatus='unknown')]}
    with container.ctx.db.session() as session:
        session.add(TrackRow(id='partial',run_id='r',source_id='s',camera_id='CAM-01',track_no=1,
            vehicle_type='motorcycle',first_offset_ms=0,last_offset_ms=333,best_offset_ms=0,
            first_time=now,best_time=now,last_time=now,created_at=now,**columns(attrs)))
        replace_people(session,'partial',attrs)
        assert session.scalar(select(RiderRow)).shirt_color=='red'
        result=ResultMapper(container.ctx).load(session,['partial'],{})[0]
        assert result.rider_count is None and result.riders[0].shirt_color=='red'
        assert [t.id for t in TrackRepository(session).query(TrackQuery(riders=[RiderFilter(shirt_color=['red'])]))]==['partial']


def test_source_payload_is_optional_and_keeps_native_resolution(settings):
    import base64,cv2
    settings.frame_max_width=100
    image=np.zeros((120,200,3),np.uint8)
    encoded=attribute_source(image,settings)
    restored=cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),cv2.IMREAD_COLOR)
    assert restored.shape==image.shape
    settings.rider_attributes=False
    assert attribute_source(image,settings)==''


def test_engine_keeps_detection_pixels_separate_from_native_attribute_pixels(monkeypatch):
    import base64,cv2
    from fakes import make_engine
    from trafficlens.ai import engine as core
    from trafficlens.ai.main import FrameIn
    model=make_engine();captured={}
    detect=model.detector.detect
    def record(image):
        captured['detection']=image.shape
        return detect(image)
    monkeypatch.setattr(model.detector,'detect',record)
    def observe(image,raw,detections,budget,pending,source_image=None,offset_ms=None):
        captured['attribute']=source_image.shape
    monkeypatch.setattr(core,'collect',observe)
    def jpeg(shape):return base64.b64encode(cv2.imencode('.jpg',np.zeros(shape,np.uint8))[1]).decode()
    frame=FrameIn(runId='native',frameNo=0,offsetMs=0,jpegB64=jpeg((80,160,3)),sourceJpegB64=jpeg((120,240,3)))
    result=model.detect([frame.model_dump(by_alias=True)])
    assert captured==dict(detection=(80,160,3),attribute=(120,240,3))
    assert result[0]['width']==160 and result[0]['height']==80
