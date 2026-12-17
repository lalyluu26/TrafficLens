"""Optional focused regression against an isolated PostgreSQL, never the live database."""
import os
import base64
import threading
import concurrent.futures
import cv2
import numpy as np
import pytest
from helpers import add_source, camera, cmd
from fakes import make_engine
from trafficlens.api.container import Container
from trafficlens.db.session import Database
from trafficlens.pipeline.worker import RunWorker
from trafficlens.pipeline.messages import ProgressMessage
from trafficlens.pipeline.messages import FrameMessage
from trafficlens.simulator.checkpoint import ProducerCheckpoint, frame_statistics
from trafficlens.pipeline.spark_progress import receive, receipt_statistics


def test_pause_ack_and_resume_do_not_wait_for_inflight_ai(settings,bus,container):
    url=os.environ.get('TL_TEST_POSTGRES')
    if not url:pytest.skip('requires isolated PostgreSQL test container')
    db=Database(url)
    live=Container.build(settings,db=db,store=container.ctx.store,vectors=container.ctx.vectors,bus=bus,ai=container.ctx.ai)
    sid=add_source(live,'locks.mp4',4)
    cmd(live,{'type':'queue.add','cameraId':'CAM-01','sourceIds':[sid]})
    cmd(live,{'type':'camera.control','id':'CAM-01'})
    run=camera(live,'CAM-01')['playlist'][0];rid=run['id']
    actor=RunWorker(settings,db,make_engine(),live.ctx.store,live.ctx.vectors,bus)
    entered=threading.Event();release=threading.Event();detect=actor.processor.ai.detect
    def blocked(frames):
        entered.set()
        assert release.wait(20)
        return detect(frames)
    actor.processor.ai.detect=blocked
    ok,image=cv2.imencode('.jpg',np.full((80,160,3),255,dtype=np.uint8));assert ok
    frame=dict(run_id=rid,camera_id='CAM-01',source_id=sid,mode='streaming',frame_no=0,
               offset_ms=0,event_time=run['startAt'],produced_at=1,jpeg_b64=base64.b64encode(image).decode(),
               width=160,height=80,duration=4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        processing=pool.submit(actor.process,[frame])
        try:
            assert entered.wait(10)
            # The live failure involved lifecycle/EOF processing and the Airflow
            # sensor while another AI transaction held the shared fence.
            pool.submit(live.controller.apply_progress,ProgressMessage(
                run_id=rid,camera_id='CAM-01',stage='spark',value=4,total_frames=8,finished=True)
            ).result(timeout=3)
            from trafficlens.services.orchestration import OfflineCoordinator
            assert pool.submit(OfflineCoordinator(live).advance,[]).result(timeout=3) is False
            pause=pool.submit(cmd,live,{'type':'camera.control','id':'CAM-01'})
            pause.result(timeout=3)
            paused=camera(live,'CAM-01');assert paused['state']=='pausing'
            token=paused['playlist'][0]['progress']['camera']['pauseRequestedAt']
            ack=pool.submit(live.controller.apply_progress,ProgressMessage(
                run_id=rid,camera_id='CAM-01',stage='camera',value=0,total_frames=1,paused=True,control_at=token))
            ack.result(timeout=3)
            assert camera(live,'CAM-01')['state']=='paused'
            pool.submit(cmd,live,{'type':'camera.control','id':'CAM-01'}).result(timeout=3)
            assert camera(live,'CAM-01')['state']=='playing'
            assert not processing.done()
        finally:release.set()
        assert processing.result(timeout=10)['accepted']==1


def test_producer_and_spark_accounting_on_postgres(settings,bus,container):
    url=os.environ.get('TL_TEST_POSTGRES')
    if not url:pytest.skip('requires isolated PostgreSQL test container')
    db=Database(url)
    live=Container.build(settings,db=db,store=container.ctx.store,vectors=container.ctx.vectors,bus=bus,ai=container.ctx.ai)
    sid=add_source(live,'counters.mp4',4)
    cmd(live,{'type':'queue.add','cameraId':'CAM-02','sourceIds':[sid]})
    cmd(live,{'type':'camera.control','id':'CAM-02'})
    run=camera(live,'CAM-02')['playlist'][0];rid=run['id'];cp=ProducerCheckpoint(db,rid)
    assert cp.position()==(0,False)
    frame=FrameMessage(run_id=rid,camera_id='CAM-02',source_id=sid,mode='streaming',frame_no=0,
                       offset_ms=0,event_time=run['startAt'],produced_at=1,duration=4)
    delivery=cp.prepare(frame);cp.acknowledge(delivery);cp.acknowledge(delivery)
    replay=cp.prepare(frame);cp.acknowledge(replay)
    records=[dict(partition=0,offset=n,run_id=rid,frame_no=0,final=False,duration=4,offset_ms=0) for n in range(2)]
    receive(db,bus,settings,records);receive(db,bus,settings,records)
    with db.session() as s:
        p=frame_statistics(s,rid);r=receipt_statistics(s,rid)
    assert (p['sent'],p['unique'],p['duplicates'],p['replayed'])==(2,1,1,1)
    assert r=={'received':2,'unique':1,'duplicates':1}
