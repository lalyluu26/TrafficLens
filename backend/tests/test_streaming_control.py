"""Regression tests for producer cursor, tracking, receipt accounting and commit barriers.

No production service, volume, model download or acceptance video is used.
The existing fake detector/embedder still exercises the real ByteTrack/aggregator.
"""
import threading
import pickle
import json
import pytest
from sqlalchemy import select
from helpers import add_source, camera, cmd
from fakes import write_video, make_engine
from trafficlens.simulator.main import SimulatorService
from trafficlens.simulator.player import VideoCache, VirtualCameraPlayer
from trafficlens.simulator.checkpoint import ProducerCheckpoint, frame_statistics
from trafficlens.pipeline.messages import FrameMessage, ProgressMessage
from trafficlens.pipeline.worker import RunWorker
from trafficlens.pipeline.spark_progress import receive, stage_commit, acknowledge_commits, receipt_statistics
from trafficlens.db.models import PipelineStateRow, ProducerStateRow, TrackRow, PipelineOffsetRow, RunRow
from trafficlens.core.errors import DomainError


def drain(container, bus):
    bus.drain(['tl.progress','tl.events'], 'trafficlens-api', container.handle_message)


def queued(container):
    sid=add_source(container,'cursor.mp4',4)
    cmd(container,{'type':'queue.add','cameraId':'CAM-01','sourceIds':[sid]})
    cmd(container,{'type':'camera.control','id':'CAM-01'})
    return camera(container,'CAM-01')['playlist'][0]['id']


def message(rid,no=0,final=False):
    return FrameMessage(run_id=rid,camera_id='CAM-01',source_id='s',mode='streaming',frame_no=no,
                        offset_ms=no*500,event_time='2026-01-01T00:00:00Z',produced_at=1,final=final,duration=4)


def test_broker_cursor_waits_for_gaps_and_callback_retries_do_not_count_twice(container):
    rid=queued(container);cp=ProducerCheckpoint(container.ctx.db,rid);assert cp.position()==(0,False)
    ids=[cp.prepare(message(rid,n)) for n in range(3)]
    cp.acknowledge(ids[2]);assert cp.position()==(0,False)
    cp.acknowledge(ids[0]);assert cp.position()==(1,False)
    cp.acknowledge(ids[1]);cp.acknowledge(ids[1]);assert cp.position()==(3,False)
    with container.ctx.db.session() as s:
        stats=frame_statistics(s,rid)
    assert (stats['sent'],stats['unique'],stats['duplicates'],stats['replayed'])==(3,3,0,0)
    replay=cp.prepare(message(rid,1));cp.acknowledge(replay)
    with container.ctx.db.session() as s:stats=frame_statistics(s,rid)
    assert (stats['sendAttempts'],stats['sent'],stats['duplicates'],stats['replayed'])==(4,4,1,1)
    assert cp.position()==(3,False)


def test_failed_send_is_replayed_but_not_falsely_counted_as_confirmed_duplicate(container):
    rid=queued(container);cp=ProducerCheckpoint(container.ctx.db,rid);cp.position()
    cp.prepare(message(rid))  # crash or failed callback: not broker-confirmed
    replacement=ProducerCheckpoint(container.ctx.db,rid);assert replacement.position()==(0,False)
    retry=replacement.prepare(message(rid));replacement.acknowledge(retry)
    with container.ctx.db.session() as s:stats=frame_statistics(s,rid)
    assert (stats['sendAttempts'],stats['sent'],stats['unique'],stats['duplicates'],stats['replayed'],stats['unconfirmed'])==(2,1,1,0,1,1)


@pytest.mark.parametrize('tracking_first',[False,True])
def test_repeated_pause_resume_with_and_without_ai_checkpoint(client,container,bus,tmp_path,monkeypatch,tracking_first):
    path=write_video(tmp_path/'pause.mp4',seconds=4)
    sid=client.post('/api/videos',files=[('files',(path.name,path.read_bytes(),'video/mp4'))]).json()['ids'][0]
    cmd(container,{'type':'queue.add','cameraId':'CAM-01','sourceIds':[sid]})
    sim=SimulatorService(container.ctx.settings,bus,VideoCache(container.ctx.store,container.ctx.settings.cache_dir))
    ctx=container.ctx;actor=RunWorker(ctx.settings,ctx.db,make_engine(),ctx.store,ctx.vectors,bus)
    reached=threading.Event();target=[1];all_frames=[];players=[]
    original_init=VirtualCameraPlayer.__init__
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs);players.append(self)
    monkeypatch.setattr(VirtualCameraPlayer,'__init__',init)
    original_publish=bus.publish
    def publish(topic,key,payload,on_delivery=None):
        original_publish(topic,key,payload,on_delivery)
        if topic=='tl.frames':
            all_frames.append(payload)
            if not payload['final'] and payload['frame_no']==target[0]:
                reached.set()
                # Wait for the real Pause handler to stop this producer.
                threading.current_thread().stop_event.wait(10)
    monkeypatch.setattr(bus,'publish',publish)
    def controls():bus.drain(['tl.control'],'trafficlens-simulator',sim.handle)
    def consume():
        frames=[];bus.drain(['tl.frames'],'spark',lambda _,p:frames.append(p))
        if frames:actor.process(frames)
    cmd(container,{'type':'camera.control','id':'CAM-01'});controls()
    assert reached.wait(10)
    rid=camera(container,'CAM-01')['playlist'][0]['id']
    origin=camera(container,'CAM-01')['playlist'][0]['startAt']
    for no in [1,3,5]:
        assert reached.wait(10)
        if tracking_first or no>1:consume()
        with ctx.db.session() as s:
            cp=s.get(PipelineStateRow,rid);before=cp.state if cp else None
        cmd(container,{'type':'camera.control','id':'CAM-01'})
        assert camera(container,'CAM-01')['state']=='pausing'
        with pytest.raises(DomainError,match='Simulator'):cmd(container,{'type':'camera.control','id':'CAM-01'})
        controls();drain(container,bus)
        paused=camera(container,'CAM-01');assert paused['state']=='paused'
        assert paused['playlist'][0]['id']==rid and paused['playlist'][0]['startAt']==origin
        assert ProducerCheckpoint(ctx.db,rid).position()==(no+1,False)
        with ctx.db.session() as s:
            cp=s.get(PipelineStateRow,rid);assert (cp.state if cp else None)==before
        consume()  # Backlog processes successfully while source remains paused.
        drain(container,bus);assert camera(container,'CAM-01')['state']=='paused'
        with ctx.db.session() as s:
            cp=s.get(PipelineStateRow,rid)
            assert cp.last_frame==no
            saved=pickle.loads(cp.state)
            assert saved['tracker'] is not None
        reached.clear();target[0]=no+2 if no<5 else -1
        cmd(container,{'type':'camera.control','id':'CAM-01'});controls()
    for p in players:p.join(10);assert not p.is_alive() and not p.error
    consume();drain(container,bus)
    images=[f for f in all_frames if not f['final']]
    assert [f['frame_no'] for f in images]==list(range(8))
    assert [f['offset_ms'] for f in images]==[n*500 for n in range(8)]
    assert len({f['event_time'] for f in images})==8
    assert all(f['run_id']==rid for f in all_frames)
    with ctx.db.session() as s:
        stats=frame_statistics(s,rid);tracks=list(s.scalars(select(TrackRow)))
        assert s.get(PipelineStateRow,rid).finished==1
        assert len(tracks)==1 and tracks[0].frames==7  # actual ByteTrack confirmation
    assert (stats['sent'],stats['unique'],stats['duplicates'],stats['replayed'])==(8,8,0,0)
    assert camera(container,'CAM-01')['playlist'][0]['status']!='played'  # no Spark commit yet


def test_spark_receipts_precede_ai_and_count_retry_vs_duplicate(container,bus):
    rid=queued(container);settings=container.ctx.settings
    records=[dict(partition=0,offset=n,run_id=rid,frame_no=n,final=False,duration=4,offset_ms=n*500) for n in range(3)]
    receive(container.ctx.db,bus,settings,records);drain(container,bus)
    run=camera(container,'CAM-01')['playlist'][0]
    assert run['progress']['spark']['frames']==3 and 'ai' not in run['progress']
    receive(container.ctx.db,bus,settings,records)  # batch retry: same Kafka coordinates
    receive(container.ctx.db,bus,settings,[dict(records[1],offset=3)])  # real duplicate record
    with container.ctx.db.session() as s:stats=receipt_statistics(s,rid)
    assert stats=={'received':4,'unique':3,'duplicates':1}
    # A high frame number must not masquerade as frames never received.
    receive(container.ctx.db,bus,settings,[dict(records[0],offset=4,frame_no=5,offset_ms=2500)])
    drain(container,bus)
    assert camera(container,'CAM-01')['playlist'][0]['progress']['spark']['frames']==4


def test_completion_waits_for_actual_spark_commit_and_relay_retries(container,bus,tmp_path,monkeypatch):
    rid=queued(container);ctx=container.ctx;ctx.settings.spark_checkpoint_dir=str(tmp_path)
    for stage in ['camera','kafka','spark','ai','indexed']:
        ctxmsg=ProgressMessage(run_id=rid,camera_id='CAM-01',stage=stage,value=4,total_frames=8,finished=True)
        container.controller.apply_progress(ctxmsg)
    assert camera(container,'CAM-01')['playlist'][0]['status']=='playing'
    final=ProgressMessage(run_id=rid,camera_id='CAM-01',stage='spark',value=4,total_frames=8,finished=True)
    stage_commit(ctx.db,7,{rid:final})
    (tmp_path/'commits').mkdir();(tmp_path/'offsets').mkdir()
    (tmp_path/'offsets'/'7').write_text('v1\n{}\n'+json.dumps({'tl.frames':{'0':9}}))
    acknowledge_commits(ctx.settings,ctx.db,bus);drain(container,bus)
    assert camera(container,'CAM-01')['playlist'][0]['status']=='playing'
    with ctx.db.session() as s:assert s.get(PipelineOffsetRow,0) is None
    (tmp_path/'commits'/'7').write_text('v1\n{}')
    original=bus.flush;calls=[0]
    def fail_once(timeout=10):
        calls[0]+=1
        if calls[0]==1:raise RuntimeError('ack interrupted')
        return original(timeout)
    monkeypatch.setattr(bus,'flush',fail_once)
    with pytest.raises(RuntimeError):acknowledge_commits(ctx.settings,ctx.db,bus)
    acknowledge_commits(ctx.settings,ctx.db,bus);drain(container,bus)
    assert camera(container,'CAM-01')['playlist'][0]['status']=='played'
    with ctx.db.session() as s:assert s.get(PipelineOffsetRow,0).next_offset==9


def test_mismatched_frame_totals_and_failed_storage_block_completion(container):
    rid=queued(container)
    for stage in ['camera','kafka','spark','ai','indexed','committed']:
        container.controller.apply_progress(ProgressMessage(run_id=rid,camera_id='CAM-01',stage=stage,value=4,
            total_frames=7 if stage=='ai' else 8,finished=True))
    assert camera(container,'CAM-01')['playlist'][0]['status']=='playing'
    container.controller.apply_progress(ProgressMessage(run_id=rid,camera_id='CAM-01',stage='ai',value=4,total_frames=8,finished=True,error='AI failed'))
    assert camera(container,'CAM-01')['playlist'][0]['status']=='playing'


def test_legacy_completed_run_is_not_rewritten(container):
    rid=queued(container)
    with container.ctx.db.session() as s:
        row=s.get(RunRow,rid);row.status='played';row.progress=None;row.elapsed=row.indexed=4
    container.controller.recover_after_restart()
    run=camera(container,'CAM-01')['playlist'][0]
    assert run['status']=='played' and 'frameStatistics' not in run


def test_old_pause_ack_cannot_acknowledge_a_new_pause(container):
    rid=queued(container)
    def control():cmd(container,{'type':'camera.control','id':'CAM-01'})
    def token():return camera(container,'CAM-01')['playlist'][0]['progress']['camera']['pauseRequestedAt']
    def ack(at):container.controller.apply_progress(ProgressMessage(run_id=rid,camera_id='CAM-01',
        stage='camera',value=0,total_frames=0,paused=True,control_at=at))
    control();old=token();ack(old);control();control();new=token()
    assert old!=new
    ack(old);assert camera(container,'CAM-01')['state']=='pausing'
    ack(new);assert camera(container,'CAM-01')['state']=='paused'


def test_simulator_restart_at_eof_republishes_ack_without_resending_frames(container,bus):
    rid=queued(container);cp=ProducerCheckpoint(container.ctx.db,rid);cp.position()
    for no in range(8):cp.acknowledge(cp.prepare(message(rid,no)))
    cp.acknowledge(cp.prepare(message(rid,8,True)))
    assert cp.position()==(8,True)
    sim=SimulatorService(container.ctx.settings,bus,None)
    start=next(p for topic,_,p in bus.published if topic=='tl.control' and p['action']=='start')
    sim.handle('tl.control',start)
    assert not sim.players
    assert not [p for t,_,p in bus.published if t=='tl.frames']
    drain(container,bus)
    progress=camera(container,'CAM-01')['playlist'][0]['progress']
    assert progress['camera']['finished'] and progress['kafka']['finished']


def test_pause_is_not_acknowledged_when_broker_flush_fails(container,bus,monkeypatch):
    rid=queued(container)
    cmd(container,{'type':'camera.control','id':'CAM-01'})
    pause=next(p for topic,_,p in bus.published if topic=='tl.control' and p['action']=='pause')
    monkeypatch.setattr(bus,'flush',lambda timeout: (_ for _ in ()).throw(RuntimeError('broker unavailable')))
    with pytest.raises(RuntimeError,match='broker unavailable'):
        SimulatorService(container.ctx.settings,bus,None).handle('tl.control',pause)
    drain(container,bus)
    assert camera(container,'CAM-01')['state']=='pausing'
