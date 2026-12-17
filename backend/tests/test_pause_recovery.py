import pytest
from sqlalchemy import select
from helpers import camera,cmd
from test_streaming_control import queued,message,drain
from trafficlens.db.models import (RunRow,PipelineStateRow,SparkReceiptRow,SparkCommitRow,PipelineOffsetRow)
from trafficlens.pipeline.messages import ProgressMessage
from trafficlens.simulator.checkpoint import ProducerCheckpoint
from trafficlens.simulator.main import SimulatorService
from trafficlens.core.util import utcnow


def eof(container,rid):
    cp=ProducerCheckpoint(container.ctx.db,rid);cp.position()
    for no in range(8):cp.acknowledge(cp.prepare(message(rid,no)))
    cp.acknowledge(cp.prepare(message(rid,8,True)))


def proof(container,rid,missing=None):
    eof(container,rid)
    with container.ctx.db.session() as s:
        if missing!='checkpoint':
            s.add(PipelineStateRow(run_id=rid,state=b'unchanged-tracker',last_frame=7,finished=1,
                summary={'saved':int(missing=='tracks'),'pending':int(missing=='pending'),'aggregating':0,'failed':0,'error':None},updated_at=utcnow()))
        for no in range(9):
            if missing=='gap' and no==3:continue
            s.add(SparkReceiptRow(partition=0,offset=no,run_id=rid,frame_no=no,final=int(no==8)))
        s.add(PipelineOffsetRow(partition=0,next_offset=8 if missing=='offset' else 9,updated_at=utcnow()))
        if missing!='commit':
            s.add(SparkCommitRow(batch_id=7,run_id=rid,delivered=int(missing!='delivery'),payload={
                'stage':'committed','total_frames':8,'finished':True}))


def test_recovery_restores_stuck_pausing_from_complete_durable_facts(container):
    rid=queued(container);cmd(container,{'type':'camera.control','id':'CAM-01'})
    proof(container,rid)
    with container.ctx.db.session() as s:before=s.get(PipelineStateRow,rid).state
    container.recover_consumer();r=camera(container,'CAM-01')['playlist'][0]
    assert r['status']=='played' and r['progress']['committed']['finished']
    assert all(r['progress'][k]['frames']==8 for k in ['camera','kafka','spark','ai','indexed','committed'])
    with container.ctx.db.session() as s:assert s.get(PipelineStateRow,rid).state==before
    complete=r['completedAt'];container.controller.reconcile()
    assert camera(container,'CAM-01')['playlist'][0]['completedAt']==complete


@pytest.mark.parametrize('missing',['checkpoint','pending','gap','offset','commit','delivery','tracks'])
def test_reconciliation_never_bypasses_completion_barriers(container,missing):
    rid=queued(container);cmd(container,{'type':'camera.control','id':'CAM-01'});proof(container,rid,missing)
    container.controller.reconcile();r=camera(container,'CAM-01')['playlist'][0]
    assert r['status']=='playing' and r['progress']['camera']['finished']
    assert not r['progress']['committed']['finished']
    assert camera(container,'CAM-01')['state']=='paused'


def test_pause_at_already_acknowledged_eof_does_not_wait_for_simulator(container,bus):
    rid=queued(container);eof(container,rid)
    cmd(container,{'type':'camera.control','id':'CAM-01'})
    assert camera(container,'CAM-01')['state']=='paused'
    assert camera(container,'CAM-01')['playlist'][0]['status']=='playing'
    assert not [p for t,_,p in bus.published if t=='tl.control' and p['action']=='pause']


def test_pause_arriving_after_eof_republishes_finished_without_images(container,bus):
    rid=queued(container);cmd(container,{'type':'camera.control','id':'CAM-01'})
    pause=next(p for t,_,p in bus.published if t=='tl.control' and p['action']=='pause')
    eof(container,rid)
    SimulatorService(container.ctx.settings,bus,None).handle('tl.control',pause)
    drain(container,bus);r=camera(container,'CAM-01')['playlist'][0]
    assert r['status']=='playing' and camera(container,'CAM-01')['state']=='paused'
    assert r['progress']['camera']['finished'] and r['progress']['kafka']['finished']
    assert not [p for t,_,p in bus.published if t=='tl.frames']
    # A duplicate late ack after completion cannot regress a completed run.
    proof_stages=['spark','ai','indexed','committed']
    for stage in proof_stages:container.controller.apply_progress(ProgressMessage(
        run_id=rid,camera_id='CAM-01',stage=stage,value=4,total_frames=8,finished=True))
    assert camera(container,'CAM-01')['playlist'][0]['status']=='played'
    SimulatorService(container.ctx.settings,bus,None).handle('tl.control',pause)
    drain(container,bus);assert camera(container,'CAM-01')['playlist'][0]['status']=='played'
