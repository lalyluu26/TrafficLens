"""Focused real Structured Streaming commit-boundary test; synthetic input, no AI/Kafka/services.

Run with the Spark image and /workspace mounted read-only. Offset-log parsing for
Kafka is covered by test_checkpoint_offsets; this test checks actual Spark timing.
"""
import json
import sys
import tempfile
from pathlib import Path
from pyspark.sql import SparkSession
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'spark'))
from stream_job import parse_frames
from trafficlens.core.config import Settings
from trafficlens.core.util import utcnow
from trafficlens.db.session import Database
from trafficlens.db.models import CameraRow, SourceRow, RunRow
from trafficlens.infra.bus import InMemoryBus
from trafficlens.pipeline import spark_progress


with tempfile.TemporaryDirectory() as folder:
    root=Path(folder);source=root/'input';source.mkdir()
    settings=Settings(database_url=f'sqlite:///{root}/test.db',spark_checkpoint_dir=str(root/'checkpoint'))
    db=Database(settings.database_url);db.create_schema();bus=InMemoryBus()
    with db.session() as s:
        s.add(CameraRow(id='CAM-01',name='test',fps=1,state='playing',seq=1))
        s.add(SourceRow(id='s',name='synthetic',duration=2,size=1,created_at=utcnow(),object_key='unused'))
        s.flush()
        s.add(RunRow(id='r',camera_id='CAM-01',source_id='s',mode='streaming',status='playing',start_at=utcnow()))
    records=[]
    for no in range(3):
        payload=dict(run_id='r',camera_id='CAM-01',source_id='s',mode='streaming',frame_no=no,
                     final=no==2,duration=2,offset_ms=no*1000)
        records.append(json.dumps(dict(partition=0,offset=no,value=json.dumps(payload))))
    (source/'records.json').write_text('\n'.join(records),encoding='utf-8')
    # JSON is the isolated transport substitute. Do not interpret its logOffset
    # as a Kafka offset; actual Kafka-log restoration has separate regression tests.
    spark_progress.restore_committed_offsets=lambda *_:0
    spark=SparkSession.builder.master('local[1]').appName('phase6-commit-boundary-test').config('spark.ui.enabled','false').getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    def batch(frame,batch_id):
        received=spark_progress.receive(db,bus,settings,(row.asDict() for row in frame.toLocalIterator()))
        spark_progress.stage_commit(db,batch_id,received)
        assert not (root/'checkpoint'/'commits'/str(batch_id)).exists()
        spark_progress.acknowledge_commits(settings,db,bus)
        assert not [p for _,_,p in bus.published if p.get('stage')=='committed']
    try:
        raw=spark.readStream.schema('partition int, offset long, value string').json(str(source))
        query=parse_frames(raw).writeStream.foreachBatch(batch).option('checkpointLocation',settings.spark_checkpoint_dir).trigger(availableNow=True).start()
        assert query.awaitTermination(60)
        spark_progress.acknowledge_commits(settings,db,bus)
        received=[p for _,_,p in bus.published if p.get('stage')=='spark']
        committed=[p for _,_,p in bus.published if p.get('stage')=='committed']
        assert received[-1]['total_frames']==2 and received[-1]['finished']
        assert committed[-1]['total_frames']==2 and committed[-1]['finished']
        with db.session() as s:
            assert spark_progress.receipt_statistics(s,'r')=={'received':2,'unique':2,'duplicates':0}
        print('PASS: real Spark foreachBatch cannot acknowledge completion before its commit file exists')
    finally:spark.stop()
