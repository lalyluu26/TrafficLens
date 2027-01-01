"""Static JSON and HTTP routing contracts only; no Kafka, videos or AI inference.

Can run with unittest in the existing Spark image without installing pytest.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from pyspark.sql import Row, SparkSession
except ImportError:
    SparkSession = None

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spark'))
if SparkSession is not None:
    import stream_job
    from trafficlens.pipeline.messages import FrameMessage


@unittest.skipIf(SparkSession is None,'Requires the existing Spark image')
class RiderSparkContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark=(SparkSession.builder.master('local[1]').appName('rider-contract-review')
                   .config('spark.ui.enabled','false').config('spark.driver.host','127.0.0.1').getOrCreate())
        cls.spark.sparkContext.setLogLevel('ERROR')

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    @staticmethod
    def frame(number,native=False):
        data=dict(run_id='r',camera_id='CAM-01',source_id='s',mode='streaming',frame_no=number,
                  offset_ms=333*number,event_time='2026-12-30T00:00:00+00:00',produced_at=1.,
                  jpeg_b64='detection-pixels',width=160,height=80,final=False,duration=20)
        if native:data['source_jpeg_b64']='native-pixels'
        return data

    def test_old_and_native_records_survive_spark_json_parsing(self):
        records=[(0,i,json.dumps(self.frame(i,native=bool(i))).encode()) for i in range(2)]
        raw=self.spark.createDataFrame(records,'partition int, offset long, value binary')
        parsed=[r.asDict() for r in stream_job.parse_frames(raw).orderBy('offset').collect()]
        assert parsed[0]['source_jpeg_b64'] is None
        assert parsed[1]['source_jpeg_b64']=='native-pixels'
        assert all(FrameMessage.model_validate(r).jpeg_b64=='detection-pixels' for r in parsed)

    def test_executor_forwards_native_pixels_without_contacting_ai(self):
        calls=[]
        class Client:
            def __init__(self,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def post(self,url,json):
                calls.append((url,json))
                return SimpleNamespace(raise_for_status=lambda:None)
        settings=SimpleNamespace(ai_worker_urls=['http://unused'],ai_service_url='http://unused',
                                 ai_timeout_seconds=1,ai_batch_size=2)
        rows=[Row(partition=0,offset=i,**self.frame(i,native=True)) for i in range(3)]
        with patch.object(stream_job,'get_settings',return_value=settings),patch('httpx.Client',Client):
            stream_job.send_partition(rows)
        assert [len(body['frames']) for _,body in calls]==[2,1]
        assert all(url=='http://unused/v1/pipeline' for url,_ in calls)
        assert all(f['source_jpeg_b64']=='native-pixels' and 'partition' not in f
                   for _,body in calls for f in body['frames'])


if __name__=='__main__':unittest.main(verbosity=2)
