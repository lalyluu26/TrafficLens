"""Run ONLY against the isolated bug0304 broker, never the production broker."""
import json,time,threading,uuid,pathlib
from confluent_kafka import Producer,Consumer as RealConsumer,TopicPartition,KafkaError,KafkaException
from confluent_kafka.admin import AdminClient,NewTopic
import confluent_kafka
from trafficlens.infra.bus import KafkaBus

address='trafficlens-bug0304-kafka:19092'
topic='bug0304-'+uuid.uuid4().hex;group=topic+'-consumer'
admin=AdminClient({'bootstrap.servers':address})
for attempt in range(60):
    try:
        admin.list_topics(timeout=2)
        admin.create_topics([NewTopic(topic,1,1)])[topic].result(15)
        break
    except Exception:
        if attempt==59:raise
        time.sleep(1)
producer=Producer({'bootstrap.servers':address})
producer.produce(topic,json.dumps({'n':0}).encode());assert producer.flush(20)==0
stop=threading.Event();calls=[];recoveries=[];instances=[];fault=[False]
class RecoveryConsumer:
    def __init__(self,config):self.real=RealConsumer(config);instances.append(self)
    def __getattr__(self,key):return getattr(self.real,key)
    def commit(self,*a,**kw):
        if not fault[0]:
            fault[0]=True
            raise KafkaException(KafkaError(KafkaError._WAIT_COORD,'injected lost coordinator commit'))
        return self.real.commit(*a,**kw)
confluent_kafka.Consumer=RecoveryConsumer
def handle(_topic,payload):
    calls.append(payload['n'])
    if payload['n']==0:
        pathlib.Path('/tmp/first-handled').write_text('ready')
        deadline=time.time()+100
        while not pathlib.Path('/tmp/release-handler').exists():
            assert time.time()<deadline
            time.sleep(.1)
    if payload['n']==2:stop.set()
bus=KafkaBus.__new__(KafkaBus);bus._bootstrap=address;bus._client_id=topic
thread=threading.Thread(target=bus.consume,args=([topic],group,handle,stop,True),
    kwargs={'on_recovered':lambda:recoveries.append(time.time())})
thread.start()
deadline=time.time()+100
while not pathlib.Path('/tmp/release-handler').exists():
    assert time.time()<deadline
    time.sleep(.1)
for n in [1,2]:producer.produce(topic,json.dumps({'n':n}).encode())
assert producer.flush(90)==0
thread.join(120)
assert not thread.is_alive(), 'consumer failed to recover'
reader=RealConsumer({'bootstrap.servers':address,'group.id':group,'enable.auto.commit':False})
offset=reader.committed([TopicPartition(topic,0)],timeout=20)[0].offset;reader.close()
assert calls==[0,1,2],calls
assert len(instances)>=2 and len(recoveries)>=2
assert offset==3,offset
print(json.dumps({'PASS':True,'handled':calls,'committed_offset':offset,'clients':len(instances),
    'recoveries':len(recoveries),'topic':topic,'group':group,
    'scope':'isolated broker stop/start plus injected WAIT_COORD before first commit'}),flush=True)
