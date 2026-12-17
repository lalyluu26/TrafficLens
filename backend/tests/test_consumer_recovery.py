"""Coordinator, ambiguous commit and rebalance recovery without live services."""
import json
import threading
import types
import sys
import pytest
from trafficlens.infra.bus import KafkaBus


class Stop:
    stopped = False
    def is_set(self):return self.stopped
    def wait(self, _):return self.stopped
    def set(self):self.stopped=True


class Partition:
    def __init__(self, topic='events', partition=0, offset=-1001):
        self.topic,self.partition,self.offset=topic,partition,offset


class Message:
    def __init__(self, offset, partition=0):self.n,self.p=offset,partition
    def topic(self):return 'events'
    def partition(self):return self.p
    def offset(self):return self.n
    def error(self):return None
    def value(self):return json.dumps({'n':self.n}).encode()


@pytest.mark.parametrize('failure', ['coordinator','ambiguous','handler','poll','rebalance','create'])
def test_rejoin_never_skips_uncommitted_events_or_repeats_success(monkeypatch,failure):
    stop=Stop();committed={};handled=[];clients=[];failed=[False];recoveries=[]
    class Consumer:
        def __init__(self,config):
            assert not config['enable.auto.commit'] and not config['enable.auto.offset.store']
            self.position=0;self.join=False;self.closed=False;clients.append(self)
            if failure=='create' and not failed[0]:failed[0]=True;raise RuntimeError('connect failed')
        def subscribe(self,topics,on_assign):self.callback=on_assign
        def committed(self,parts,timeout):return [Partition(offset=committed.get(0,-1001))]
        def get_watermark_offsets(self,p,timeout):return (0,0 if len(clients)==1 or (failure=='create' and len(clients)==2) else 3)
        def assign(self,parts):self.position=parts[0].offset;self.join=True
        def poll(self,timeout):
            if not self.join:self.callback(self,[Partition()])
            if failure=='poll' and not failed[0]:failed[0]=True;raise RuntimeError('transport down')
            msg=Message(self.position);self.position+=1;return msg
        def commit(self,message,asynchronous):
            if not failed[0] and failure in ['coordinator','ambiguous','rebalance']:
                failed[0]=True
                if failure=='ambiguous':committed[0]=message.offset()+1
                raise RuntimeError('Commit failed: Local: Waiting for coordinator')
            committed[0]=message.offset()+1
            if message.offset()==2:stop.set()
        def close(self):self.closed=True
    def handler(topic,payload):
        if failure=='handler' and not failed[0]:failed[0]=True;raise RuntimeError('transaction rolled back')
        handled.append(payload['n'])
    monkeypatch.setitem(sys.modules,'confluent_kafka',types.SimpleNamespace(Consumer=Consumer,KafkaError=types.SimpleNamespace(_PARTITION_EOF=-191)))
    bus=KafkaBus.__new__(KafkaBus);bus._bootstrap='fake';bus._client_id='test'
    bus.consume(['events'],'group',handler,stop,on_recovered=lambda:recoveries.append(True))
    assert handled==[0,1,2]
    assert committed=={0:3}
    assert len(clients)>=2 and all(c.closed for c in clients if c.join)
    assert recoveries


def test_new_group_latest_is_resolved_for_every_partition_before_recovery(monkeypatch):
    stop=Stop();committed={};calls=[];clients=[]
    class Consumer:
        def __init__(self,_):clients.append(self);self.positions={};self.join=False
        def subscribe(self,topics,on_assign):self.callback=on_assign
        def committed(self,parts,timeout):return [Partition(partition=p.partition,offset=committed.get(p.partition,-1001)) for p in parts]
        def get_watermark_offsets(self,p,timeout):return (0,10 if len(clients)==1 else 12)
        def assign(self,parts):self.positions={p.partition:p.offset for p in parts};self.join=True
        def poll(self,_):
            if not self.join:self.callback(self,[Partition(partition=0),Partition(partition=1)])
            part=0 if self.positions[0]<11 else 1
            msg=Message(self.positions[part],part);self.positions[part]+=1;return msg
        def commit(self,message,asynchronous):
            if len(clients)==1:raise RuntimeError('rebalance')
            committed[message.partition()]=message.offset()+1
            if message.partition()==1:stop.set()
        def close(self):pass
    monkeypatch.setitem(sys.modules,'confluent_kafka',types.SimpleNamespace(Consumer=Consumer,KafkaError=types.SimpleNamespace(_PARTITION_EOF=-191)))
    bus=KafkaBus.__new__(KafkaBus);bus._bootstrap='fake';bus._client_id='test'
    bus.consume(['events'],'new-group',lambda t,p:calls.append(p['n']),stop)
    assert calls==[10,10]  # one event in each partition, including previously unseen partition1
    assert committed=={0:11,1:11}


def test_retention_gap_does_not_reset_to_latest_or_commit(monkeypatch):
    stop=Stop();commits=[];handled=[]
    class Consumer:
        def __init__(self,_):pass
        def subscribe(self,topics,on_assign):self.callback=on_assign
        def committed(self,parts,timeout):return [Partition(offset=2)]
        def get_watermark_offsets(self,p,timeout):return (5,10)
        def assign(self,parts):raise AssertionError('must not assign a silent reset')
        def poll(self,_):stop.set();self.callback(self,[Partition()])
        def commit(self,**kw):commits.append(kw)
        def close(self):pass
    monkeypatch.setitem(sys.modules,'confluent_kafka',types.SimpleNamespace(Consumer=Consumer,KafkaError=types.SimpleNamespace(_PARTITION_EOF=-191)))
    bus=KafkaBus.__new__(KafkaBus);bus._bootstrap='fake';bus._client_id='test'
    bus.consume(['events'],'group',lambda *a:handled.append(a),stop)
    assert not handled and not commits
