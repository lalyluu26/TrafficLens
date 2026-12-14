"""Latency regression tests; fixtures use isolated fake AI and temporary stores."""
import math

import pytest

from trafficlens.pipeline.latency import image_ack_latency
from trafficlens.services.metrics import PipelineMetrics
from test_durable_pipeline import frames_for, worker


@pytest.mark.parametrize('marker_separate', [False, True])
def test_image_batches_use_their_own_origin_not_marker(client, container, bus, tmp_path, marker_separate):
    _, frames = frames_for(client, container, bus, tmp_path)
    images, marker = frames[:-1], frames[-1]
    for f in images:
        f['produced_at'] = 1000 + f['frame_no']
    marker['produced_at'] = 9000  # Deliberately later than every image and the ack clock.
    actor = worker(container, bus)
    actor.settings.ai_batch_size = 2
    if marker_separate:
        actor.process(images)
        actor = worker(container, bus)  # A checkpoint boundary must not invent an image sample.
        actor.process([marker])
    else:
        actor.process(frames)
    events = [p for topic, _, p in bus.published if topic == container.ctx.settings.topic_progress
              and p.get('stage') == 'indexed']
    measured = [p for p in events if p.get('latency_seconds') is not None]
    assert len(measured) == math.ceil(len(images) / 2)
    for p in measured:
        last_image = images[p['total_frames'] - 1]
        assert p['latency_kind'] == 'batch_frame_ack'
        assert p['latency_produced_at'] == last_image['produced_at']
        assert p['latency_seconds'] == pytest.approx(p['at'] - last_image['produced_at'], abs=1e-6)
        assert not p['finished'] and p['frames'] > 0
    assert any(p['finished'] and p['frames'] == 0 and p['latency_seconds'] is None for p in events)


@pytest.mark.parametrize('legacy_checkpoint', [False, True])
def test_failed_output_retains_image_latency_origin_on_retry(client, container, bus, tmp_path, monkeypatch, legacy_checkpoint):
    import pickle
    from trafficlens.db.models import PipelineStateRow
    _, frames = frames_for(client, container, bus, tmp_path)
    actor = worker(container, bus)
    original = actor.sink.write
    monkeypatch.setattr(actor.sink, 'write', lambda _: (_ for _ in ()).throw(OSError('test write failure')))
    with pytest.raises(OSError):
        actor.process(frames)
    with container.ctx.db.session() as session:
        row = session.get(PipelineStateRow, frames[0]['run_id'])
        saved = pickle.loads(row.state)
        image_events = [p for _, _, p in saved['events'] if p.get('latency_kind') == 'batch_frame_ack']
        assert image_events
        assert all(p['latency_produced_at'] == frames[p['total_frames'] - 1]['produced_at'] for p in image_events)
        if legacy_checkpoint:
            saved['produced_at'] = frames[-1]['produced_at']
            for _, _, p in saved['events']:
                p.pop('latency_produced_at', None)
                p.pop('latency_kind', None)
            row.state = pickle.dumps(saved)
    monkeypatch.setattr(actor.sink, 'write', original)
    replacement = worker(container, bus)
    replacement.process(frames)
    indexed = [p for _, _, p in bus.published if p.get('stage') == 'indexed']
    measured = [p for p in indexed if p.get('latency_seconds') is not None]
    if legacy_checkpoint:
        assert indexed and not measured
        assert any(p['finished'] for p in indexed)
    else:
        assert measured
        assert all(p['latency_seconds'] == pytest.approx(p['at'] - p['latency_produced_at']) for p in measured)


def test_metrics_average_batches_not_frame_counts_and_ignore_legacy_or_marker():
    metrics = PipelineMetrics()
    metrics.record_stage('indexed', 2, 100, 10, event_id='a', latency_kind='batch_frame_ack')
    metrics.record_stage('indexed', 20, 101, 30, event_id='b', latency_kind='batch_frame_ack')
    metrics.record_stage('indexed', 20, 102, 999, event_id='b', latency_kind='batch_frame_ack')
    metrics.record_stage('indexed', 0, 103, 999, latency_kind='batch_frame_ack')
    metrics.record_stage('ai', 2, 104, 999, latency_kind='batch_frame_ack')
    metrics.record_stage('indexed', 2, 105, 999)  # Legacy event has no reliable image origin.
    for invalid in [float('nan'), float('inf'), -1]:
        metrics.record_stage('indexed', 2, 106, invalid, latency_kind='batch_frame_ack')
    assert metrics.batch_frame_ack_latency() == (20, 2)
    for n in range(200):
        metrics.record_stage('indexed', 1, 200 + n, 40, event_id=n, latency_kind='batch_frame_ack')
    assert metrics.batch_frame_ack_latency() == (40, 200)


def test_wall_clock_validation():
    assert image_ack_latency(10, 12.5) == 2.5
    assert image_ack_latency(10, 10) == 0
    for origin, ack in [(None, 12), (0, 12), (13, 12), (float('nan'), 12), (10, float('inf'))]:
        assert image_ack_latency(origin, ack) is None
