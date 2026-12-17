"""Receipt accounting and commit acknowledgements on the existing Spark path."""
from pathlib import Path
from sqlalchemy import select, func
from ..core.util import utcnow
from ..db.models import RunRow, SparkReceiptRow, SparkCommitRow
from ..db.locking import pipeline_lock
from .messages import ProgressMessage
from .checkpoint_offsets import restore_committed_offsets


def receive(db, bus, settings, records):
    """Metadata only (never image bytes). Kafka coordinates deduplicate batch retries."""
    by_run = {}
    with db.session() as s:
        pipeline_lock(s, shared=True)
        for frame in records:
            if s.get(RunRow, frame['run_id']) is None:
                continue
            identity = (frame['partition'], frame['offset'])
            if s.get(SparkReceiptRow, identity) is None:
                s.add(SparkReceiptRow(**{k: frame[k] for k in ('partition', 'offset', 'run_id', 'frame_no')},
                                      final=int(frame['final'])))
            by_run.setdefault(frame['run_id'], []).append(frame)
        s.flush()
        for rid, frames in by_run.items():
            last = max(frames, key=lambda f: f['frame_no'])
            run = s.get(RunRow, rid)
            by_run[rid] = ProgressMessage(run_id=rid, camera_id=run.camera_id, stage='spark',
                value=last['duration'] if last['final'] else last['offset_ms']//1000,
                total_frames=receipt_statistics(s, rid)['unique'],
                finished=any(f['final'] for f in frames))
    for payload in by_run.values():
        bus.publish(settings.topic_progress, payload.camera_id, payload.model_dump())
    bus.flush(30)
    return by_run


def stage_commit(db, batch_id, received):
    with db.session() as s:
        pipeline_lock(s, shared=True)
        for rid, payload in received.items():
            if s.get(RunRow, rid) is not None and s.get(SparkCommitRow, (batch_id, rid)) is None:
                value = payload.model_copy(update={'stage': 'committed'}).model_dump()
                s.add(SparkCommitRow(batch_id=batch_id, run_id=rid, payload=value, delivered=0))


def acknowledge_commits(settings, db, bus):
    """Retryable relay: Spark writes commits/<batch> AFTER foreachBatch returns."""
    root = Path(settings.spark_checkpoint_dir) / 'commits'
    committed = [int(p.name) for p in root.glob('*') if p.name.isdigit()]
    latest = max(committed, default=-1)
    restore_committed_offsets(settings, db)
    with db.session() as s:
        pending = list(s.scalars(select(SparkCommitRow).where(SparkCommitRow.delivered == 0)))
    for intent in pending:
        # A later committed batch proves earlier sequential batches committed,
        # even after Spark retires older files. Capture this bound BEFORE offset
        # restoration so a new commit cannot be published ahead of monitor offsets.
        if intent.batch_id > latest:
            continue
        payload = ProgressMessage.model_validate(intent.payload)
        payload.at = utcnow().timestamp()
        bus.publish(settings.topic_progress, payload.camera_id, payload.model_dump())
        bus.flush(30)
        with db.session() as s:
            row = s.get(SparkCommitRow, (intent.batch_id, intent.run_id))
            if row:
                row.delivered = 1


def receipt_statistics(session, run_id):
    images = (SparkReceiptRow.run_id == run_id, SparkReceiptRow.final == 0)
    total = session.scalar(select(func.count()).select_from(SparkReceiptRow).where(*images))
    unique = session.scalar(select(func.count(func.distinct(SparkReceiptRow.frame_no))).where(*images))
    return {'received': total, 'unique': unique, 'duplicates': total - unique}
