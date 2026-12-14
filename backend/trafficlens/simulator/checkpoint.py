"""Producer cursor is independent of the durable AI/tracker checkpoint.

An intent precedes each send. Only broker acknowledgements advance the contiguous
cursor. Crash ambiguity may require replay; normal pause flushes callbacks before ack.
"""
import uuid
from sqlalchemy import select, func
from ..db.models import ProducerStateRow, ProducerDeliveryRow, RunRow, PipelineStateRow
from ..db.locking import pipeline_lock


class ProducerCheckpoint:
    def __init__(self, db, run_id):
        self.db, self.run_id = db, run_id

    def position(self):
        with self.db.session() as s:
            pipeline_lock(s, shared=True)
            row = s.get(ProducerStateRow, self.run_id)
            if row is None:
                run = s.get(RunRow, self.run_id)
                if run is None:
                    raise RuntimeError("Producer run was removed")
                # Additive upgrade for an unfinished legacy run. Never rewrite completed runs.
                cursor = (run.progress or {}).get("kafka", {}).get("frames", 0)
                row = ProducerStateRow(run_id=self.run_id, next_frame=cursor, generated_frames=cursor,
                                       eof=0, command_at=0)
                s.add(row)
            return row.next_frame, bool(row.eof)

    def has_capacity(self, sequence: int, limit: int) -> bool:
        """Bound outstanding frames using the durable index cursor, including on resume."""
        if not limit or sequence < limit:
            return True
        with self.db.session() as session:
            last = session.scalar(select(PipelineStateRow.last_frame).where(
                PipelineStateRow.run_id == self.run_id))
            if last is None and session.get(RunRow, self.run_id) is None:
                raise RuntimeError("Producer run was removed")
        indexed = 0 if last is None else last + 1
        return sequence - indexed < limit

    def command(self, at):
        with self.db.session() as s:
            pipeline_lock(s, shared=True)
            row = s.scalar(select(ProducerStateRow).where(ProducerStateRow.run_id == self.run_id).with_for_update())
            if at < row.command_at:
                return False
            row.command_at = at
            return True

    def prepare(self, frame):
        with self.db.session() as s:
            pipeline_lock(s, shared=True)
            row = s.scalar(select(ProducerStateRow).where(ProducerStateRow.run_id == self.run_id).with_for_update())
            if row is None:
                raise RuntimeError("Producer checkpoint was removed")
            replay = s.scalar(select(ProducerDeliveryRow.id).where(
                ProducerDeliveryRow.run_id == self.run_id, ProducerDeliveryRow.frame_no == frame.frame_no,
                ProducerDeliveryRow.final == int(frame.final)).limit(1)) is not None
            delivery = ProducerDeliveryRow(id=uuid.uuid4().hex, run_id=self.run_id, frame_no=frame.frame_no,
                                           final=int(frame.final), replay=int(replay), confirmed=0)
            s.add(delivery)
            if not frame.final:
                row.generated_frames = max(row.generated_frames, frame.frame_no + 1)
            return delivery.id

    def acknowledge(self, delivery_id):
        with self.db.session() as s:
            pipeline_lock(s, shared=True)
            row = s.scalar(select(ProducerStateRow).where(ProducerStateRow.run_id == self.run_id).with_for_update())
            delivery = s.get(ProducerDeliveryRow, delivery_id)
            if row is None or delivery is None or delivery.confirmed:
                return
            delivery.confirmed = 1
            s.flush()
            acked = set(s.scalars(select(ProducerDeliveryRow.frame_no).where(
                ProducerDeliveryRow.run_id == self.run_id, ProducerDeliveryRow.confirmed == 1,
                ProducerDeliveryRow.final == 0, ProducerDeliveryRow.frame_no >= row.next_frame)))
            while row.next_frame in acked:
                row.next_frame += 1
            row.eof = int(s.scalar(select(ProducerDeliveryRow.id).where(
                ProducerDeliveryRow.run_id == self.run_id, ProducerDeliveryRow.confirmed == 1,
                ProducerDeliveryRow.final == 1, ProducerDeliveryRow.frame_no == row.next_frame).limit(1)) is not None)


def frame_statistics(session, run_id):
    producer = session.get(ProducerStateRow, run_id)
    if producer is None:
        return None  # historical counters are unknown, never invent zero duplicates
    images = (ProducerDeliveryRow.run_id == run_id, ProducerDeliveryRow.final == 0)
    attempts = session.scalar(select(func.count()).select_from(ProducerDeliveryRow).where(*images))
    confirmed = session.scalar(select(func.count()).select_from(ProducerDeliveryRow).where(*images, ProducerDeliveryRow.confirmed == 1))
    unique = session.scalar(select(func.count(func.distinct(ProducerDeliveryRow.frame_no))).where(*images, ProducerDeliveryRow.confirmed == 1))
    replayed = session.scalar(select(func.count()).select_from(ProducerDeliveryRow).where(*images, ProducerDeliveryRow.replay == 1, ProducerDeliveryRow.confirmed == 1))
    return {"generated": producer.generated_frames, "acknowledged": producer.next_frame,
            "sendAttempts": attempts, "sent": confirmed, "unique": unique,
            "duplicates": confirmed - unique, "replayed": replayed, "unconfirmed": attempts - confirmed}
