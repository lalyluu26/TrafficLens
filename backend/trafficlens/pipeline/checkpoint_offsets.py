"""Bootstrap monitoring from Spark's durable commit log, never from uncommitted offset files."""
import json
from pathlib import Path
from ..core.util import utcnow
from ..db.models import PipelineOffsetRow


def restore_committed_offsets(settings, db):
    root = Path(settings.spark_checkpoint_dir)
    commits = root / "commits"
    if not commits.is_dir():
        return 0
    batches = [int(path.name) for path in commits.iterdir() if path.is_file() and path.name.isdigit()]
    if not batches:
        return 0
    batch = max(batches)
    offset_file = root / "offsets" / str(batch)
    if not offset_file.is_file():
        raise RuntimeError(f"Committed Spark batch {batch} has no offset log")
    lines = offset_file.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "v1":
        raise RuntimeError("Unsupported Spark checkpoint offset version")
    offsets = None
    for line in lines[1:]:
        payload = json.loads(line)
        if settings.topic_frames in payload:
            offsets = payload[settings.topic_frames]
    if offsets is None:
        raise RuntimeError("Committed Spark checkpoint does not match the frame topic")
    with db.session() as session:
        for partition, value in offsets.items():
            if int(value) < 0:
                raise RuntimeError("Committed Kafka offset is not concrete")
            existing = session.get(PipelineOffsetRow, int(partition))
            # The checkpoint is authoritative, including an upgrade from an old
            # driver that reported its offsets before committing the batch.
            if existing is None or existing.next_offset != int(value):
                session.merge(PipelineOffsetRow(partition=int(partition), next_offset=int(value), updated_at=utcnow()))
    return len(offsets)
