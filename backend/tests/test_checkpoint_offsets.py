import json
import pytest
from trafficlens.pipeline.checkpoint_offsets import restore_committed_offsets
from trafficlens.db.models import PipelineOffsetRow


def test_monitor_offsets_restore_only_a_committed_spark_batch(container, tmp_path):
    settings = container.ctx.settings
    settings.spark_checkpoint_dir = str(tmp_path)
    (tmp_path / "commits").mkdir()
    (tmp_path / "offsets").mkdir()
    (tmp_path / "commits" / "1").write_text('v1\n{}', encoding="utf-8")
    for batch, offset in ((1, 5), (2, 9)):
        (tmp_path / "offsets" / str(batch)).write_text('v1\n{}\n' + json.dumps({settings.topic_frames: {"0": offset}}), encoding="utf-8")
    assert restore_committed_offsets(settings, container.ctx.db) == 1
    with container.ctx.db.session() as s:
        assert s.get(PipelineOffsetRow, 0).next_offset == 5
        s.get(PipelineOffsetRow, 0).next_offset = 9  # legacy pre-commit reporting
    restore_committed_offsets(settings, container.ctx.db)
    with container.ctx.db.session() as s:
        assert s.get(PipelineOffsetRow, 0).next_offset == 5


def test_missing_committed_offset_log_is_not_silently_ignored(container, tmp_path):
    container.ctx.settings.spark_checkpoint_dir = str(tmp_path)
    (tmp_path / "commits").mkdir()
    (tmp_path / "commits" / "1").write_text('v1\n{}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="has no offset log"):
        restore_committed_offsets(container.ctx.settings, container.ctx.db)
