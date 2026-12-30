from __future__ import annotations

import pickle

import numpy as np
import pytest
from nlsearch_overlay import deepsort_fix

from trafficlens.ai.deep_sort.tracker import Tracker
from trafficlens.ai.deepsort_tracker import DeepSortTracker

BOXES = [("car", 0.9, (10.0, 10.0, 110.0, 90.0)), ("car", 0.9, (500.0, 300.0, 620.0, 380.0)), ("car", 0.9, (200.0, 100.0, 300.0, 180.0))]
VECTORS = np.eye(3, 512, dtype=np.float32)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(Tracker, "update", Tracker.update)  # restores the original after the test
    deepsort_fix.install()
    deepsort_fix.install()  # a second call must not wrap twice


def follow(tracker, frames, last_frame=(5, 12, 20)):
    """Vehicle i is visible until last_frame[i]; returns the track numbers seen per vehicle."""
    seen = [set(), set(), set()]
    for f in frames:
        visible = [i for i in range(3) if f < last_frame[i]]
        out = tracker.update_detections([BOXES[i] for i in visible], float(f), VECTORS[visible] if visible else None)
        for number, _, _, box, _ in out:
            seen[min(visible, key=lambda i: abs(BOXES[i][2][0] - box[0]))].add(number)
    return seen


def test_vehicles_leaving_one_after_the_other(patched):
    seen = follow(DeepSortTracker(max_age=3, n_init=3), range(40))
    assert [len(s) for s in seen] == [1, 1, 1] and len(set.union(*seen)) == 3


def test_a_checkpoint_that_already_holds_a_deleted_track(patched):
    tracker = DeepSortTracker(max_age=3, n_init=3)
    first = follow(tracker, range(10))  # vehicle 0 is gone and archived
    tracker = pickle.loads(pickle.dumps(tracker))
    tracker.tracker.metric4deltrack.samples = {"cam_1": {"feature": [VECTORS[0]]}}  # as the original leaves it
    assert follow(tracker, range(10, 40))[2] == first[2]
