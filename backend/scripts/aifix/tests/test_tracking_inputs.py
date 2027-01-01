import pickle

import numpy as np
import pytest
import supervision as sv

from aifix_overlay import patches
from trafficlens.ai.engine import TrackerFactory
from trafficlens.ai.tracking_inputs import deduplicate_vehicles, gate_weak_recovery
from trafficlens.ai.tracking_guard import IdentityGuard


def det(boxes, classes, confidences):
    return sv.Detections(xyxy=np.array(boxes, np.float32).reshape(-1, 4),
                         class_id=np.array(classes, dtype=int), confidence=np.array(confidences, np.float32))


def test_cross_class_duplicate_keeps_high_confidence_without_mutating_input():
    source = det([[10, 10, 60, 80], [11, 10, 60, 79]], [7, 5], [.4, .9])
    result, events = deduplicate_vehicles(source)
    assert len(source) == 2 and len(result) == 1
    assert result.class_id.tolist() == [5] and result.confidence[0] == pytest.approx(.9)
    assert np.array_equal(result.xyxy[0], source.xyxy[1])
    assert events[0]['kept_input'] == 1 and events[0]['removed_input'] == 0


@pytest.mark.parametrize('classes', [[5, 5], [0, 5], [3, 2], [1, 3]])
def test_same_class_or_different_object_groups_are_not_suppressed(classes):
    source = det([[10, 10, 60, 80]]*2, classes, [.8, .9])
    result, events = deduplicate_vehicles(source)
    assert len(result) == 2 and not events


def test_nearby_partially_occluded_vehicles_are_retained():
    source = det([[10, 10, 60, 80], [25, 10, 75, 80], [100, 10, 150, 80]], [2, 7, 5], [.9, .7, .8])
    result, events = deduplicate_vehicles(source)
    assert len(result) == 3 and not events


def test_confidence_ties_preserve_first_hypothesis_and_original_order():
    source = det([[10, 10, 60, 80], [10, 10, 60, 80], [100, 10, 120, 40]], [5, 7, 3], [.7, .7, .9])
    result, events = deduplicate_vehicles(source)
    assert result.class_id.tolist() == [5, 3]
    assert events[0]['kept_input'] == 0


def test_empty_or_missing_class_confidence_metadata_is_safe():
    assert len(deduplicate_vehicles(sv.Detections.empty())[0]) == 0
    source = sv.Detections(xyxy=np.array([[0, 0, 10, 10]]*2, np.float32))
    assert len(deduplicate_vehicles(source)[0]) == 2
    with pytest.raises(ValueError):
        deduplicate_vehicles(source, 0)


def test_real_tracker_receives_one_hypothesis_and_survives_checkpoint():
    tracker = patches.LowFpsTrackerFactory(TrackerFactory(5, 3.), .5, .3, .25, .8).create()
    patches.CURRENT_FRAME['image'] = None
    ids = []
    for step in range(4):
        source = det([[100+step, 100, 160+step, 180]]*2, [5, 7], [.9, .4])
        result = tracker.update(source, timestamp=step*.2)
        assert len(result) == 1 and len(tracker.input_cleanup_events) == 1
        ids.extend(int(t) for t in result.tracker_id if t >= 0)
        tracker = pickle.loads(pickle.dumps(tracker))
    assert len(ids) == 3 and len(set(ids)) == 1


def guard_record(g, inner=7, box=(100,100,140,180), cls=3, second=.2):
    return g.assign(inner,box,cls,.9,None,second,(500,300),{inner})


def test_weak_box_recovers_one_recent_motorbike_and_preserves_original_confidence():
    guard=IdentityGuard(fps=5)
    guard_record(guard)
    source=det([[102,100,142,180]],[3],[.15])
    result,events=gate_weak_recovery(source,guard,.4)
    assert len(result)==1 and result.confidence[0]==pytest.approx(.15)
    assert events[0]['accepted'] and events[0]['matched_inner']==7


def test_weak_box_cannot_create_track_without_confirmed_history():
    result,events=gate_weak_recovery(det([[100,100,140,180]],[3],[.2]),IdentityGuard(fps=5),.4)
    assert len(result)==0 and not events[0]['accepted']


@pytest.mark.parametrize('cls,second',[(2,.4),(3,1.),(3,None),(3,.2)])
def test_recovery_rejects_wrong_class_stale_or_missing_time(cls,second):
    guard=IdentityGuard(fps=5);guard_record(guard)
    result,events=gate_weak_recovery(det([[100,100,140,180]],[cls],[.2]),guard,second)
    assert len(result)==0 and not events[0]['accepted']


def test_recovery_does_not_add_duplicate_when_strong_box_already_covers_track():
    guard=IdentityGuard(fps=5);guard_record(guard)
    result,events=gate_weak_recovery(det([[100,100,140,180]]*2,[3,3],[.9,.2]),guard,.4)
    assert len(result)==1 and result.confidence[0]==pytest.approx(.9)
    assert not events[0]['accepted']


def test_recovery_does_not_choose_between_two_equally_close_vehicles():
    guard=IdentityGuard(fps=5);guard_record(guard,7);guard_record(guard,8)
    result,events=gate_weak_recovery(det([[100,100,140,180]],[3],[.2]),guard,.4)
    assert len(result)==0 and not events[0]['accepted']


def test_real_bytetrack_recovers_weak_detection_after_checkpoint():
    tracker=patches.LowFpsTrackerFactory(TrackerFactory(5,3.),.5,.3,.25,.8).create()
    patches.CURRENT_FRAME['image']=None
    source=lambda confidence:det([[100,100,140,180]],[3],[confidence])
    assert tracker.update(source(.9),timestamp=0).tracker_id.tolist()==[-1]
    identity=tracker.update(source(.9),timestamp=.2).tracker_id.item()
    tracker=pickle.loads(pickle.dumps(tracker))
    result=tracker.update(source(.15),timestamp=.4)
    assert result.tracker_id.tolist()==[identity]
    assert result.confidence[0]==pytest.approx(.15)
    assert tracker.weak_recovery_events[0]['accepted']
