import pickle

import numpy as np
import pytest
import supervision as sv

from aifix_overlay import patches


class ChangingTracks:
    def update(self, detections, **kwargs):
        return detections


def observe(tracker, observations, second):
    image = np.full((500, 600, 3), 90, dtype=np.uint8)
    for _, box, colour, _ in observations:
        x1, y1, x2, y2 = map(int, box)
        image[y1:y2, x1:x2] = colour
    patches.CURRENT_FRAME["image"] = image
    detections = sv.Detections(
        xyxy=np.asarray([o[1] for o in observations], dtype=np.float32),
        tracker_id=np.asarray([o[0] for o in observations]),
        class_id=np.asarray([o[3] for o in observations]),
    )
    return tracker.update(detections, timestamp=second).tracker_id.tolist()


def test_turn_keeps_public_identity_when_inner_tracker_allocates_another_id():
    tracker = patches.SplittingTracker(ChangingTracks(), 0.8)
    cyan = (220, 210, 40)
    assert observe(tracker, [(10, (10, 100, 40, 160), cyan, 3)], 2) == [0]
    assert observe(tracker, [(10, (0, 140, 30, 200), cyan, 3)], 3) == [0]
    tracker = pickle.loads(pickle.dumps(tracker))
    assert observe(tracker, [(20, (40, 205, 75, 270), cyan, 3)], 5) == [0]
    # The old internal ID cannot later give a second object the same public ID.
    result = observe(tracker, [(20, (55, 220, 90, 285), cyan, 3),
                               (10, (250, 100, 280, 160), cyan, 3)], 6)
    assert result[0] == 0 and result[1] != 0


@pytest.mark.parametrize("box,colour,cls,second", [
    ((130, 120, 160, 180), (0, 0, 220), 3, 1),  # another appearance
    ((130, 120, 160, 180), (220, 210, 40), 2, 1),  # another class
    ((130, 120, 160, 180), (220, 210, 40), 3, 4),  # stale track
    ((450, 120, 480, 180), (220, 210, 40), 3, 1),  # implausible jump
])
def test_unrelated_observation_gets_another_id(box, colour, cls, second):
    tracker = patches.SplittingTracker(ChangingTracks(), 0.8)
    assert observe(tracker, [(10, (100, 100, 130, 160), (220, 210, 40), 3)], 0) == [0]
    assert observe(tracker, [(20, box, colour, cls)], second) == [1]


def test_ambiguous_nearby_vehicles_are_not_merged():
    tracker = patches.SplittingTracker(ChangingTracks(), 0.8)
    cyan = (220, 210, 40)
    assert observe(tracker, [(10, (100, 100, 130, 160), cyan, 3),
                             (11, (180, 100, 210, 160), cyan, 3)], 0) == [0, 1]
    assert observe(tracker, [(20, (140, 120, 170, 180), cyan, 3)], 1) == [2]
