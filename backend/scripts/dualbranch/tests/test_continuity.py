import numpy as np

from dualbranch_overlay.continuity import Fragment, join_fragments


def fragment(id, start, end, x=0.1):
    return Fragment(id, [[start, x, 0.2, x + 0.04, 0.3], [end, x, 0.25, x + 0.04, 0.35]], 1000, 700)


def test_turn_fragments_are_joined_in_either_direction():
    first = fragment("before turn", 2000, 3000)
    second = fragment("after turn", 5000, 9000, 0.15)
    colour = np.array([0.0, 1.0])
    expected = first.samples + second.samples
    feature = lambda part, index: colour
    assert join_fragments(first, [first, second], feature) == expected
    assert join_fragments(second, [first, second], feature) == expected


def test_appearance_ambiguity_and_missing_frames_leave_the_track_separate():
    first = fragment("first", 2000, 3000)
    second = fragment("second", 5000, 9000, 0.15)
    other = fragment("other", 5000, 9000, 0.15)
    colours = {"first": np.array([0.0, 1.0]), "second": np.array([1.0, 0.0])}
    assert join_fragments(first, [first, second], lambda part, index: colours[part.id]) == first.samples
    assert join_fragments(first, [first, second, other], lambda part, index: np.array([1.0])) == first.samples
    assert join_fragments(first, [first, second], lambda part, index: None) == first.samples


def test_overlapping_or_distant_fragments_are_not_joined():
    first = fragment("first", 2000, 3000)
    overlap = fragment("overlap", 2500, 4000)
    late = fragment("late", 7000, 9000)
    far = fragment("far", 4000, 5000, 0.8)
    assert join_fragments(first, [first, overlap, late, far], lambda part, index: np.array([1.0])) == first.samples
