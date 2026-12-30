from __future__ import annotations

import numpy as np
import pytest
from nlsearch_overlay.detector import TwoDetectors, iou, merge

A, NEAR_A, B = (100.0, 100.0, 300.0, 200.0), (105.0, 102.0, 305.0, 204.0), (500.0, 100.0, 600.0, 180.0)
CAB_OF_A = (220.0, 105.0, 300.0, 200.0)


def run(base, second):
    return sorted(merge(base, second, 0.5))


def test_iou():
    assert iou(A, A) == 1.0 and iou(A, B) == 0.0
    assert iou((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(1 / 3)


def test_vehicles_the_base_detector_missed_are_added():
    assert run([("car", 0.7, B)], [("truck", 0.5, A)]) == [("car", 0.7, B), ("truck", 0.5, A)]
    assert run([], [("car", 0.5, A)]) == [("car", 0.5, A)]


def test_a_vehicle_both_see_keeps_the_base_box():
    assert run([("car", 0.8, A)], [("truck", 0.9, NEAR_A)]) == [("car", 0.8, A)]


def test_the_cab_of_a_known_truck_is_not_a_second_vehicle():
    assert iou(CAB_OF_A, A) < 0.5
    assert run([("car", 0.8, A)], [("car", 0.7, CAB_OF_A)]) == [("car", 0.8, A)]


def test_one_vehicle_returned_twice_is_added_once():
    assert run([], [("truck", 0.6, A), ("bus", 0.7, NEAR_A)]) == [("bus", 0.7, NEAR_A)]


def test_motorbikes_stay_and_other_classes_of_the_second_detector_are_ignored():
    base = [("motorcycle", 0.6, A), ("car", 0.7, B)]
    assert run(base, [("truck", 0.6, NEAR_A)]) == sorted([*base, ("truck", 0.6, NEAR_A)])
    assert run(base, [("person", 0.9, (700.0, 0.0, 800.0, 90.0))]) == sorted(base)
    assert run(base, []) == sorted(base)


def test_wrapper_keeps_the_base_interface_and_limits_the_second_detector():
    class Fake:
        def __init__(self, found, **attributes):
            self.found = found
            self.__dict__.update(attributes)

        def detect(self, image):
            return self.found

    second = Fake([("truck", 0.6, B)], names={0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}, class_ids=[0, 2, 3, 5, 7])
    detector = TwoDetectors(Fake([("car", 0.8, A)], confidence=0.4), second, 0.5)
    assert detector.detect(np.zeros((10, 10, 3), np.uint8)) == [("car", 0.8, A), ("truck", 0.6, B)]
    assert detector.confidence == 0.4 and second.class_ids == [2, 5, 7]
