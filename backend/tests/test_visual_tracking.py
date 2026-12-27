import cv2
import numpy as np
from trafficlens.services.visual_tracking import extend_boxes


def make_video(tmp_path, occlusion="partial"):
    path = tmp_path / "crossing.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    assert writer.isOpened()
    rng = np.random.default_rng(7)
    detail = rng.integers(0, 50, (64, 48, 1), dtype=np.uint8)
    target = np.concatenate([180 + detail, 170 + detail, 20 + detail], axis=2)
    for index in range(180):
        image = np.full((240, 320, 3), 70, dtype=np.uint8)
        x, y = 20 + 2 * index, 75
        right = min(320, x + 48)
        if x < 320:
            image[y:y + 64, x:right] = target[:, :right - x]
        if occlusion == "partial" and 45 <= index <= 65:
            # A red object crosses in front, while part of the cyan object stays visible.
            other = 240 - 2 * index
            image[y + 25:y + 68, other:other + 35] = (20, 20, 220)
        elif occlusion == "full" and index >= 45 and x < 320:
            image[y:y + 64, x:right] = 70
        writer.write(image)
    writer.release()
    return path


def seed():
    return [[500, 50 / 320, 75 / 240, 98 / 320, 139 / 240]]


def test_visible_target_is_followed_through_a_crossing_object_until_it_leaves(tmp_path):
    capture = cv2.VideoCapture(str(make_video(tmp_path)))
    try:
        result = extend_boxes(capture, seed())
    finally:
        capture.release()
    assert result[0] == seed()[0]
    assert 4500 <= result[-1][0] < 5100
    for second in (1.6, 1.9, 2.2, 2.5, 3.0):
        sample = min(result, key=lambda sample: abs(sample[0] - second * 1000))
        assert abs(sample[0] - second * 1000) < 120
        center = (sample[1] + sample[3]) / 2 * 320
        assert abs(center - (20 + 60 * second + 24)) < 16
    assert all(0 <= coordinate <= 1 for sample in result for coordinate in sample[1:])


def test_full_occlusion_stops_without_holding_a_box_on_the_background(tmp_path):
    capture = cv2.VideoCapture(str(make_video(tmp_path, "full")))
    try:
        result = extend_boxes(capture, seed())
    finally:
        capture.release()
    assert 1000 <= result[-1][0] < 1700


def test_work_is_bounded_for_long_videos(tmp_path):
    capture = cv2.VideoCapture(str(make_video(tmp_path, "none")))
    try:
        result = extend_boxes(capture, seed(), max_seconds=1)
    finally:
        capture.release()
    assert 1300 <= result[-1][0] <= 1500


def test_no_video_or_no_observations_preserves_existing_data():
    capture = cv2.VideoCapture()
    assert extend_boxes(capture, seed()) == seed()
    assert extend_boxes(capture, []) == []
