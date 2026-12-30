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
        elif occlusion == "nearby":
            other = 242 - 2 * index
            if other >= 0:
                image[146:210, other:other + 48] = (20, 20, 220)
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


def test_best_shot_recovers_first_frame_and_rejects_wrong_vehicle_on_both_sides(tmp_path):
    capture = cv2.VideoCapture(str(make_video(tmp_path, "nearby")))
    # The same tracker ID jumped between vehicles. Only the best shot and 2 s are correct.
    wrong = [212 / 320, 146 / 240, 260 / 320, 210 / 240]
    anchor = [1500, 110 / 320, 75 / 240, 158 / 320, 139 / 240]
    confirmed = [2000, 140 / 320, 75 / 240, 188 / 320, 139 / 240]
    samples = [[500, *wrong], anchor, confirmed, [2500, 92 / 320, 146 / 240, 140 / 320, 210 / 240]]
    try:
        result = extend_boxes(capture, samples, anchor_ms=1500, two_wheeler=True)
    finally:
        capture.release()
    assert result[0][0] == 0 and result[-1][0] >= 4500
    assert all(a[0] < b[0] for a, b in zip(result, result[1:]))
    for ms, left, top, right, bottom in result:
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
        if ms < 4000:
            assert abs((left + right) * 160 - (44 + .06 * ms)) < 6
            assert abs((top + bottom) * 120 - 107) < 6
    assert samples[0] == [500, *wrong]  # stored evidence is immutable


def test_reverse_stops_before_appearance_instead_of_drawing_on_empty_road(tmp_path):
    path = tmp_path / "enter.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    rng = np.random.default_rng(12)
    target = rng.integers(0, 40, (64, 48, 1), dtype=np.uint8) + np.uint8([180, 170, 20])
    for index in range(91):
        image = np.full((240, 320, 3), 70, dtype=np.uint8)
        if index >= 30:
            image[75:139, 50:98] = target
        writer.write(image)
    writer.release()
    capture = cv2.VideoCapture(str(path))
    try:
        result = extend_boxes(capture, [[2500, *seed()[0][1:]]], anchor_ms=2500)
    finally:
        capture.release()
    assert 1000 <= result[0][0] < 1100
