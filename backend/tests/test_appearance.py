"""Foreground colour, detail verification and quality-aware votes, without model downloads."""

from datetime import datetime, timezone

import cv2
import numpy as np

from trafficlens.ai.appearance import detail_features, foreground_colour, verified_detail_similarity
from trafficlens.pipeline.aggregation import Observation, TrackAggregator


def test_foreground_keeps_white_scooter_panel_and_excludes_green_rider():
    image = np.full((120, 100, 3), 85, np.uint8)
    cv2.ellipse(image, (50, 85), (37, 24), 0, 0, 360, (245, 245, 245), -1)
    cv2.rectangle(image, (37, 8), (65, 72), (20, 190, 30), -1)
    view = foreground_colour(image, [(37, 8, 66, 73)])
    assert view.region == "foreground"
    assert np.count_nonzero((view.image > 220).all(axis=2)) > 1500
    assert not np.any((view.image[:, :, 1] > 150) & (view.image[:, :, 0] < 50))


def test_segmentation_abstains_on_small_or_fully_occluded_crop():
    image = np.full((80, 60, 3), 200, np.uint8)
    assert foreground_colour(image[:10]).reason == "too_small"
    assert foreground_colour(image, [(0, 0, 60, 80)]).reason == "occluded"


def texture(seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(20, 230, (160, 160, 3), dtype=np.uint8)
    return cv2.GaussianBlur(image, (3, 3), 0)


def test_local_details_verify_resized_same_image_but_abstain_on_other_texture():
    original = texture(7)
    query = detail_features(original)
    assert verified_detail_similarity(query, detail_features(cv2.resize(original, (130, 130)))) > 0.5
    assert verified_detail_similarity(query, detail_features(texture(19))) is None
    assert verified_detail_similarity(query, detail_features(np.full_like(original, 200))) is None


def observation(offset, color, quality, confidence=0.8):
    return Observation(offset, datetime(2026, 12, 27, tzinfo=timezone.utc), "motorcycle", 0.9,
                       (10, 10, 70, 100), 120, 120, quality=quality, embedding=[1.0, 0.0],
                       color=color, color_conf=confidence, color_evidence={"region": "foreground"})


def test_small_car_filter_preserves_motion_and_strong_detections():
    from dataclasses import replace
    agg = TrackAggregator(3, 1)
    for i in range(8):
        for key, velocity, confidence in [(1,0,.33),(2,6,.33),(3,0,.9)]:
            x = 50+velocity*i
            obs = replace(observation(i*200,"red",.6),vehicle_type="car",conf=confidence,
                          bbox=(x,40,x+25,57),frame_w=960,frame_h=540)
            agg.observe("run","CAM","src",key,obs)
    assert {t.track_no for t in agg.flush("run")} == {2,3}


def test_clear_white_views_outvote_many_poor_black_views_without_claiming_certainty():
    agg = TrackAggregator(3, 1)
    for i in range(10):
        agg.observe("run", "CAM", "src", 1, observation(i * 100, "black", 0.01))
    for i in range(2):
        agg.observe("run", "CAM", "src", 1, observation(1000 + i * 100, "white", 0.8))
    track = agg.flush("run")[0]
    assert track.color == "white" and 0.7 < track.color_conf <= 0.8
    assert track.color_evidence["samples"] == 5


def test_conflicting_clear_views_leave_colour_unknown():
    agg = TrackAggregator(3, 1)
    for i, color in enumerate(("white", "black")):
        agg.observe("run", "CAM", "src", 1, observation(i * 100, color, 0.8))
    track = agg.flush("run")[0]
    assert track.color is None
    assert track.color_evidence["reason"] == "conflicting_views"


def test_compose_empty_image_threshold_disables_the_cutoff():
    from trafficlens.core.config import Settings
    assert Settings(image_min_score="", _env_file=None).image_min_score is None
    assert Settings(image_min_score="0.7", _env_file=None).image_min_score == 0.7
