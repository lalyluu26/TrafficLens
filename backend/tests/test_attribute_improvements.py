import numpy as np

from trafficlens.ai.riders import hsv_details
from trafficlens.pipeline.aggregation import direction_of


def test_masked_white_body_is_not_outvoted_by_artificial_gray_background():
    image = np.full((40, 40, 3), 127, dtype=np.uint8)
    image[12:28, 12:28] = 240
    mask = np.zeros((40, 40), dtype=bool)
    mask[12:28, 12:28] = True
    assert hsv_details(image, mask)["color"] == "white"
    assert hsv_details(image)["color"] == "gray"


def test_neutral_palette_keeps_silver_and_white_distinct():
    for value, expected in [(25, "black"), (100, "gray"), (175, "silver"), (235, "white")]:
        image = np.full((20, 20, 3), value, dtype=np.uint8)
        assert hsv_details(image)["color"] == expected


def test_empty_color_mask_abstains():
    assert hsv_details(np.full((20, 20, 3), 240, dtype=np.uint8),
                       np.zeros((20, 20), dtype=bool))["color"] is None


def test_direction_recovers_small_consistent_movement():
    path = [[i*200, .5, .4+i*.006] for i in range(15)]
    assert direction_of(path) == "down"


def test_direction_ignores_one_displaced_endpoint():
    path = [[i*200, .5, .2+i*.03] for i in range(15)]
    path[-1][1] = .99
    assert direction_of(path) == "down"


def test_jitter_does_not_become_movement():
    path = [[i*200, .5+(-1)**i*.012, .5] for i in range(16)]
    assert direction_of(path) is None


def test_engine_preserves_clip_neutral_color_when_hsv_disagrees(monkeypatch):
    from types import SimpleNamespace
    from trafficlens.ai.appearance import ColourView
    from trafficlens.ai.engine import InferenceEngine
    import trafficlens.ai.engine as module
    body = np.full((24, 24, 3), 175, dtype=np.uint8)
    view = ColourView(body, "foreground", mask=np.ones((24, 24), dtype=bool))
    monkeypatch.setattr(module, "foreground_colour", lambda *args, bike=False: view)
    engine = object.__new__(InferenceEngine)
    engine.image_embedder = SimpleNamespace(embed_images=lambda images: np.ones((len(images), 1)))
    engine.foreground_color = True
    engine._color_names = ["white", "silver", "gray", "black", "red"]
    engine._color_vectors = np.asarray([[.1], [0], [0], [0], [0]])
    engine._person_color_vectors = engine._color_vectors
    engine.color_min_conf = .4
    engine.color_trials = False
    engine.plate_reader = None
    det = {"cls": "car"}
    engine._describe([(det, body)])
    assert det["crop"]["color"] == "white"
    # A confident chromatic CLIP result does not get a neutral override.
    engine._color_vectors = np.asarray([[0], [0], [0], [0], [.1]])
    det = {"cls": "car"}
    engine._describe([(det, body)])
    assert det["crop"]["color"] == "red"
