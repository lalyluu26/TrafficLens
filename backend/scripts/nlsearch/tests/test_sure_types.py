"""dev:offline types: CLIP overrules YOLO only when both sets of prompts agree and the first one is sure.

A fake CLIP recognises the brightness of the picture. "vanlike" is a truck for the first set and a van for the second,
"unsure" looks like everything at once."""

from __future__ import annotations

import pickle

import cv2
import numpy as np
import pytest
from aifix_overlay import patches
from nlsearch_overlay import sure_types, vehicle_type
from test_vehicle_type import classes, encode, frame, picture

from trafficlens.ai.engine import InferenceEngine, TrackerFactory

CAR, TRUCK, BUS, VAN, JEEPNEY, NOTHING = np.eye(6, dtype=np.float32)
LOOKS = {60: CAR, 100: TRUCK, 140: BUS, 180: 0.6 * TRUCK + 0.8 * VAN, 250: (CAR + TRUCK + BUS) / np.sqrt(3)}
SHADE = dict(zip(("car", "truck", "bus", "vanlike", "unsure"), LOOKS, strict=True))
AXES = {"car": CAR, "truck": TRUCK, "bus": BUS, "van": VAN, "jeepney": JEEPNEY}


class Clip:
    pictures = 0

    def embed_images(self, images):
        self.pictures += len(images)
        means = [float(i[i.max(axis=2) > 40].mean()) if (i > 40).any() else 0.0 for i in images]
        return np.stack([LOOKS[min(LOOKS, key=lambda shade: abs(shade - m))] for m in means])

    def embed_prompts(self, prompts):
        nouns = {f"a photo of {vehicle_type.article(n)} {n}": kind for kind, group in vehicle_type.PROMPTS.items() for n in group}
        return np.stack([AXES[nouns[p]] if p in nouns else NOTHING for p in prompts])

    def embed_texts(self, texts):
        kinds = {t: kind for kind, group in patches.OTHER_PROMPTS.items() for t in group}
        return np.stack([AXES[kinds[t]] if t in kinds else NOTHING for t in texts])


class Yolo:
    def __init__(self, *classes):
        self.classes = classes

    def detect(self, image):
        _, mask = cv2.threshold(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 255, cv2.THRESH_BINARY)
        x, y, w, h = cv2.boundingRect(mask)
        return [(c, 0.9 - 0.1 * i, (float(x), float(y), float(x + w), float(y + h))) for i, c in enumerate(self.classes)] if w else []


def make(*classes, installed=True):
    clip = Clip()
    engine = InferenceEngine(Yolo(*classes), clip, clip, TrackerFactory(2, 3.0))
    return sure_types.install_one_box(sure_types.install(engine, 0.6), 0.85) if installed else engine


def run(engine, look, numbers=range(5)):
    return engine.detect([frame(i, SHADE[look]) for i in numbers])


@pytest.mark.parametrize("yolo", ["car", "truck", "bus"])
@pytest.mark.parametrize("look", ["car", "truck", "bus"])
def test_a_sure_answer_overrules_yolo(yolo, look):
    assert classes(run(make(yolo), look)) == {look}


@pytest.mark.parametrize("yolo", ["car", "truck", "bus"])
@pytest.mark.parametrize("look", ["vanlike", "unsure"])
def test_yolo_stays_when_the_prompts_disagree_or_are_unsure(yolo, look):
    assert classes(run(make(yolo), look)) == {yolo}


@pytest.mark.parametrize("cls", ["motorcycle", "bicycle", "person"])
def test_other_objects_are_left_alone(cls):
    assert classes(run(make(cls), "truck")) == {cls}


def test_the_answer_survives_a_checkpoint_without_new_pictures():
    engine = make("car")
    engine.max_embeddings = 1
    run(engine, "truck")
    engine._runs = pickle.loads(pickle.dumps(engine._runs))  # pipeline/worker.py, after every chunk
    engine.image_embedder.pictures = 0
    assert classes(run(engine, "truck", range(5, 8))) == {"truck"} and engine.image_embedder.pictures == 0


def test_a_checkpoint_of_the_stack_without_this_overlay_can_be_continued():
    plain, engine = make("car", installed=False), make("car")
    plain.max_embeddings = 1
    run(plain, "truck")
    engine._runs = pickle.loads(pickle.dumps(plain._runs))
    engine.max_embeddings = 1
    assert classes(run(engine, "truck", range(5, 8))) == {"car"}  # no evidence yet: YOLO's answer, no error
    plain._runs = pickle.loads(pickle.dumps(engine._runs))  # and back
    assert classes(run(plain, "truck", range(8, 10))) == {"car"}


def test_only_the_class_changes():
    plain, typed = run(make("car", installed=False), "truck"), run(make("car"), "truck")
    for a, b in zip(plain, typed, strict=True):
        for x, y in zip(a.pop("detections"), b.pop("detections"), strict=True):
            assert x.pop("cls") == "car" and y.pop("cls") == "truck" and x == y
        assert a == b


def test_a_double_box_becomes_one_track():
    assert len({d["trackNo"] for f in run(make("truck", "bus", installed=False), "truck") for d in f["detections"]}) == 2
    out = run(make("truck", "bus"), "truck")
    assert len({d["trackNo"] for f in out for d in f["detections"]}) == 1 and classes(out) == {"truck"}


def test_one_box_each_only_drops_four_wheeled_doubles():
    box, near, far = (0, 0, 100, 50), (1, 0, 101, 50), (60, 0, 160, 50)
    detections = [("person", 0.9, box), ("bus", 0.5, near), ("truck", 0.6, box), ("car", 0.4, far), ("motorcycle", 0.3, box)]
    assert sure_types.one_box_each(detections, 0.85) == [d for d in detections if d[0] != "bus"]
    assert sure_types.one_box_each(detections[2:], 0.85) is not None and len(sure_types.one_box_each(detections[2:], 0.85)) == 3


def test_an_uploaded_picture():
    engine = make("car")
    result = engine.describe_image(encode(picture(3, SHADE["truck"])))
    assert result["vehicleType"] == "truck" and result["vehicleConf"] > 0.6 and engine._runs == {}
    unsure = engine.describe_image(encode(picture(3, SHADE["unsure"])))
    assert (unsure["vehicleType"], unsure["vehicleConf"]) == ("car", 0.9)


def test_refuses_track_vectors_that_are_not_clip():
    engine = InferenceEngine(Yolo("car"), object(), Clip(), TrackerFactory(2, 3.0), color_embedder=Clip())
    with pytest.raises(TypeError, match="clip"):
        sure_types.install(engine, 0.6)
