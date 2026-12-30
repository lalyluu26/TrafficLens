"""CLIP is replaced by a fake that recognises a vehicle type by the mean colour of the picture."""

from __future__ import annotations

import base64
import pickle

import cv2
import numpy as np
import pytest
from fakes import ColorTextEmbedder
from nlsearch_overlay import vehicle_type

from trafficlens.ai.engine import InferenceEngine, TrackerFactory

SHADE = {"car": 100, "truck": 180, "bus": 250}


class FakeClip:
    def __init__(self):
        self.pictures = 0

    def embed_images(self, images):
        self.pictures += len(images)
        out = np.zeros((len(images), 8), np.float32)
        for row, image in zip(out, images):
            bright = image[image.max(axis=2) > 40]
            value = float(bright.mean()) if len(bright) else 0.0
            row[min(range(3), key=lambda i: abs(list(SHADE.values())[i] - value))] = 1.0
        return out

    def embed_prompts(self, prompts):
        out = np.zeros((len(prompts), 8), np.float32)
        for row, prompt in zip(out, prompts):
            kind = next((k for k, nouns in vehicle_type.PROMPTS.items() if any(prompt.endswith(f" {n}") for n in nouns)), None)
            row[list(SHADE).index(kind) if kind else 7] = 1.0
        return out


class Reid:
    def embed_images(self, images):
        return np.tile(np.eye(1, 512, dtype=np.float32), (len(images), 1))


class Boxes:
    """Calls every bright region a car, as the two-class detector does; a very small one is a motorbike."""

    def detect(self, image):
        _, mask = cv2.threshold(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 255, cv2.THRESH_BINARY)
        rects = [cv2.boundingRect(c) for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        return [("motorcycle" if w * h < 3000 else "car", 0.9, (float(x), float(y), float(x + w), float(y + h)))
                for x, y, w, h in rects if w * h > 100]


@pytest.fixture(params=["bytetrack", "deepsort"])
def engine(request):
    made = InferenceEngine(Boxes(), Reid(), ColorTextEmbedder(), TrackerFactory(2, 3.0, backend=request.param, n_init=1), color_embedder=FakeClip())
    vehicle_type.install(made)
    return made


def picture(no, shade, size=(110, 70)):
    image = np.zeros((240, 480, 3), np.uint8)
    x = 40 + 8 * no
    image[60:60 + size[1], x:x + size[0]] = shade
    return image


def encode(image):
    return base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


def frame(no, shade, run="r1", **kw):
    return {"runId": run, "frameNo": no, "offsetMs": no * 500, "jpegB64": encode(picture(no, shade, **kw))}


def classes(out):
    return {d["cls"] for f in out for d in f["detections"]}


@pytest.mark.parametrize("kind", list(SHADE))
def test_the_track_gets_the_type_clip_sees(engine, kind):
    out = engine.detect([frame(i, SHADE[kind]) for i in range(5)])
    assert classes(out) == {kind}
    assert not any(k.startswith("_") for f in out for d in f["detections"] for k in d)  # nothing internal leaks


def test_motorbikes_are_left_alone(engine):
    assert classes(engine.detect([frame(i, SHADE["truck"], size=(40, 50)) for i in range(5)])) == {"motorcycle"}


def test_later_frames_without_a_new_picture_keep_the_type_after_a_checkpoint(engine):
    engine.max_embeddings = 1
    engine.detect([frame(i, SHADE["truck"]) for i in range(4)])
    engine._runs = pickle.loads(pickle.dumps(engine._runs))  # what pipeline/worker.py does between two chunks
    engine.color_embedder.pictures = 0
    out = engine.detect([frame(i, SHADE["truck"]) for i in range(4, 7)])
    assert classes(out) == {"truck"} and engine.color_embedder.pictures == 0


def test_no_additional_clip_pictures(engine):
    def pictures(tested):
        tested._color_embedder.pictures = 0
        tested.detect([frame(i, SHADE["truck"], run="count") for i in range(5)])
        return tested._color_embedder.pictures

    plain = InferenceEngine(Boxes(), Reid(), ColorTextEmbedder(), engine.tracker_factory, color_embedder=FakeClip())
    assert pictures(engine) == pictures(plain) > 0


def test_colours_are_those_of_the_original_engine(engine):
    def colours(tested):
        return [d["crop"]["color"] for f in tested.detect([frame(i, SHADE["bus"], run="c") for i in range(4)]) for d in f["detections"] if "crop" in d]

    plain = InferenceEngine(Boxes(), Reid(), ColorTextEmbedder(), engine.tracker_factory, color_embedder=FakeClip())
    assert colours(engine) == colours(plain) != []


def test_an_uploaded_picture_of_a_truck_is_a_truck(engine):
    result = engine.describe_image(encode(picture(3, SHADE["truck"])))
    assert result["vehicleType"] == "truck" and result["vehicleConf"] > 0.9 and engine._runs == {}


def test_install_refuses_an_engine_it_does_not_know(engine):
    with pytest.raises(TypeError):
        vehicle_type.install(engine)  # already replaced
