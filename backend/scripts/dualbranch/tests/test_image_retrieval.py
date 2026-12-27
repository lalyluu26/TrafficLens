import base64
from types import SimpleNamespace

import cv2
import numpy as np
import scene

from dualbranch_overlay import ingest
from dualbranch_overlay.store import CLIP, REID, Shot
from trafficlens.schemas.state import SearchState
from trafficlens.services.search_service import PreparedQuery
from test_encoders import trained  # noqa: F401 - shared trained-encoder fixture


def test_query_uses_trained_motorbike_encoder_without_inheriting_last_rider(trained, ai):
    old = ingest.Ridden(("motorcycle", 0.9, (0, 0, 60, 90)))
    old.union = (0, 0, 960, 540)
    ingest._RIDDEN[:] = [old]
    image = scene.paint([scene.Painted("red", 50, 80, 60, 90, rider=True)], 0)
    ok, data = cv2.imencode(".png", image)
    assert ok
    try:
        description = ai.describe_image(base64.b64encode(data).decode())
        assert description["vehicleType"] == "motorcycle"
        assert description["dual"]["encoder"] == "moto-test"
        assert REID in description["dual"]["vectors"]
        assert trained.shapes and max(h for h, _ in trained.shapes) < 200
        assert ingest._RIDDEN == [old]
        assert ai.engine._runs == {}
    finally:
        ingest._RIDDEN.clear()


def test_image_reranker_compares_only_compatible_reid_checkpoints(container):
    e = np.eye(512)
    index = container.ctx.vectors.dual
    tracks = [SimpleNamespace(id=key, color=None, color_conf=0.0, thumbnail_key=None)
              for key in ("correct", "lookalike", "old-checkpoint")]
    for track, vector, encoder in ((tracks[0], e[0], "moto-new"), (tracks[1], e[1], "moto-new"),
                                   (tracks[2], e[0], "moto-old")):
        index.upsert("moto", track.id, [Shot(0, 0.9, True, {CLIP: e[2], REID: vector}, encoder)], {})
    prepared = PreparedQuery("image", "", 0, image_vehicle_type="motorcycle", image_description={
        "dual": {"encoder": "moto-new", "vectors": {CLIP: e[2].tolist(), REID: e[0].tolist()}}})
    with container.ctx.db.session() as session:
        scores = container.search._rerank_image_candidates(session, SearchState(mode="image"), tracks,
                                                           {t.id: 0.8 for t in tracks}, prepared)
    assert scores["correct"] > scores["old-checkpoint"] > scores["lookalike"]
    assert scores["old-checkpoint"] == 0.8
