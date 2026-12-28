import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from trafficlens.ai.main import app
from helpers import cmd


def image_b64():
    ok, data = cv2.imencode(".png", np.full((24, 32, 3), 255, dtype=np.uint8))
    assert ok
    return base64.b64encode(data.tobytes()).decode()


def test_image_endpoint_uses_existing_embedder(ai):
    app.state.engine = ai.engine
    client = TestClient(app)
    encoded = image_b64()
    response = client.post("/v1/embed/image", json={"imageB64": encoded})
    assert response.status_code == 200
    assert response.json()["vector"] == ai.engine.embed_image(encoded)
    for invalid in ("!invalid", "", base64.b64encode(b"not an image").decode()):
        assert client.post("/v1/embed/image", json={"imageB64": invalid}).status_code == 400


def test_image_embedding_happens_outside_global_lock(container, ai):
    held = []
    original = ai.describe_image

    def describe_image(encoded):
        held.append(container.ctx.lock._is_owned())
        return original(encoded)

    ai.describe_image = describe_image
    cmd(container, {"type": "search.update", "patch": {"mode": "image", "imageName": "query.png"}})
    cmd(container, {"type": "search.execute", "imageB64": image_b64()})
    assert held == [False]
