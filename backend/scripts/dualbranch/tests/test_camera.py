"""A camera that pans must not turn "trước" into "sau"."""

from __future__ import annotations

import pickle

import cv2
import numpy as np
import pytest
import scene
from sqlalchemy import select
from test_pipeline import ask, index, tracks_of

from dualbranch_overlay.camera import CameraMotion, from_first_frame, of_track, to_first_frame
from dualbranch_overlay.pairing import BEHIND, FRONT, Candidate, Trajectory, rerank
from dualbranch_overlay.store import TrackBoxesRow, TrackCameraRow

WORLD = cv2.resize(np.random.default_rng(1).integers(0, 55, (90, 300, 3), dtype=np.uint8), (2400, 720), interpolation=cv2.INTER_NEAREST)


def look(x: float, y: float = 40.0) -> np.ndarray:
    return WORLD[round(y) : round(y) + 540, round(x) : round(x) + 960].copy()


def test_movement_is_measured_and_survives_a_checkpoint():
    camera, rows, start = CameraMotion(), [], 100
    for n in range(6):
        rows.append(camera.step(look(start + 20 * n, 40 + 4 * n), [(300, 200, 500, 300)]))
        camera = pickle.loads(pickle.dumps(camera))
    positions = np.array(rows)
    assert set(positions[:, 0]) == {0} and camera.moving
    assert np.allclose(positions[-1, 1:], [1, 0, -100, -20], atol=1.5)
    # a point of the street is found again in the first frame
    seen = np.array([[600.0 - 20 * n, 400.0 - 4 * n] for n in range(6)])
    assert np.allclose(to_first_frame(seen, positions), [600, 400], atol=2)
    assert np.allclose(from_first_frame(np.tile([10.0, 0.0], (6, 1)), positions), [10, 0], atol=0.2)

    t = np.arange(6) * 250
    later = of_track(t[2:], positions[2:], 960, 540)
    assert np.allclose(later[0], [0, 1, 0, 0, 0], atol=1e-6) and np.allclose(later[-1, 3:], [-60, -12], atol=1.5)


def test_still_dark_and_cut():
    camera, t = CameraMotion(), np.arange(8) * 250
    still = np.array([camera.step(look(100), []) for _ in t])
    assert of_track(t, still, 960, 540) is None
    dark = CameraMotion()  # nothing to measure on: a fixed camera at night stays a fixed camera
    assert of_track(t, np.array([dark.step(np.zeros((540, 960, 3), np.uint8), []) for _ in t]), 960, 540) is None
    camera.step(look(100), [])
    assert camera.step(np.random.default_rng(5).integers(0, 255, (540, 960, 3), dtype=np.uint8), [])[0] == 1  # another scene


def grows(name: str, kind: str, x: float, foot: float, w: float, h: float, camera=None) -> Trajectory:
    """Comes straight towards a low camera that tilts and pans: drifts up and to the left, 4 observations per second."""
    t = np.arange(9) * 250
    k, left, up = 1 + 0.05 * np.arange(9), 4 * np.arange(9), 15 * np.arange(9)
    x, foot = x - left, foot - up
    return Trajectory(name, "r", kind, t, np.stack([x - w * k / 2, foot - h * k, x + w * k / 2, foot], axis=1), (960, 540), camera)


def test_low_panning_camera():
    n = np.arange(9)
    camera = np.stack([0 * n, 0 * n + 1, 0 * n, -4.0 * n, -15.0 * n], axis=1)
    for positions, expected in ((None, BEHIND), (camera, FRONT)):  # None: how it was read before
        truck, moto = (Candidate(grows(*o, positions), 0.5, 1.0) for o in (("t", "truck", 500, 300, 90, 90), ("m", "motorcycle", 510, 370, 40, 80)))
        assert [r for r in (FRONT, BEHIND) if rerank([moto], [truck], r)] == [expected]


@pytest.mark.parametrize("pan", [0, 90])
def test_pan_through_the_pipeline(client, container, bus, tmp_path, pan):
    """A red motorbike drives to the right in front of a blue car; the camera follows faster than they drive."""
    path = tmp_path / "pan.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, scene.SIZE)
    for i in range(70):
        seconds = i / 10
        image = look(100 + pan * seconds)
        for colour, x, y, w, h in (("blue", 420, 250, 140, 80), ("red", 600, 245, 60, 90)):
            x = round(x + (45 - pan) * seconds)
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), scene.RGB[colour][::-1], -1)
        writer.write(image)
    writer.release()
    index(client, container, bus, path)
    ids = {t.vehicle_type: t.id for t in tracks_of(container).values()}
    assert set(ids) == {"car", "motorcycle"}
    with container.ctx.db.session() as s:
        assert len(list(s.scalars(select(TrackCameraRow)))) == (2 if pan else 0)
        assert s.get(TrackBoxesRow, ids["car"]).turn == "straight"
    assert [r["id"] for r in ask(container, "xe máy đỏ trước ô tô xanh")["results"]] == [ids["motorcycle"]]
    pairs = client.get("/api/dual/pairs").json()
    assert not pairs["noAnchor"] and pairs["total"] == 1
    ask(container, "xe máy đỏ sau ô tô xanh")
    assert client.get("/api/dual/pairs").json()["noAnchor"] is True
