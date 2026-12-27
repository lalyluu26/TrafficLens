"""Continue a displayed trajectory using measured image motion after its last AI observation."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..ai.continuity import appearance_histogram


def extend_boxes(capture, samples: list[list[float]], *, max_seconds: float = 10.0) -> list[list[float]]:
    """Follow visible features, stopping on lost visual evidence or when the object leaves the frame.

    This is a playback overlay, not a new detector observation or an identity/database update.
    Measure motion at the source rate, return 10 Hz samples, and bound work for long recordings.
    """
    if not samples or not capture.isOpened():
        return samples
    start = float(samples[-1][0])
    capture.set(cv2.CAP_PROP_POS_MSEC, start)
    ok, image = capture.read()
    if not ok:
        return samples
    height, width = image.shape[:2]
    ratio = min(1.0, 960 / width)
    size = (round(width * ratio), round(height * ratio))
    w, h = size
    colour_hue = None

    def view(frame):
        return cv2.resize(frame, size) if ratio != 1 else frame

    def colour_pixels(frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        difference = np.abs(hsv[:, :, 0].astype(float) - colour_hue)
        return ((np.minimum(difference, 180 - difference) <= 18)
                & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 40))

    def points(grey, bounds, frame):
        mask = np.zeros_like(grey)
        x1, y1, x2, y2 = bounds
        dx, dy = (x2 - x1) * .1, (y2 - y1) * .1
        left, top = max(0, int(x1 + dx)), max(0, int(y1 + dy))
        right, bottom = min(w, int(x2 - dx) + 1), min(h, int(y2 - dy) + 1)
        if right <= left or bottom <= top:
            return None
        mask[top:bottom, left:right] = 255
        if colour_hue is not None:
            mask[~colour_pixels(frame)] = 0
        return cv2.goodFeaturesToTrack(grey, maxCorners=80, qualityLevel=.01, minDistance=3,
                                       mask=mask, blockSize=3)

    image = view(image)
    previous = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    box = np.asarray(samples[-1][1:], dtype=float) * [w, h, w, h]
    reference = appearance_histogram(image, box)
    x1, y1, x2, y2 = map(int, box)
    roi = cv2.cvtColor(image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)], cv2.COLOR_BGR2HSV)
    saturated = roi[(roi[:, :, 1] >= 60) & (roi[:, :, 2] >= 40)]
    if len(saturated) >= max(20, roi.shape[0] * roi.shape[1] * .08):
        bins = np.bincount(saturated[:, 0] // 5, minlength=36)
        peak = int(np.argmax(bins))
        nearby = sum(bins[(peak + delta) % 36] for delta in range(-3, 4))
        if nearby >= .6 * len(saturated):
            colour_hue = peak * 5 + 2.5
    tracked = points(previous, box, image)
    if tracked is None or len(tracked) < 6 or reference is None:
        return samples

    def colour_position(frame, bounds):
        extent = bounds[2:] - bounds[:2]
        left, top = np.maximum(0, (bounds[:2] - extent * .35).astype(int))
        right, bottom = np.minimum([w, h], (bounds[2:] + extent * .35).astype(int) + 1)
        if right <= left or bottom <= top:
            return None
        ys, xs = np.nonzero(colour_pixels(frame)[top:bottom, left:right])
        if len(xs) < 10:
            return None
        return np.array([xs.mean() + left, ys.mean() + top]), len(xs)

    initial_colour = colour_position(image, box) if colour_hue is not None else None
    colour_offset = initial_colour[0] - (box[:2] + box[2:]) / 2 if initial_colour else None
    colour_count = initial_colour[1] if initial_colour else 0

    def motion(grey, features, bounds):
        if features is None or len(features) < 6:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, grey, features, None,
                                                  winSize=(21, 21), maxLevel=3)
        if moved is None:
            return None
        backward, reverse_status, _ = cv2.calcOpticalFlowPyrLK(grey, previous, moved, None,
                                                              winSize=(21, 21), maxLevel=3)
        if backward is None:
            return None
        valid = ((status.ravel() == 1) & (reverse_status.ravel() == 1)
                 & (np.linalg.norm(backward - features, axis=2).ravel() < 1.5))
        old, new = features[valid].reshape(-1, 2), moved[valid].reshape(-1, 2)
        if len(old) < 6:
            return None
        transform, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC,
                                                        ransacReprojThreshold=2)
        if transform is None or inliers is None or inliers.sum() < max(6, len(old) * .45):
            return None
        scale = math.hypot(transform[0, 0], transform[0, 1])
        if not .85 <= scale <= 1.18:
            return None
        center = (bounds[:2] + bounds[2:]) / 2
        following = transform[:, :2] @ center + transform[:, 2]
        extent = (bounds[2:] - bounds[:2]) * scale / 2
        if np.linalg.norm(following - center) > max(bounds[2:] - bounds[:2]):
            return None
        return np.r_[following - extent, following + extent], new[inliers.ravel().astype(bool)].reshape(-1, 1, 2)

    out = list(samples)
    next_time = start + 100
    measured = 0
    last_flow = previous_time = start
    velocity = np.zeros(2)
    while capture.grab():
        time = float(capture.get(cv2.CAP_PROP_POS_MSEC))
        if time > start + max_seconds * 1000:
            break
        ok, image = capture.retrieve()
        if not ok:
            break
        image = view(image)
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        center = (box[:2] + box[2:]) / 2
        estimate = motion(grey, tracked, box)
        if estimate is None:
            # Partial occlusion: retain motion for at most 0.75 s, requiring the target's colour to remain visible.
            if colour_offset is None or time - last_flow > 750:
                break
            predicted = box + np.tile(velocity * (time - previous_time), 2)
            located = colour_position(image, predicted)
            if located is None or located[1] < max(10, colour_count * .15):
                break
            predicted_center = (predicted[:2] + predicted[2:]) / 2
            correction = (located[0] - colour_offset - predicted_center) * .2
            correction = np.clip(correction, -(box[2:] - box[:2]) * .1, (box[2:] - box[:2]) * .1)
            updated = predicted + np.tile(correction, 2)
            tracked = points(grey, updated, image)
        else:
            updated, tracked = estimate
            last_flow = time
            following = (updated[:2] + updated[2:]) / 2
            velocity = .7 * velocity + .3 * (following - center) / max(1, time - previous_time)
        clipped = np.clip(updated, [0, 0, 0, 0], [w, h, w, h])
        visible = np.prod(np.maximum(0, clipped[2:] - clipped[:2]))
        if visible < .25 * np.prod(updated[2:] - updated[:2]):
            break
        histogram = appearance_histogram(image, clipped)
        if histogram is None or float(np.sqrt(histogram * reference).sum()) < .7:
            # An occluder changes the whole crop's histogram. The target's own coloured features
            # can still establish continuity; an empty/background crop cannot.
            located = colour_position(image, clipped) if colour_offset is not None else None
            if located is None or located[1] < max(10, colour_count * .15):
                break
        if time + .5 >= next_time:
            out.append([round(time), *map(float, clipped / [w, h, w, h])])
            next_time = time + 100
        box = updated
        measured += 1
        if measured % 5 == 0 or tracked is None or len(tracked) < 12:
            replenished = points(grey, clipped, image)
            if replenished is not None and len(replenished) >= 6:
                tracked = replenished
        previous = grey
        previous_time = time
    return out
