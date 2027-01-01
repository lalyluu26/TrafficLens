"""Reconstruct playback around the frame used for the result thumbnail."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..ai.continuity import appearance_histogram, continuation_geometry


def _outline(grey, box):
    """Measure relative edge offsets for a turning two-wheeler, allowing room for the rider."""
    extent = box[2:] - box[:2]
    left, top = np.maximum(0, (box[:2] - extent * [.15, .5]).astype(int))
    right, bottom = (box[2:] + extent * .15).astype(int)
    edges = cv2.Canny(grey[top:bottom, left:right], 45, 100)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(edges)
    x1, y1, x2, y2 = (box - [left, top, left, top]).astype(int)
    counts = np.bincount(labels[y1:y2, x1:x2].ravel())
    if len(counts) < 2 or counts[1:].max() < .08 * np.prod(extent):
        return np.zeros(4)
    x, y, w, h = stats[1 + np.argmax(counts[1:]), :4]
    size = np.array([w, h]) / extent
    if min(size) < .35 or max(size) > 1.75:
        return np.zeros(4)
    outline = np.array([left + x, top + y, left + x + w, top + y + h])
    # Limit expansion into a passing vehicle and keep the tracked centre inside.
    return np.clip((outline - box) / np.tile(extent, 2),
                   [-.05, -.45, -.42, -.15], [.42, .15, .05, .13])


def _fit_outlines(samples, offsets):
    # Filter the change in shape, never the moving centre (which would lag during turns).
    corrections = [offsets.get(s[0], np.zeros(4)) for s in samples]
    result = []
    for i, (time, *coords) in enumerate(samples):
        delta = np.median(corrections[max(0, i - 3):i + 4], axis=0)
        extent = np.subtract(coords[2:], coords[:2])
        adjusted = np.clip(coords + np.tile(extent, 2) * delta, 0, 1)
        result.append([time, *map(float, adjusted)])
    return result


def _frames(capture, start, stop, view):
    """Decode backwards in short forward batches, using source timestamps in both directions."""
    if stop > start:
        while capture.grab():
            time = capture.get(cv2.CAP_PROP_POS_MSEC)
            if time > stop + .5:
                return
            ok, image = capture.retrieve()
            if not ok:
                return
            if time > start + .5:
                yield time, view(image)
        return
    end = start
    while end > stop + .5:
        begin = max(stop, end - 1000)
        capture.set(cv2.CAP_PROP_POS_MSEC, begin)
        batch = []
        while capture.grab():
            time = capture.get(cv2.CAP_PROP_POS_MSEC)
            if time >= end - .5:
                break
            ok, image = capture.retrieve()
            if not ok:
                break
            if time >= begin - .5:
                batch.append((time, view(image)))
        yield from reversed(batch)
        batch.clear()
        end = begin


def extend_boxes(capture, samples: list[list[float]], *, anchor_ms: float | None = None,
                 max_seconds: float = 10.0, two_wheeler: bool = False) -> list[list[float]]:
    """Follow the best shot in both directions. A tracker ID alone can include another vehicle.

    With no anchor, keep the original forward-only behaviour for callers extending a known path.
    """
    if not samples or not capture.isOpened():
        return samples
    extra = max_seconds * 1000
    if anchor_ms is None:
        return samples + _follow(capture, samples[-1], [], samples[-1][0] + extra)
    index = min(range(len(samples)), key=lambda i: abs(samples[i][0] - anchor_ms))
    anchor = samples[index]
    offsets = {} if two_wheeler else None
    before = _follow(capture, anchor, samples[:index][::-1], max(0, samples[0][0] - extra), offsets)
    after = _follow(capture, anchor, samples[index + 1:], samples[-1][0] + extra, offsets)
    result = [*reversed(before), anchor, *after]
    result = _fit_outlines(result, offsets) if offsets else result
    if two_wheeler:
        result = _restore_crossings(result, samples, capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                                    capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return result


def _restore_crossings(result, samples, width, height):
    """Keep verified detections across a short optical-flow failure in either direction."""
    if len(samples) < 4 or not width or not height:
        return result
    size = np.array([width, height])
    times = np.asarray([s[0] for s in samples])
    boxes = np.asarray([s[1:] for s in samples]) * np.tile(size, 2)
    centers = (boxes[:,:2]+boxes[:,2:])/2
    lengths = np.linalg.norm(boxes[:,2:]-boxes[:,:2],axis=1)
    # Require an observed approach AND exit. Never extrapolate through a sign.
    pivot = result[0][0]
    edges = [i for i in range(1,len(samples)-2) if 300 <= times[i+1]-times[i] <= 850]
    for i in sorted(edges, key=lambda j: abs(times[j]-pivot)):
        dt, gap, following = np.diff(times[i-1:i+3])
        if not (0 < dt <= 250 and 300 <= gap <= 850 and 0 < following <= 250):
            continue
        left, right = times[i:i+2]
        if not (result[0][0]-250 <= left <= result[-1][0]+250
                or result[0][0]-250 <= right <= result[-1][0]+250):
            continue
        scale = max(1., (lengths[i]+lengths[i+1])/2)
        approach, jump, departure = np.diff(centers[i-1:i+3],axis=0)
        if (not .5*scale <= np.linalg.norm(jump) <= 2.8*scale
                or np.linalg.norm(jump-approach*gap/dt) > .42*scale
                or np.linalg.norm(jump-departure*gap/following) > .75*scale
                or not .6 < lengths[i+1]/max(1.,lengths[i]) < 1.6):
            continue
        lo, hi = i-1, i+2
        while lo and 0 < times[lo]-times[lo-1] <= 250 and np.linalg.norm(centers[lo]-centers[lo-1]) < lengths[lo]:
            lo -= 1
        while hi+1 < len(samples) and 0 < times[hi+1]-times[hi] <= 250 and np.linalg.norm(centers[hi]-centers[hi+1]) < lengths[hi]:
            hi += 1
        # Replace flow on the actual occluder with endpoints from the tracker.
        merged = {s[0]:s for s in result if not left < s[0] < right}
        for sample in samples[lo:hi+1]:
            merged.setdefault(sample[0],sample)
        result = [merged[t] for t in sorted(merged)]
    return result


def _compatible_samples(capture, anchor, candidates, reference, view, dimensions):
    """For textureless objects check the stored detections without inventing intervening motion."""
    verified = []
    previous = anchor
    for sample in candidates:
        box = np.asarray(sample[1:]) * dimensions
        gap = abs(sample[0] - previous[0]) / 1000
        if continuation_geometry(np.asarray(previous[1:]) * dimensions, box, gap) is None:
            break
        capture.set(cv2.CAP_PROP_POS_MSEC, sample[0])
        ok, image = capture.read()
        histogram = appearance_histogram(view(image), box) if ok else None
        if histogram is None or float(np.sqrt(histogram * reference).sum()) < .85:
            break
        verified.append(sample)
        previous = sample
    return verified


def _follow(capture, anchor, candidates, stop, offsets=None):
    start = float(anchor[0])
    if start == stop:
        return []
    direction = 1 if stop > start else -1
    capture.set(cv2.CAP_PROP_POS_MSEC, start)
    ok, image = capture.read()
    if not ok:
        return candidates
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
        x1, y1, x2, y2 = bounds
        dx, dy = (x2 - x1) * .1, (y2 - y1) * .1
        left, top = max(0, int(x1 + dx)), max(0, int(y1 + dy))
        right, bottom = min(w, int(x2 - dx) + 1), min(h, int(y2 - dy) + 1)
        if right <= left or bottom <= top:
            return None
        mask = None
        if colour_hue is not None:
            mask = colour_pixels(frame[top:bottom, left:right]).astype(np.uint8)
        corners = cv2.goodFeaturesToTrack(grey[top:bottom, left:right], maxCorners=80,
                                          qualityLevel=.01, minDistance=3, mask=mask, blockSize=3)
        if corners is not None:
            corners += (left, top)
        return corners

    image = view(image)
    previous = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dimensions = np.array([w, h, w, h])
    box = np.asarray(anchor[1:], dtype=float) * dimensions
    reference = appearance_histogram(image, box)
    x1, y1, x2, y2 = map(int, box)
    if reference is None or x2 <= x1 or y2 <= y1:
        return []
    roi = cv2.cvtColor(image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)], cv2.COLOR_BGR2HSV)
    saturated = roi[(roi[:, :, 1] >= 60) & (roi[:, :, 2] >= 40)]
    if len(saturated) >= max(20, roi.shape[0] * roi.shape[1] * .08):
        bins = np.bincount(saturated[:, 0] // 5, minlength=36)
        peak = int(np.argmax(bins))
        nearby = sum(bins[(peak + delta) % 36] for delta in range(-3, 4))
        if nearby >= .6 * len(saturated):
            colour_hue = peak * 5 + 2.5
    tracked = points(previous, box, image)
    if tracked is None or len(tracked) < 6:
        return _compatible_samples(capture, anchor, candidates, reference, view, dimensions)
    if offsets is not None:
        offsets[anchor[0]] = _outline(previous, box)

    def colour_position(frame, bounds):
        extent = bounds[2:] - bounds[:2]
        left, top = np.maximum(0, (bounds[:2] - extent * .35).astype(int))
        right, bottom = np.minimum([w, h], (bounds[2:] + extent * .35).astype(int) + 1)
        if right <= left or bottom <= top:
            return None
        ys, xs = np.nonzero(colour_pixels(frame[top:bottom, left:right]))
        if len(xs) < 10:
            return None
        return np.array([xs.mean() + left, ys.mean() + top]), len(xs)

    initial_colour = colour_position(image, box) if colour_hue is not None else None
    colour_offset = initial_colour[0] - (box[:2] + box[2:]) / 2 if initial_colour else None
    colour_count = initial_colour[1] if initial_colour else 0

    def motion(grey, features, bounds):
        if features is None or len(features) < 6:
            return None
        # Restrict the optical flow pyramids to the neighbourhood of this object.
        margin = max(48, min(160, max(bounds[2:] - bounds[:2])))
        left, top = np.maximum(0, (bounds[:2] - margin).astype(int))
        right, bottom = np.minimum([w, h], (bounds[2:] + margin).astype(int))
        old_view, new_view = previous[top:bottom, left:right], grey[top:bottom, left:right]
        origin = np.array([left, top], dtype=np.float32)
        moved, status, _ = cv2.calcOpticalFlowPyrLK(old_view, new_view, features - origin, None,
                                                  winSize=(21, 21), maxLevel=3)
        if moved is None:
            return None
        backward, reverse_status, _ = cv2.calcOpticalFlowPyrLK(new_view, old_view, moved, None,
                                                              winSize=(21, 21), maxLevel=3)
        if backward is None:
            return None
        backward += origin
        moved += origin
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

    out = []
    remaining = iter(candidates)
    candidate = next(remaining, None)
    next_time = 100
    measured = 0
    last_flow = previous_time = 0
    velocity = np.zeros(2)
    for timestamp, image in _frames(capture, start, stop, view):
        time = direction * (timestamp - start)
        if time <= previous_time:
            continue
        if time - previous_time > 500:
            break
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
        # Correct accumulated drift only with observations at the measured location.
        matched = None
        while candidate is not None and direction * (timestamp - candidate[0]) >= -.5:
            observed = np.asarray(candidate[1:]) * dimensions
            overlap = np.prod(np.maximum(0, np.minimum(observed[2:], clipped[2:])
                                         - np.maximum(observed[:2], clipped[:2])))
            union = visible + np.prod(observed[2:] - observed[:2]) - overlap
            if union > 0 and overlap / union >= .5:
                matched = candidate
                updated = clipped = observed
                tracked = None
            candidate = next(remaining, None)
        if matched is not None or time + .5 >= next_time or abs(timestamp - stop) < .5:
            out.append(matched or [round(timestamp), *map(float, clipped / dimensions)])
            if offsets is not None:
                offsets[out[-1][0]] = _outline(grey, clipped)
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
