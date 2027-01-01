"""Conservative foreground colour views and geometric verification of image candidates.

These routines use pixels, not another learned embedding space. GrabCut is an estimate of
foreground, not a semantic body mask; failures explicitly fall back to the original crop.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ColourView:
    image: np.ndarray
    region: str
    reason: str | None = None
    coverage: float = 1.0
    mask: np.ndarray | None = None


def foreground_colour(crop: np.ndarray, people: list[tuple] = (), *, bike=False) -> ColourView:
    """Remove crop-border background and known rider boxes, retaining the whole silhouette.

    ``people`` are in crop coordinates. A person rectangle is only an exclusion hint, so
    substantial overlap/insufficient foreground makes us abstain instead of guessing a colour.
    The working resolution is bounded for CPU workers.
    """
    h, w = crop.shape[:2]
    if min(h, w) < 16:
        return ColourView(crop, "crop", "too_small")
    scale = min(1.0, 192 / max(h, w))
    image = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale)))) if scale < 1 else crop.copy()
    sh, sw = image.shape[:2]
    labels = np.full((sh, sw), cv2.GC_PR_FGD, dtype=np.uint8)
    # The indexed crop has padding. Keep the interior intact, rather than trimming
    # a fixed central rectangle that can throw away a scooter's white front panel.
    rim = max(1, round(min(sh, sw) * 0.025))
    labels[:rim] = labels[-rim:] = cv2.GC_BGD
    labels[:, :rim] = labels[:, -rim:] = cv2.GC_BGD
    if bike:
        from .paint_mask import hanging_items
        fabric = cv2.resize(hanging_items(image).astype(np.uint8),(sw,sh),interpolation=cv2.INTER_NEAREST)
        labels[fabric > 0] = cv2.GC_BGD
    for x1, y1, x2, y2 in people:
        xa, ya = max(0, int(x1 * scale)), max(0, int(y1 * scale))
        xb, yb = min(sw, int(np.ceil(x2 * scale))), min(sh, int(np.ceil(y2 * scale)))
        if xb > xa and yb > ya:
            labels[ya:yb, xa:xb] = cv2.GC_BGD
    if np.count_nonzero(labels == cv2.GC_PR_FGD) < 64:
        return ColourView(crop, "crop", "occluded")
    try:
        cv2.grabCut(image, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return ColourView(crop, "crop", "segmentation_failed")
    mask = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    coverage = float(mask.mean())
    if coverage < 0.12 or np.count_nonzero(mask) < 64:
        return ColourView(crop, "crop", "insufficient_foreground", coverage)
    ys, xs = np.where(mask)
    isolated = image.copy()
    isolated[~mask] = 127  # neutral background; never paint in a guessed body colour
    isolated = isolated[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return ColourView(isolated, "foreground", coverage=coverage,
                      mask=mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def detail_features(image: np.ndarray):
    """Local keypoints; featureless/very small images provide no verification evidence."""
    if image is None or min(image.shape[:2]) < 16:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(2.0, 320 / max(gray.shape))
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    points, descriptors = cv2.SIFT_create(nfeatures=300, contrastThreshold=0.025).detectAndCompute(gray, None)
    if descriptors is None or len(points) < 6:
        return None
    return np.asarray([p.pt for p in points], dtype=np.float32), descriptors


def verified_detail_similarity(query, candidate) -> float | None:
    """Only reward local correspondences supported by a consistent geometric transform.

    No correspondences means 'unavailable', not evidence that two views show different IDs.
    This is deliberately conservative for changing views and low resolution thumbnails.
    """
    if query is None or candidate is None:
        return None
    qp, qd = query
    cp, cd = candidate
    pairs = cv2.BFMatcher().knnMatch(qd, cd, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < 0.7 * b.distance]
    if len(good) < 6 or len({m.trainIdx for m in good}) < 6:
        return None
    src = np.asarray([qp[m.queryIdx] for m in good])
    dst = np.asarray([cp[m.trainIdx] for m in good])
    transform, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if transform is None or inliers is None:
        return None
    count = int(inliers.sum())
    if count < 6 or count / len(good) < 0.6:
        return None
    return min(1.0, count / max(12, min(len(qp), len(cp)) * 0.5))
