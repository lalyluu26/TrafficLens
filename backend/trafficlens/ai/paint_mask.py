"""Conservative extra exclusions for small motorcycle crops."""
import cv2
import numpy as np


def hanging_items(image):
    """Find isolated strips of saturated fabric between the rider and front wheel.

    Work at a fixed scale. Keep broad panels and colours repeated on the body.
    """
    patch = cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    vivid = (s > 92) & (v > 65)
    exclude = np.zeros_like(h)
    # Adjacent paint and fabric may both be saturated but have different hues.
    bins = ((h.astype(int)+15) % 180)//30
    for hue in np.unique(bins[vivid]):
        similar = vivid & (bins == hue)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(similar.astype(np.uint8))
        for i in range(1, count):
            x, y, w, height, area = stats[i]
            if (4 <= w <= 12 and height >= max(13, 1.65*w) and 8 <= y <= 23
                    and 27 <= y+height <= 40 and area >= .55*w*height and x > 1 and x+w < 47
                    and similar.sum() < 1.28*area):
                exclude[labels == i] = 1
    return cv2.dilate(exclude, np.ones((3, 3), np.uint8)).astype(bool)
