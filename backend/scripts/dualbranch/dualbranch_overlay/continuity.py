"""Read-time continuation of stored box fragments; never rewrites tracks or global identities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from sqlalchemy import select

from trafficlens.ai.continuity import (
    appearance_histogram, continuation_geometry, continuation_score, unambiguous_match,
)
from trafficlens.db.models import TrackRow
from trafficlens.services.playback import playback_boxes

from .store import TrackBoxesRow, unpack_boxes


@dataclass
class Fragment:
    id: str
    samples: list[list[float]]
    width: int
    height: int

    def box(self, sample):
        return np.asarray(sample[1:]) * [self.width, self.height, self.width, self.height]


def join_fragments(seed: Fragment, fragments: list[Fragment],
                   feature: Callable[[Fragment, int], np.ndarray | None]) -> list[list[float]]:
    """Join only mutual, unambiguous neighbours with compatible position, size, time and appearance."""
    def neighbour(current, direction, excluded):
        scores = []
        old_index, new_index = (-1, 0) if direction == 1 else (0, -1)
        old = current.samples[old_index]
        for index, candidate in enumerate(fragments):
            if candidate.id in excluded or not candidate.samples:
                continue
            new = candidate.samples[new_index]
            gap = direction * (new[0] - old[0]) / 1000
            proximity = continuation_geometry(current.box(old), candidate.box(new), gap)
            if proximity is None:
                continue
            score = continuation_score(feature(current, old_index), feature(candidate, new_index), proximity)
            if score is not None:
                scores.append((score, index))
        index = unambiguous_match(scores)
        return fragments[index] if index is not None else None

    chain = [seed]
    for direction in (1, -1):
        current = seed
        for _ in range(8):
            candidate = neighbour(current, direction, {part.id for part in chain})
            if candidate is None:
                break
            reverse = neighbour(candidate, -direction, {candidate.id})
            if reverse is None or reverse.id != current.id:
                break
            chain.append(candidate)
            current = candidate
    return sorted((sample for part in chain for sample in part.samples), key=lambda sample: sample[0])


def continued_boxes(ctx, session, track, row) -> list[list[float]]:
    def fragment(stored):
        times, boxes = unpack_boxes(stored.boxes, 1, 1)
        return Fragment(stored.track_id, [[int(t), *map(float, box)] for t, box in zip(times, boxes, strict=True)],
                        stored.frame_w, stored.frame_h)

    seed = fragment(row)
    if not seed.samples:
        return []
    rows = session.scalars(select(TrackBoxesRow).join(TrackRow, TrackRow.id == TrackBoxesRow.track_id).where(
        TrackRow.run_id == track.run_id, TrackRow.source_id == track.source_id,
        TrackRow.vehicle_type == track.vehicle_type,
    )).all()
    revision = tuple(sorted(
        (stored.track_id, stored.frame_w, stored.frame_h, hash(stored.boxes)) for stored in rows
    ))

    def join(reader):
        features = {}

        def feature(part, index):
            sample = part.samples[index]
            key = (part.id, sample[0])
            if key not in features:
                reader.set(cv2.CAP_PROP_POS_MSEC, sample[0])
                ok, image = reader.read()
                features[key] = None
                if ok:
                    h, w = image.shape[:2]
                    box = np.asarray(sample[1:]) * [w, h, w, h]
                    features[key] = appearance_histogram(image, box)
            return features[key]

        return join_fragments(seed, [fragment(stored) for stored in rows], feature)

    return playback_boxes(ctx, session, track, seed.samples, revision=revision, join=join)
