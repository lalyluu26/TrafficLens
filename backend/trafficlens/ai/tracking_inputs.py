"""Conservative removal of duplicate vehicle hypotheses before association.

YOLO performs per-class NMS, so one physical vehicle can survive as both bus and
truck. Creating two tracks from those nearly identical boxes causes alternating
IDs later. Keep one hypothesis only when two four-wheel classes overlap tightly.
"""
from __future__ import annotations

import numpy as np

from .tracking_guard import center, diagonal, overlap

FOUR_WHEEL_CLASSES = frozenset((2, 5, 7))  # COCO car, bus, truck


def deduplicate_vehicles(detections, threshold: float = .85):
    """Return a nonmutating subset and an audit of suppressed cross-class boxes.

    Same-class NMS remains the detector's responsibility. People, two-wheelers,
    unknown classes and ordinary overlaps are never removed by this filter.
    """
    if not 0 < threshold <= 1:
        raise ValueError('Duplicate IoU threshold must be in (0, 1]')
    if len(detections) < 2 or detections.class_id is None or detections.confidence is None:
        return detections, []
    order = np.argsort(-detections.confidence, kind='stable')
    keep, events = [], []
    for index in order:
        cls = int(detections.class_id[index])
        box = detections.xyxy[index]
        duplicate = None
        if cls in FOUR_WHEEL_CLASSES:
            for chosen in keep:
                other_cls = int(detections.class_id[chosen])
                if other_cls not in FOUR_WHEEL_CLASSES or other_cls == cls:
                    continue
                other = detections.xyxy[chosen]
                shared = np.maximum(0., np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])).prod()
                area = np.maximum(0., box[2:] - box[:2]).prod()
                other_area = np.maximum(0., other[2:] - other[:2]).prod()
                overlap = float(shared / max(1e-9, float(area + other_area - shared)))
                if overlap >= threshold:
                    duplicate = dict(kept_input=int(chosen), removed_input=int(index), iou=overlap,
                                     kept_class=other_cls, removed_class=cls,
                                     kept_confidence=float(detections.confidence[chosen]),
                                     removed_confidence=float(detections.confidence[index]))
                    break
        if duplicate is None:
            keep.append(int(index))
        else:
            events.append(duplicate)
    # Preserve original detector ordering, including on equal-confidence ties.
    return (detections[np.array(sorted(keep), dtype=int)] if events else detections), events


def gate_weak_recovery(detections, guard, timestamp, operating_confidence=.25):
    """Admit weak two-wheeler boxes only as unambiguous recent-track recovery.

    The ByteTrack high-confidence/activation thresholds remain unchanged. Weak
    boxes cannot seed a track, and no GT or future observation is consulted.
    """
    if detections.confidence is None or detections.class_id is None:
        return detections, []
    strong = [int(i) for i in np.flatnonzero(detections.confidence >= operating_confidence)]
    weak = [int(i) for i in np.flatnonzero(detections.confidence < operating_confidence)]
    if not weak:
        return detections, []
    predictions = {}
    if timestamp is not None and np.isfinite(timestamp):
        for inner, record in guard.records.items():
            history=record['history']; last=history[-1]
            if last['t'] is None or last['cls'] not in (1,3):
                continue
            gap=timestamp-last['t']
            if not 0 < gap <= max(.5, 2*guard.step):
                continue
            velocities=[(center(b['box'])-center(a['box']))/(b['t']-a['t'])
                        for a,b in zip(history,history[1:])
                        if a['t'] is not None and b['t'] is not None and b['t']>a['t']]
            velocity=np.median(velocities[-3:],axis=0) if velocities else np.zeros(2)
            shift=velocity*gap
            box=last['box']+np.tile(shift,2)
            # A confident observation already covers this trajectory; a second
            # weak observation must not revive a competing or stale track.
            if any(int(detections.class_id[i])==last['cls'] and overlap(box,detections.xyxy[i])>=.25 for i in strong):
                continue
            predictions[inner]=(box,last['cls'])
    admitted=[]; events=[]; used=set()
    for index in sorted(weak,key=lambda i:(-float(detections.confidence[i]),i)):
        cls=int(detections.class_id[index]);box=detections.xyxy[index]
        candidates=[]
        if float(detections.confidence[index])>=.1 and cls in (1,3):
            for inner,(expected,expected_cls) in predictions.items():
                if expected_cls!=cls or inner in used:
                    continue
                area=max(1.,float(np.maximum(0,box[2:]-box[:2]).prod()))
                previous_area=max(1.,float(np.maximum(0,expected[2:]-expected[:2]).prod()))
                match=overlap(expected,box)
                error=float(np.linalg.norm(center(box)-center(expected)))/max(1.,diagonal(expected))
                if match>=.25 and error<=.35 and .5<=area/previous_area<=2:
                    candidates.append((match,inner))
        candidates.sort(reverse=True)
        accepted=bool(candidates and (len(candidates)==1 or candidates[0][0]-candidates[1][0]>=.15))
        if accepted:
            used.add(candidates[0][1]);admitted.append(index)
        events.append(dict(input=index,confidence=float(detections.confidence[index]),
                           accepted=accepted,matched_inner=candidates[0][1] if accepted else None,
                           reason='recent_unique_motion_match' if accepted else 'no_unique_uncovered_recent_track'))
    keep=np.array(sorted(strong+admitted),dtype=int)
    return detections[keep], events
