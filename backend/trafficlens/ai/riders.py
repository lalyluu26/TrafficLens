"""Rider observations from the original detector output, before pedestrian suppression."""
from __future__ import annotations

import cv2
import numpy as np

from ..domain.vocabulary import COLORS
from .models import ImageEmbedder

TYPES = ("motorcycle", "bicycle", "other")
PALETTE = (*COLORS, "other")
STATUS_PROMPTS = [
    "a close-up of a head wearing a protective motorcycle helmet",
    "a close-up of exposed hair and an uncovered human head",
    "a close-up of a head wearing a soft cloth cap or hood",
    "a rider's head covered by a hard shell safety helmet",
    "a rider's bare head with visible hair and scalp",
    "a rider's head covered by a fabric hat or hood",
]
PROMPTS = [
    *[f"a close-up of {c} outer clothing fabric" for c in COLORS], "pink or purple clothing fabric",
    *[f"a {c} motorcycle helmet" for c in COLORS], "a pink or purple helmet",
    *STATUS_PROMPTS,
    "a clear sharp close-up photograph of a human head",
    "a blurred or obstructed close-up photograph of a human head",
]


class RegionSample(tuple):
    """Four-value pending tuple with internal sampling state, never sent in API data."""
    def __new__(cls, person, name, image, quality, budget, key, time_ms=None, single_person=False):
        obj = super().__new__(cls, (person, name, image, quality))
        obj.budget, obj.key = budget, key
        obj.time_ms, obj.single_person = time_ms, single_person
        return obj


def region_box(person, head):
    x, y, r, b = person
    w, h = r-x, b-y
    # Upper chest excludes lower arms, handlebars and most of the motorcycle body.
    left, top, right, bottom = (.18, 0., .82, .23) if head else (.24, .23, .76, .48)
    return tuple(round(v) for v in (x+w*left, y+h*top, x+w*right, y+h*bottom))



def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(b):
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


def iou(a, b):
    shared = intersection(a, b)
    return shared / (area(a) + area(b) - shared)


def association(person, bike):
    """Lower body over seat, head above bike. Reject feet extending onto the road."""
    x, y, r, b = person
    l, top, right, bottom = bike
    w, h = max(1, right - l), max(1, bottom - top)
    cx = ((x + r) / 2 - l) / w
    hip = (y + .62 * (b - y) - top) / h
    covered = intersection(person, bike) / area(person)
    if (not .02 <= cx <= .98 or not -.40 <= hip <= .75 or b > bottom + .08 * h
            or y > top + .14 * h or covered < .14 or not .42 <= (b-y)/h <= 3.5):
        return 0.
    return .45 * min(1., covered / .45) + .30 * (1 - abs(cx - .5)) + .25 * (1 - abs(hip - .18))


def hsv_details(image, mask=None):
    """Independent HSV baseline. Unclear pixels and a split vote abstain."""
    if min(image.shape[:2]) < 8:
        return dict(color=None, confidence=0., shares=None, reason="too_small")
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    buckets = np.full(h.shape, -1, np.int16)
    neutral = s < 48
    for k, color_mask in {
        "black": v < 52, "gray": neutral & (v >= 52) & (v < 145),
        "silver": neutral & (v >= 145) & (v < 205), "white": neutral & (v >= 205),
    }.items():
        buckets[color_mask] = PALETTE.index(k)
    chroma = (s >= 65) & (v >= 55)
    for k, color_mask in {
        "red": (h < 8) | (h >= 171), "orange": (h >= 8) & (h < 19), "yellow": (h >= 19) & (h < 35),
        "green": (h >= 35) & (h < 87), "blue": (h >= 87) & (h < 132),
        "other": (h >= 132) & (h < 171), "brown": (h < 19) & (v < 128),
    }.items():
        buckets[chroma & color_mask] = PALETTE.index(k)
    valid = np.ones(buckets.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != buckets.shape:
        raise ValueError("Color mask shape differs from image")
    if np.count_nonzero(valid) < 64:
        return dict(color=None, confidence=0., shares=None, reason="insufficient_foreground")
    shares = np.bincount(buckets[valid & (buckets >= 0)], minlength=len(PALETTE)) / np.count_nonzero(valid)
    best, second = shares.argsort()[-2:][::-1]
    accepted = shares[best] >= .4 and shares[best]-shares[second] >= .15
    return dict(color=PALETTE[best] if accepted else None, confidence=round(float(shares[best]), 4) if accepted else 0.,
                shares=shares.tolist(), top=PALETTE[best], topShare=float(shares[best]),
                margin=float(shares[best]-shares[second]), reason=None if accepted else "insufficient_dominance")


def hsv_color(image):
    reading = hsv_details(image)
    return reading["color"], reading["confidence"]



def region(image, p, others, head):
    x, y, r, b = p
    box = region_box(p, head)
    l, t, a, z = box
    if (min(a-l, z-t) < 10 or min(x, y) < 1 or r >= image.shape[1]-1 or b >= image.shape[0]-1
            or any(intersection(box, other) > .28 * area(box) for other in others)):
        return None, 0.
    patch = image[t:z, l:a]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    if sharpness < 24 or gray.std() < 7 or not 14 < gray.mean() < 244:
        return None, 0.
    return patch, min(1., min(patch.shape[:2]) / 30) * min(1., sharpness / 200)


def count_evidence(view, raw, source_shape):
    """A missed person is missing evidence, never an observation of zero riders."""
    if view["ambiguous"]:
        return dict(state="ambiguous", reason="ambiguous_association")
    if not view["people"]:
        reason = "no_person_detection" if not any(c == "person" for c, _, _ in raw) else "no_associated_person"
        return dict(state="missing", reason=reason)
    if any(p["association"] < .36 for p in view["people"]):
        return dict(state="partial", reason="weak_person_association")
    h, w = source_shape[:2]
    boxes = [p["sourceBox"] for p in view["people"]]
    if any(min(b[:2]) < 1 or b[2] >= w-1 or b[3] >= h-1 for b in boxes):
        return dict(state="partial", reason="person_cut_at_frame_boundary")
    return dict(state="usable", reason=None)


def collect(image, raw, detections, budget, pending, source_image=None, offset_ms=None):
    source = source_image if source_image is not None else image
    sx, sy = source.shape[1]/image.shape[1], source.shape[0]/image.shape[0]
    if sx < 1 or sy < 1 or abs(sx-sy) > max(sx, sy)*.01:
        raise ValueError("Source image must have the same aspect ratio and at least the detection resolution")
    scaled = lambda box: tuple(float(v)*scale for v, scale in zip(box, (sx, sy, sx, sy)))
    # A person-only aifix relabel is not evidence of a vehicle body.
    # aifix can relabel an open vehicle from truck to other at track end.
    # Only consider a rider seated visibly above it, never a person in a cabin.
    def eligible(kind, box):
        return kind in TYPES or (kind == "truck" and any(
            c == "person" and p[1] < box[1] - .25*(box[3]-box[1]) and association(p, box) >= .62
            for c, _, p in raw))
    bikes = [d for d in detections if eligible(d["cls"], d["bbox"])]
    if not bikes:
        return
    people = [(float(s), p) for cls, s, p in raw if cls == "person" and s >= .3]
    real = [(c, s, b) for c, s, b in raw if s >= .3 and eligible(c, b)]
    groups = {}
    for d in bikes:
        d["riderView"] = {"people": [], "ambiguous": False}
    for index, (conf, p) in enumerate(people):
        matches = sorted(((association(p, b), i) for i, (_, _, b) in enumerate(real)), reverse=True)
        if not matches or matches[0][0] < .62:
            continue
        score, i = matches[0]
        c, s, box = real[i]
        candidates = sorted(((iou(box, d["bbox"]), j) for j, d in enumerate(bikes) if d["cls"] == c), reverse=True)
        if not candidates or candidates[0][0] < .55:
            continue
        j = candidates[0][1]
        if (len(matches) > 1 and score - matches[1][0] < .12) or (
                len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .12):
            for d in bikes:
                if association(p, d["bbox"]) >= .5:
                    d["riderView"]["ambiguous"] = True
            continue
        groups.setdefault(j, []).append((index, score * (conf * s) ** .5, p))
    for j, group in groups.items():
        d = bikes[j]
        view = d["riderView"]
        if len(group) > 6 or any(iou(a[2], b[2]) > .65 for i, a in enumerate(group) for b in group[:i]):
            view["ambiguous"] = True
        if view["ambiguous"]:
            continue
        l, t, r, b = d["bbox"]
        for index, score, p in group:
            person = dict(x=round(((p[0]+p[2])/2-l)/max(1, r-l), 4),
                          y=round(((p[1]+p[3])/2-t)/max(1, b-t), 4),
                          height=round((p[3]-p[1])/max(1, b-t), 4),
                          association=round(score, 4), sourceBox=list(scaled(p)), regionEvidence={})
            view["people"].append(person)
            others = [scaled(box) for k, (_, box) in enumerate(people) if k != index]
            for name in ("head", "shirt"):
                box = region_box(scaled(p), name == "head")
                patch, quality = region(source, scaled(p), others, name == "head")
                person["regionEvidence"][name] = dict(box=list(box), sourceSize=[source.shape[1], source.shape[0]],
                    size=[box[2]-box[0], box[3]-box[1]], quality=float(quality),
                    geometryAccepted=patch is not None, selected=False,
                    reason="geometry_or_pixel_quality" if patch is None else "awaiting_quality_selection")
                if patch is not None:
                    key = (d["trackNo"], name, sum(a[2][0] < p[0] for a in group))
                    pending.append(RegionSample(person, name, patch.copy(), quality, budget, key,
                                                time_ms=offset_ms, single_person=len(group) == 1))
    for d in bikes:
        view = d["riderView"]
        evidence = count_evidence(view, raw, source.shape)
        # An unlinked nearby candidate can be a missed passenger. It cannot vote
        # for a larger count, but also cannot certify the smaller count.
        if evidence["state"] == "usable":
            linked = [tuple(v/scale for v, scale in zip(p["sourceBox"], (sx, sy, sx, sy))) for p in view["people"]]
            unresolved = [(s, p) for c, s, p in raw if c == "person" and association(p, d["bbox"]) >= .5
                          and not any(iou(p, b) > .65 for b in linked)]
            if unresolved:
                evidence = dict(state="partial", reason="unresolved_nearby_person", candidates=len(unresolved))
        view["countEvidence"] = evidence



def classify(scores, names, threshold):
    p = np.exp((scores - scores.max()) * 100.)
    p /= p.sum()
    best, second = p.argsort()[-2:][::-1]
    if p[best] < threshold or p[best] - p[second] < .18:
        return None, 0.
    return names[best], round(float(p[best]), 4)


def classify_details(scores, names, threshold):
    probability = np.exp((scores-scores.max())*100.)
    probability /= probability.sum()
    best, second = probability.argsort()[-2:][::-1]
    value, confidence = classify(scores, names, threshold)
    return dict(value=value, confidence=confidence, top=int(best), names=list(names),
                scores=scores.tolist(), probabilities=probability.tolist(),
                margin=float(probability[best]-probability[second]), threshold=threshold)


class RiderEncoder:
    """Existing CLIP image encoder, with independent presence/quality prompt comparisons."""
    def __init__(self, encoder: ImageEmbedder, selective_shirt_clip: bool = False,
                 retain_diagnostics: bool = False):
        self.encoder = encoder
        # Remains opt-in: the scoped cost comparison did not establish a gain.
        self.selective_shirt_clip = selective_shirt_clip
        self.retain_diagnostics = retain_diagnostics
        self.prompts = None
        self.last_diagnostics = []

    def select(self, pending):
        groups = {}
        selected = []
        for i, sample in enumerate(pending):
            if not isinstance(sample, RegionSample):
                selected.append(i)
            else:
                sample[0]["regionEvidence"][sample[1]].update(
                    selected=False, reason="lower_quality_in_batch")
                groups.setdefault((id(sample.budget), sample.key), []).append(i)
        for indices in groups.values():
            for i in sorted(indices, key=lambda i: -pending[i][3])[:3]:
                sample = pending[i]
                n, best = sample.budget.get(sample.key, (0, 0.))
                accepted = n < 3 or sample[3] >= best*1.15
                evidence = sample[0]["regionEvidence"][sample[1]]
                evidence.update(selected=accepted, reason=None if accepted else "no_quality_improvement")
                if accepted:
                    selected.append(i)
                    sample.budget[sample.key] = (n+1, max(best, sample[3]))
        return sorted(selected)

    def shirt_clip_required(self, sample, hsv):
        """Skip repeated CLIP only after a compatible audit and stable strong HSV.

        Neutral colours retain CLIP because bright skin/pink fabric can look
        white in HSV. Multi-person views retain CLIP instead of sharing a seat
        cache across potentially changing people. No pixel gate is relaxed.
        """
        if not self.selective_shirt_clip or not isinstance(sample, RegionSample) or sample.time_ms is None:
            return True, None
        key = ("shirt_hsv", *sample.key)
        if not sample.single_person:
            sample.budget.pop(key, None)
            return True, None
        p = sample[0]
        old = sample.budget.get(key, {})
        stable_geometry = (old and 0 < sample.time_ms-old["time"] <= 2000
                           and ((p["x"]-old["x"])**2 + (.6*(p["y"]-old["y"]))**2)**.5 <= .19
                           and .6 <= p["height"]/max(.01, old["height"]) <= 1.67)
        same = stable_geometry and (hsv["color"] is None or old.get("color") == hsv["color"])
        state = old if same else {}
        strong = hsv["color"] in ("red", "orange", "yellow", "green", "blue") and hsv["confidence"] >= .6
        state.update(color=hsv["color"] or state.get("color"), support=state.get("support", 0)+int(strong),
                     time=sample.time_ms, x=p["x"], y=p["y"], height=p["height"])
        sample.budget[key] = state
        skip = strong and state["support"] >= 2 and not state.get("clipConflict")
        return not skip, state

    def describe(self, pending):
        self.last_diagnostics = []
        indices = self.select(pending)
        if not indices:
            return
        chosen = [pending[i] for i in indices]
        work, deferred = [], []
        for sample in chosen:
            person, name, patch, quality = sample
            diagnostics = dict(person=person, name=name, clipEncoded=True)
            if self.retain_diagnostics:
                self.last_diagnostics.append(diagnostics)
            state = None
            if name == "shirt":
                hsv = hsv_details(patch)
                diagnostics["colorHSV"] = hsv
                if hsv["color"]:
                    person["shirtColorHsv"] = [hsv["color"], hsv["confidence"], quality]
                required, state = self.shirt_clip_required(sample, hsv)
                diagnostics["clipReason"] = ("identity_or_time_unavailable" if state is None else
                    "neutral_or_weak_hsv" if not state["support"] else
                    "initial_clip_audit" if not state.get("audited") else
                    "conflicting_clip_audit" if state.get("clipConflict") else "insufficient_hsv_repetitions")
                if not required:
                    diagnostics.update(clipEncoded=False, clipReason="stable_strong_hsv_after_clip_audit")
                    deferred.append((sample, diagnostics, state))
                    continue
            work.append((sample, diagnostics, state))
        self.describe_work(work)
        # Same-batch HSV repetitions may await their first CLIP audit. A
        # conflicting audit makes those exact crops fall back to CLIP as well.
        fallback = [item for item in deferred if not item[2].get("audited") or item[2].get("clipConflict")]
        for _, diagnostics, _ in fallback:
            diagnostics.update(clipEncoded=True, clipReason="conflicting_or_missing_clip_audit")
        self.describe_work(fallback)

    def describe_work(self, work):
        if not work:
            return
        if self.prompts is None:
            self.prompts = self.encoder.embed_prompts(PROMPTS)
        vectors = self.encoder.embed_images([s[0][2] for s in work])
        n = len(PALETTE)
        for ((person, name, patch, quality), diagnostics, state), scores in zip(work, vectors @ self.prompts.T, strict=True):
            if self.retain_diagnostics:
                diagnostics["cosines"] = scores.tolist()
            if name == "head":
                # Image quality is already checked in pixels. Keep this CLIP quality
                # comparison as diagnostic evidence, outside the helmet classes.
                diagnostics["quality"] = classify_details(scores[2*n+6:2*n+8], ("clear", "blurred"), .72)
                first = classify_details(scores[2*n:2*n+3], ("helmet", "no_helmet", None), .72)
                second = classify_details(scores[2*n+3:2*n+6], ("helmet", "no_helmet", None), .72)
                diagnostics.update(presenceFirst=first, presenceSecond=second)
                status = first["value"] if first["value"] == second["value"] else None
                if status:
                    person["helmetStatus"] = [status, min(first["confidence"], second["confidence"]), quality]
                if status != "helmet":
                    continue
                patch = patch[:max(1, round(.67*len(patch)))]
            color = classify_details(scores[:n] if name == "shirt" else scores[n:2*n], PALETTE, .45)
            hsv = diagnostics["colorHSV"] if name == "shirt" else hsv_details(patch)
            diagnostics.update(colorClip=color, colorHSV=hsv)
            if state is not None:
                state["audited"] = True
                state["clipConflict"] = state.get("clipConflict", False) or bool(color["value"] and color["value"] != hsv["color"])
            key = "shirtColor" if name == "shirt" else "helmetColor"
            if color["value"] and color["value"] == hsv["color"]:
                person[key] = [color["value"], round((color["confidence"]+hsv["confidence"])/2, 4), quality]
            # Retain both methods independently, including disagreement for temporal voting.
            if hsv["color"]:
                person[key+"Hsv"] = [hsv["color"], hsv["confidence"], quality]
            if color["value"]:
                person[key+"Clip"] = [color["value"], color["confidence"], quality]
