"""Track-level association and voting using bounded, checkpoint-safe observations."""
from collections import Counter
from math import hypot
from statistics import mean, median

VERSION = "rider-v3"


def vote(readings, minimum=2, consensus=.7):
    readings = sorted(readings, key=lambda v: -v[2])[:5]
    weights = Counter()
    for value, confidence, quality in readings:
        if value:
            weights[value] += confidence * max(quality, .001)
    if not weights or not sum(weights.values()):
        return None, None
    value, weight = weights.most_common(1)[0]
    support = [p for v, p, _ in readings if v == value]
    share = weight / sum(weights.values())
    if len(support) < minimum or share < consensus:
        return None, None
    return value, round(share * mean(support), 4)


def remember(views, t, kind, view):
    if view is None:
        return
    # Retain original relative centres, never images or CLIP tensors.
    history = views.setdefault(kind, [])
    history.append((t, view))
    if len(history) > 36:
        # Keep early high quality appearance observations and recent geometry.
        del history[12]


def align(reference, people):
    """One-to-one relative motion check. Reject crossings and uncertain assignments."""
    matched, used = [], set()
    for anchor in reference:
        distances = sorted((hypot(p["x"]-anchor["x"], .6*(p["y"]-anchor["y"])), i)
                           for i, p in enumerate(people))
        distance, i = distances[0]
        if i in used or distance > .19 or (len(distances) > 1 and distances[1][0] - distance < .065):
            return None
        used.add(i)
        matched.append(people[i])
    return matched


def _count_summary(kind, views, direction, motion):
    if kind not in ("motorcycle", "bicycle", "other"):
        return {"status": "not_applicable", "people": []}
    history = views.get(kind, [])
    unknown = {"status": "unknown", "people": [], "frames": len(history)}
    if not history:
        return dict(unknown, countReason="no_rider_views")
    explicit = any("countEvidence" in v for _, v in history)
    evidence = [(t, v) for t, v in history if v.get("countEvidence", {}).get("state") == "usable"] if explicit else history
    denominator = len(evidence)
    detail = dict(totalFrames=len(history), usableFrames=denominator,
                  frameStates=dict(Counter(v.get("countEvidence", {}).get("state", "legacy") for _, v in history)),
                  coverage=round(denominator/len(history), 4))
    if explicit:
        unknown["countEvidence"] = detail
    valid = [(t, v["people"]) for t, v in evidence if not v["ambiguous"] and 1 <= len(v["people"]) <= 6]
    if len(valid) < 2:
        return dict(unknown, countReason="fewer_than_2_valid_person_frames")
    n, support = Counter(len(ps) for _, ps in valid).most_common(1)[0]
    larger_seen = any(not v["ambiguous"] and len(v["people"]) > n for _, v in history)
    if support < .6 * denominator or larger_seen:
        return dict(unknown, countReason="count_support_below_60pct_or_larger_count_seen")
    same = [(t, ps) for t, ps in valid if len(ps) == n]
    anchor = max(same, key=lambda item: min(p["association"] for p in item[1]))[1]
    frames = {t: aligned for t, ps in same if (aligned := align(anchor, ps))}
    if explicit:
        # Disconnected glimpses do not establish a coherent count. Keep the
        # denominator across all usable views, including competing evidence.
        segments = [[]]
        for t in sorted(frames):
            if segments[-1] and t-segments[-1][-1] > 2000:
                segments.append([])
            segments[-1].append(t)
        longest = max(segments, key=len)
        frames = {t: frames[t] for t in longest}
    if len(frames) < max(2, .6 * denominator) or max(frames) - min(frames) < 150:
        return dict(unknown, countReason="unstable_person_alignment_or_insufficient_time_support")
    groups = list(zip(*frames.values(), strict=True))
    strengths = [mean(p["association"] for p in g) for g in groups]
    if min(strengths) < .36:
        return dict(unknown, countReason="association_strength_below_0.36")
    people = [describe_person(g) for g in groups]
    # Order only for consistent side views. A markedly smaller person ahead
    # of an adult is not automatically the driver.
    ordered = []
    if motion == "moving" and n == 1 and .22 <= median(p["x"] for p in groups[0]) <= .78:
        ordered = [0]
    elif motion == "moving" and direction in ("ltr", "rtl") and n > 1:
        sign = 1 if direction == "ltr" else -1
        order = sorted(range(n), key=lambda i: -sign * median(p["x"] for p in groups[i]))
        if all(sign * (ps[i]["x"]-ps[j]["x"]) > .13 for ps in frames.values() for i, j in zip(order, order[1:])):
            heights = [median(p["height"] for p in groups[i]) for i in order]
            if heights[0] >= .9 * max(heights):
                ordered = order
            elif heights[0] < .6 * heights[1] and heights[1] >= .9 * max(heights):
                ordered = [order[1], order[0], *order[2:]]
    for rank, i in enumerate(ordered, 1):
        people[i].update(role="driver" if rank == 1 else "passenger", riderIndex=rank,
                         roleConf=round(strengths[i] * len(frames) / len(history), 4))
    result = dict(status="known", count=n, countConf=round(min(strengths)*len(frames)/denominator, 4),
                  frames=len(history), people=[people[i] for i in ordered] if ordered else people)
    if explicit:
        result["countEvidence"] = dict(detail, agreeingFrames=len(frames), supportFraction=round(len(frames)/denominator, 4))
    return result



def describe_person(group):
    person = dict(role="unknown", observations=len(group),
                  associationConf=round(mean(p["association"] for p in group), 4), methodVotes={})
    for key in ("shirtColor", "helmetStatus", "helmetColor"):
        if key == "helmetColor" and person.get("helmetStatus") != "helmet":
            continue
        value, confidence = vote([p[key] for p in group if key in p])
        if key != "helmetStatus":
            h, hp = vote([p[key+"Hsv"] for p in group if key+"Hsv" in p], consensus=.85)
            c, cp = vote([p[key+"Clip"] for p in group if key+"Clip" in p], consensus=.85)
            person["methodVotes"][key] = dict(combined=dict(value=value, confidence=confidence),
                hsv=dict(value=h, confidence=hp, minimumConfidence=.6),
                clip=dict(value=c, confidence=cp, minimumConfidence=.65))
            hsv_ok = h is not None and hp >= .6
            clip_ok = c is not None and cp >= .65
            # A stable alternative at the original CLIP acceptance level is negative
            # evidence, even when it is not strong enough for a CLIP-only prediction.
            repeated_conflict = hsv_ok and c is not None and cp >= .45 and h != c
            if repeated_conflict or (hsv_ok and clip_ok and h != c):
                value, confidence = None, None
                person[key+"UnknownReason"] = "repeated_method_disagreement"
            elif not value and (hsv_ok or clip_ok):
                value = h if hsv_ok else c
                confidence = min(hp,cp) if hsv_ok and clip_ok else hp if hsv_ok else cp
                person[key+"Method"] = "hsv+clip" if hsv_ok and clip_ok else "hsv" if hsv_ok else "clip"
        if value:
            person[key], person[key+"Conf"] = value, confidence
    person.setdefault("helmetStatus", "unknown")
    if any(p.get("trainedColors") for p in group):
        from ..ai.track_colors import rider_colors
        rider_colors(person, group)
    return person



def individual_groups(history):
    """One-to-one geometry only. Attribute colours never decide person identity."""
    groups = []
    for t, view in history:
        if view["ambiguous"]:
            continue
        people = [p for p in view["people"] if p["association"] >= .36]
        used = set()
        for p in people:
            candidates = []
            for i, group in enumerate(groups):
                if i in used or t-group[-1][0] > 2000 or t <= group[-1][0]:
                    continue
                previous = group[-1][1]
                if not .6 <= p["height"]/max(.01, previous["height"]) <= 1.67:
                    continue
                distance = hypot(p["x"]-previous["x"], .6*(p["y"]-previous["y"]))
                if distance <= .19:
                    candidates.append((distance, i))
            candidates.sort()
            if candidates:
                distance, i = candidates[0]
                if len(candidates)>1 and candidates[1][0]-distance < .065:
                    continue
                previous = groups[i][-1][1]
                alternatives = sorted(hypot(q["x"]-previous["x"], .6*(q["y"]-previous["y"])) for q in people)
                if len(alternatives)>1 and alternatives[1]-alternatives[0] < .065:
                    continue
                groups[i].append((t,p));used.add(i)
            elif len(groups) < 12:
                groups.append([(t,p)]);used.add(len(groups)-1)
    stable = [g for g in groups if len(g)>=2 and g[-1][0]-g[0][0]>=150]
    stable.sort(key=lambda g: (-len(g), -mean(p["association"] for _,p in g)))
    chosen = []
    for group in stable:
        x,y = median(p["x"] for _,p in group), median(p["y"] for _,p in group)
        # Fragmented evidence at the same seat cannot create two people.
        if any(hypot(x-median(p["x"] for _,p in other), .6*(y-median(p["y"] for _,p in other)))<.13 for other in chosen):
            continue
        chosen.append(group)
        if len(chosen)==6:
            break
    return [[p for _,p in group] for group in chosen]



def summarize(kind, views, direction, motion):
    result = _count_summary(kind, views, direction, motion)
    if result["status"] == "unknown":
        result["people"] = [describe_person(group) for group in individual_groups(views.get(kind, []))]
    return result
