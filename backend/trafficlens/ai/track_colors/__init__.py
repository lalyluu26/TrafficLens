"""Track-level paint and rider colour inference with the verified 467-sample release."""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / "assets"


def checked_file(filename, expected):
    path = ASSETS / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Invalid colour model checksum: {filename}")
    return path


@lru_cache(maxsize=1)
def classifiers():
    manifest = json.loads((ASSETS / "manifest.json").read_bytes())
    models = {}
    for name, length in {"car": 450, "bike": 450, "helmet_color": 340, "shirt_color": 258, "torso": 162}.items():
        spec = manifest["heads"][name]
        path = checked_file(name + ".npz", spec["sha256"])
        with np.load(path, allow_pickle=False) as saved:
            model = dict(saved)
        if model["z"].shape[1] != length or model["w"].shape != (len(model["z"]), len(model["names"])):
            raise ValueError(f"Invalid feature dimensions for {name}")
        models[name] = model
    return manifest, models


def pack(values):
    """Compact JSON-safe observations. No frame pixels or torch objects in checkpoints."""
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def selected_views(views, field, limit=None):
    top = sorted((v for v in views if field in v), key=lambda v: -v.get(field+"Quality", v["quality"]))
    return top[:limit or max(3, round(.6*len(top)))]


def pool(views, field, limit=None):
    top = selected_views(views, field, limit)
    if not top:
        return None
    return np.median([np.frombuffer(base64.b64decode(v[field], validate=True), dtype="<f4")
                      for v in top], axis=0)


def probabilities(name, vector):
    from .features import estimate
    manifest, models = classifiers()
    spec = manifest["heads"][name]
    return estimate(models[name], {0: vector}, [0], spec["balance"], spec["staged"])[0]


def fusion(original, torso):
    if not original or not torso:
        return original or torso
    labels = sorted(set(original) | set(torso))
    a,b = (np.array([scores.get(c,0.) for c in labels]) for scores in (original,torso))
    def gap(values):
        low,high = np.sort(values)[-2:]
        return high-low
    weight = classifiers()[0]["heads"]["torso"]["weight"] * min(1., (gap(b)+.04)/(gap(a)+.04))
    return dict(zip(labels, ((1-weight)*a+weight*b).tolist(), strict=True))


def predict(name, views):
    base = pool(views, "base", 3 if name=="helmet_color" else 5)
    sharp = pool(views, "segment")
    scores = probabilities(name, np.r_[base,sharp]) if base is not None and sharp is not None else {}
    if name=="shirt_color":
        torso = pool(views, "torso")
        if torso is not None:
            scores = fusion(scores, probabilities("torso", torso))
    return sorted(scores.items(), key=lambda item: -item[1])


def paint(kind, views, fallback_color=None):
    if not views or kind not in ("car", "motorcycle"):
        return None
    scores = predict("car" if kind=="car" else "bike", views)
    if not scores:
        return None
    color, score = scores[0]
    accepted = score >= views[0]["minimum"]
    checked = [v for v in selected_views(views, "segment") if "redShare" in v]
    weak_red = (kind=="motorcycle" and (color if accepted else fallback_color)=="red"
                and checked and np.median([v["redShare"] for v in checked]) < .08
                and sum(v["redOutside"] for v in checked) > len(checked)/2)
    if not accepted and not weak_red:
        return None
    base = {id(v) for v in selected_views(views, "base", 5)}
    masks = {id(v) for v in selected_views(views, "segment")}
    previews = [dict(v["preview"], offsetMs=v.get("offsetMs"), base=id(v) in base,
                     segment=id(v) in masks) for v in views
                if v.get("preview") and (id(v) in base or id(v) in masks)]
    return (None if weak_red else color), (0. if weak_red else round(score, 4)), dict(
        method=classifiers()[0]["version"], region="foreground",
        **({"views": previews} if previews else {}),
        samples=len(views), reason="weak_paint_support" if weak_red else None, scoreType="model_softmax",
        topColors=[dict(color=c,score=round(p,4)) for c,p in scores[:2]])


def rider_colors(person, group):
    for key,name in (("shirtColor","shirt_color"), ("helmetColor","helmet_color")):
        if key=="helmetColor" and person.get("helmetStatus")!="helmet":
            continue
        views = [p["trainedColors"][key] for p in group if key in p.get("trainedColors", {})]
        if len(views)<2:
            continue
        scores = predict(name, views)
        if not scores:
            continue
        value, confidence = scores[0]
        person[key] = value
        person[key+"Conf"] = round(confidence,4)
        person[key+"Method"] = classifiers()[0]["version"]
        person.pop(key+"UnknownReason",None)
        person["methodVotes"].setdefault(key,{})["trained"] = dict(
            value=value,confidence=person[key+"Conf"],samples=len(views),scoreType="model_softmax")
