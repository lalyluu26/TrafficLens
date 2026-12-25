"""Colour accuracy on the hand-labelled thumbnails (labels.csv). A label "a|b" accepts either colour; "unknown"
(motion blur, several vehicles) is scored apart: the right answer there is no colour."""
import csv, json, sys
items = {r["key"]: r for r in csv.DictReader(open("items.csv", encoding="utf-8"))}
labels = {r["key"]: r["label"] for r in csv.DictReader(open("labels.csv", encoding="utf-8"))}
probs = {}
for f in ("probs_clip.json", "probs_viclip.json"):
    d = json.load(open(f, encoding="utf-8")); colors = d["colors"]
    for k, v in d["probs"].items():
        probs.setdefault(k, {}).update(v)
METHODS = ["clip_original", "clip_aifix", "clip_full_class", "clip_centre_generic", "clip_centre10_generic", "viclip_vi", "viclip_vi_class_centre"]
THRESH = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

def score(pred_of, keys):
    known = [k for k in keys if labels[k] != "unknown"]; unk = [k for k in keys if labels[k] == "unknown"]
    given = [k for k in known if pred_of(k)]
    right = [k for k in given if pred_of(k) in labels[k].split("|")]
    return {"n_known": len(known), "coverage": len(given) / len(known), "acc_given": len(right) / max(len(given), 1),
            "acc_all": len(right) / len(known), "wrong_all": (len(given) - len(right)) / len(known),
            "n_unknown": len(unk), "abstain_unknown": sum(1 for k in unk if not pred_of(k)) / max(len(unk), 1)}

rows = []
for grp, keys in (("main", [k for k in items if k.startswith("M")]), ("detrac", [k for k in items if k.startswith("D")]),
                  ("all", list(items))):
    for m in METHODS:
        for t in THRESH:
            def pred(k, m=m, t=t):
                p = probs[k][m]; b = max(range(len(p)), key=p.__getitem__)
                return colors[b] if p[b] >= t else None
            rows.append({"group": grp, "method": m, "min_conf": t, **score(pred, keys)})
    for col in ("stored_original", "stored_aifix"):
        if any(items[k][col] for k in keys) or col == "stored_original":
            rows.append({"group": grp, "method": col, "min_conf": "", **score(lambda k, col=col: items[k][col] or None, keys)})
with open("color_accuracy.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader()
    w.writerows([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
for r in rows:
    if r["group"] == "all" and r["min_conf"] in ("", 0.0, 0.3, 0.4, 0.5):
        print(f"{r['group']:6} {r['method']:24} t={r['min_conf']!s:4} cov={r['coverage']:.2f} acc_given={r['acc_given']:.2f} acc_all={r['acc_all']:.2f} wrong={r['wrong_all']:.2f} abstain_unk={r['abstain_unknown']:.2f} (known {r['n_known']}, unk {r['n_unknown']})")
