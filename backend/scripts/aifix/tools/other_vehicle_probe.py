"""Read-only: can CLIP (the stack's own image/text embedder) tell a real truck from a jeepney or a van?
Main stack: the thumbnails of the eye-checked tracks (class_tracks.csv). UA-DETRAC: crops of ground-truth boxes
(raw types others/van/bus/car) from the local sequences, the largest box of each target, padded 6 % like crop_box.
Lỗi 3 (patches.other_vehicle uses the same prompts, OTHER_PROMPTS). Reads files and calls the embedding service only:

  backend/.venv/Scripts/python backend/scripts/aifix/tools/other_vehicle_probe.py --ai-url http://localhost:<port of ai 8100> \
      --main backend/data/eval/<recheck>/classes --detrac backend/data/raw/detrac --out backend/data/eval/bug3_probe/clip_truck_probe.csv
"""
import argparse, base64, csv, json, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
import cv2, httpx, numpy as np

PROMPTS = {
    "truck": ("a photo of a truck", "a photo of a lorry", "a photo of a cargo truck", "a photo of a pickup truck"),
    "jeepney": ("a photo of a jeepney", "a photo of a jeepney with a long roof"),
    "van": ("a photo of a van", "a photo of a minivan"),
    "bus": ("a photo of a bus", "a photo of a city bus"),
    "car": ("a photo of a car", "a photo of a sedan", "a photo of an SUV"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--ai-url", required=True); ap.add_argument("--main", required=True); ap.add_argument("--detrac", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--cars", type=int, default=40)
a = ap.parse_args()
cli = httpx.Client(timeout=120)
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
names = list(PROMPTS)
T = np.stack([unit(np.mean([unit(v) for v in cli.post(f"{a.ai_url}/v1/embed/text", json={"texts": list(PROMPTS[n])}).raise_for_status().json()["vectors"]], axis=0)) for n in names])
def classify(img):
    ok, buf = cv2.imencode(".jpg", img); assert ok
    v = unit(cli.post(f"{a.ai_url}/v1/embed/image", json={"imageB64": base64.b64encode(buf).decode()}).raise_for_status().json()["vector"])
    s = T @ v; p = np.exp(100 * (s - s.max())); p /= p.sum()
    return {n: round(float(x), 3) for n, x in zip(names, p)}
rows = []
# main stack thumbnails
main = Path(a.main)
cars = 0
for r in csv.DictReader(open(main / "class_tracks.csv", encoding="utf-8")):
    if r["vehicle_type"] in ("person", "motorcycle", "bicycle"): continue
    if r["vehicle_type"] == "car":
        cars += 1
        if cars > a.cars: continue
    img = cv2.imread(str(main / "thumbnails" / r["thumbnail_key"]))
    if img is None: continue
    rows.append({"src": "main", "id": r["id"], "yolo": r["vehicle_type"], "truth": r["seen"] or "(car, unchecked)", "h": img.shape[0], "w": img.shape[1], **classify(img)})
# UA-DETRAC ground truth
for xml in sorted(Path(a.detrac).glob("*/*.xml")):
    seq = xml.parent.name
    best = {}
    for fr in ET.parse(xml).getroot().iterfind("./frame"):
        num = int(fr.get("num"))
        for t in fr.iterfind("./target_list/target"):
            b, at = t.find("box"), t.find("attribute")
            w, h = float(b.get("width")), float(b.get("height"))
            raw = at.get("vehicle_type") if at is not None else "others"
            key = int(t.get("id"))
            if key not in best or w * h > best[key][0]:
                best[key] = (w * h, num, float(b.get("left")), float(b.get("top")), w, h, raw)
    per = Counter()
    for tid, (_, num, x, y, w, h, raw) in sorted(best.items()):
        if raw == "car":
            per["car"] += 1
            if per["car"] > a.cars // 2: continue
        img = cv2.imread(str(xml.parent / f"img{num:05d}.jpg"))
        if img is None: continue
        px, py = w * 0.06, h * 0.06
        H, W = img.shape[:2]
        crop = img[max(0, int(y - py)):min(H, int(y + h + py)), max(0, int(x - px)):min(W, int(x + w + px))]
        if min(crop.shape[:2]) < 24: continue
        rows.append({"src": f"detrac:{seq}", "id": f"{seq}#{tid}@{num}", "yolo": "", "truth": raw, "h": crop.shape[0], "w": crop.shape[1], **classify(crop)})
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
def top(r): return max(names, key=lambda n: r[n])
print("CLIP top class by (source, YOLO type, truth):")
agg = defaultdict(Counter)
for r in rows: agg[(r["src"].split(":")[0], r["yolo"], r["truth"])][top(r)] += 1
for k, v in sorted(agg.items()): print(f"  {k[0]:6} yolo={k[1] or '-':6} truth={k[2]:18} n={sum(v.values()):3}  {dict(v.most_common())}")
print("\nmain stack truck tracks:")
for r in rows:
    if r["yolo"] == "truck": print(f"  truth={r['truth']:8} " + " ".join(f"{n} {r[n]:.2f}" for n in names) + f"  {r['w']}x{r['h']}")
print("\nUA-DETRAC 'others' targets:")
for r in rows:
    if r["truth"] == "others": print(f"  {r['id']:22} " + " ".join(f"{n} {r[n]:.2f}" for n in names) + f"  {r['w']}x{r['h']}")
print("\nwrote", out, len(rows), "rows")
