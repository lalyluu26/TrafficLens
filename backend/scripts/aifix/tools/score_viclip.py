"""ViCLIP-OT colour probabilities of every thumbnail (×100 softmax, as InferenceEngine._describe):
generic Vietnamese prompts on the full crop (TL_VICLIP_COLOR=viclip) and Vietnamese class prompts on the centre."""
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from trafficlens.domain.vocabulary import COLOR_LABELS_VI, COLORS
from transformers import AutoModel

REV = "5a4b59089007fc4943811c368dd44c12cf780988"
NOUN_VI = {"car": "ô tô", "truck": "xe tải", "bus": "xe buýt", "motorcycle": "xe máy", "bicycle": "xe đạp"}
model = AutoModel.from_pretrained("minhnguyent546/ViCLIP-OT", revision=REV, trust_remote_code=True).eval()
items = list(csv.DictReader(open("items.csv", encoding="utf-8")))

def text(prompts):
    return np.asarray(model.encode_text(prompts, batch_size=16, normalize=True), dtype=np.float32)

generic = text([f"một chiếc xe màu {COLOR_LABELS_VI[c]}" for c in COLORS])
person = text([f"một người mặc quần áo màu {COLOR_LABELS_VI[c]}" for c in COLORS])
per_cls = {k: text([f"một chiếc {n} màu {COLOR_LABELS_VI[c]}" for c in COLORS]) for k, n in NOUN_VI.items()}
per_cls["person"] = person

def centre(im, m=0.15):
    w, h = im.size; dx, dy = int(w * m), int(h * m)
    return im if w - 2 * dx < 8 or h - 2 * dy < 8 else im.crop((dx, dy, w - dx, h - dy))

imgs = [Image.open(it["file"]).convert("RGB") for it in items]
full = np.asarray(model.encode_image(imgs, batch_size=16, normalize=True), dtype=np.float32)
cen = np.asarray(model.encode_image([centre(i) for i in imgs], batch_size=16, normalize=True), dtype=np.float32)

def soft(v, m):
    s = v @ m.T * 100.0; p = np.exp(s - s.max()); return (p / p.sum()).round(5).tolist()

out = {it["key"]: {"viclip_vi": soft(f, person if it["cls"] == "person" else generic),
                   "viclip_vi_class_centre": soft(c, per_cls.get(it["cls"], generic))} for it, f, c in zip(items, full, cen)}
json.dump({"colors": list(COLORS), "probs": out, "revision": REV}, open("probs_viclip.json", "w"), indent=0)
print(len(out))
