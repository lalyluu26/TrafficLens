"""CLIP colour probabilities of every thumbnail, as the original engine (full crop, generic prompts) and as aifix
(centre crop, class prompts). Run in the trafficlens-ai image (models from the model-cache volume)."""
import csv, json, sys
import cv2, numpy as np
sys.path[:0] = ["/app", "/aifix"]
from aifix_overlay import patches
from trafficlens.ai.models import ClipImageEmbedder
from trafficlens.domain.vocabulary import COLOR_PROMPTS, COLORS, PERSON_COLOR_PROMPTS

emb = ClipImageEmbedder("clip-ViT-B-32", "cpu")
items = list(csv.DictReader(open("/w/items.csv", encoding="utf-8")))
generic = emb.embed_prompts([COLOR_PROMPTS[c] for c in COLORS])
person = emb.embed_prompts([PERSON_COLOR_PROMPTS[c] for c in COLORS])
cls_m = {k: emb.embed_prompts(v) for k, v in patches.class_prompts().items()}
imgs = [cv2.imread("/w/" + it["file"]) for it in items]

def soft(v, m):
    s = v @ m.T * 100.0; p = np.exp(s - s.max()); return (p / p.sum()).round(5).tolist()

full = emb.embed_images(imgs)
centre = emb.embed_images([patches.centre(i, 0.15) for i in imgs])
c10s = emb.embed_images([patches.centre(i, 0.10) for i in imgs])
out = {}
for it, f, c, c10 in zip(items, full, centre, c10s):
    g = person if it["cls"] == "person" else generic
    out[it["key"]] = {"clip_original": soft(f, g), "clip_aifix": soft(c, cls_m.get(it["cls"], generic)),
                      "clip_full_class": soft(f, cls_m.get(it["cls"], generic)), "clip_centre_generic": soft(c, g),
                      "clip_centre10_generic": soft(c10, g)}
json.dump({"colors": list(COLORS), "probs": out}, open("/w/probs_clip.json", "w"), indent=0)
print(len(out))
