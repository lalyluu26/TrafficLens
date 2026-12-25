"""Màu tính từ điểm ảnh (HSV) so với CLIP trên các ảnh đã gán nhãn. Chạy trong backend/data/eval/color_label.
Ngưỡng HSV đặt trước, không chỉnh theo nhãn; chỉ quét hai tham số của luật kết hợp, chọn trên nhóm này và kiểm trên nhóm kia."""
import csv, json
import cv2, numpy as np

CHROMA = ("red", "orange", "yellow", "green", "blue", "brown"); ACHROMA = ("white", "silver", "gray", "black")


def shares(img):
    h, w = img.shape[:2]; c = img[int(.15 * h):int(.85 * h) + 1, int(.1 * w):int(.9 * w) + 1]
    H, S, V = (x.astype(int).ravel() for x in cv2.split(cv2.cvtColor(c, cv2.COLOR_BGR2HSV)))
    col = (S >= 90) & (V >= 60); lamp = (V >= 235) & (S >= 60)  # tail lights, headlight halos
    body = ~lamp; n = max(1, body.sum()); warm = (H < 18) | (H >= 170)
    s = {"brown": col & warm & (V < 120), "red": col & ((H < 8) | (H >= 170)) & (V >= 120), "orange": col & (H >= 8) & (H < 18) & (V >= 120),
         "yellow": col & (H >= 18) & (H < 35), "green": col & (H >= 35) & (H < 86), "blue": col & (H >= 86) & (H < 131)}
    return {k: float((v & body).sum()) / n for k, v in s.items()}


items = {r["key"]: r for r in csv.DictReader(open("items.csv", encoding="utf-8"))}
labels = {r["key"]: r["label"] for r in csv.DictReader(open("labels.csv", encoding="utf-8"))}
d = json.load(open("probs_clip.json", encoding="utf-8")); names, P = d["colors"], d["probs"]
S = {k: shares(cv2.imread(r["file"])) for k, r in items.items()}


def predict(k, tau, floor, min_conf):
    """hue covering >= tau of the body wins; CLIP otherwise, and a CLIP hue seen on < floor of the pixels is refused."""
    s = S[k]; hue = max(s, key=s.get); p = P[k]["clip_original"]; b = int(np.argmax(p)); clip = names[b]
    if s[hue] >= tau: return hue
    if clip in CHROMA and s[clip] < floor: return None
    return clip if p[b] >= min_conf else None


def score(keys, f):
    known = [k for k in keys if labels[k] != "unknown"]; given = [k for k in known if f(k)]; ok = sum(f(k) in labels[k].split("|") for k in given)
    ch = [k for k in known if any(x in CHROMA for x in labels[k].split("|"))]
    return dict(n=len(known), cover=len(given) / len(known), right=ok / max(1, len(given)), wrong=(len(given) - ok) / len(known), hue_found=f"{sum((f(k) or '') in labels[k].split('|') for k in ch)}/{len(ch)}",
                hue_false=sum((f(k) or "") in CHROMA and f(k) not in labels[k].split("|") for k in known))


G = {"main": [k for k in items if k[0] == "M"], "detrac": [k for k in items if k[0] == "D"], "all": list(items)}
show = lambda name, f: print(f"{name:34}", *(f"{g}: " + " ".join(f"{a}={b:.2f}" if isinstance(b, float) else f"{a}={b}" for a, b in score(ks, f).items()) for g, ks in G.items()), sep="\n     ")
show("CLIP", lambda k: names[int(np.argmax(P[k]["clip_original"]))]); show("CLIP >= 0.4", lambda k: predict(k, 9, 0, 0.4))
for tau in (0.2, 0.3, 0.4, 0.5):
    for floor in (0.0, 0.05):
        show(f"hue>={tau} floor={floor} clip>=0.4", lambda k: predict(k, tau, floor, 0.4))
