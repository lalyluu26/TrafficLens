"""Annotation schema, comparisons and agreement before adjudication."""
import json
from collections import Counter

from common import iou

COLORS = dict(black="Đen", white="Trắng", gray="Xám", silver="Bạc", red="Đỏ",
              blue="Xanh dương", green="Xanh lá", yellow="Vàng", brown="Nâu",
              orange="Cam", other="Khác", unknown="Không xác định")
HELMETS = {**COLORS, "no_helmet": "Không đội mũ"}
OPTIONS = {
    "vehicle_type": dict(car="Ô tô", truck="Xe tải", bus="Xe buýt", motorcycle="Xe máy",
                         bicycle="Xe đạp", other="Khác", unknown="Không xác định"),
    "color": COLORS,
    "direction": dict(ltr="Trái → phải", rtl="Phải → trái", up="Lên", down="Xuống",
                      stopped="Đứng yên", unknown="Không xác định"),
    "shirt_color": COLORS,
    "helmet_color": HELMETS,
    "riders": {**{str(i): str(i) for i in range(1, 7)}, "unknown": "Không xác định"},
}
for number in range(2, 7):
    OPTIONS[f"shirt_color_{number}"] = COLORS
    OPTIONS[f"helmet_color_{number}"] = HELMETS
FIELDS = list(OPTIONS)
RIDER_FIELDS = FIELDS[3:]
RIDER_TYPES = ("motorcycle", "bicycle", "other")
KEYS = ["status", *FIELDS, "bbox"]
FINISHED = ("done", "rejected")


def validate(row, video, *, final=False):
    status = row.get("status")
    if status not in (FINISHED if final else (*FINISHED, "review", "pending")):
        raise ValueError("Trạng thái không hợp lệ")
    clean = dict(status=status)
    for key, choices in OPTIONS.items():
        value = row.get(key, "")
        if not isinstance(value, str) or (value and value not in choices):
            raise ValueError(f"Sai giá trị {key}")
        if status == "rejected" or (key in RIDER_FIELDS and clean["vehicle_type"] not in RIDER_TYPES):
            value = ""
        clean[key] = value
    count = int(clean["riders"]) if clean["riders"].isdigit() else 1
    for number in range(count + 1, 7):
        clean[f"shirt_color_{number}"] = ""
        clean[f"helmet_color_{number}"] = ""
    box = row.get("bbox")
    if box is not None:
        if (not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box)
                or not (0 <= box[0] < box[2] <= video["width"] and 0 <= box[1] < box[3] <= video["height"])):
            raise ValueError("Khung ngoài ảnh hoặc không hợp lệ")
    if status == "done" and (not box or not clean["vehicle_type"]):
        raise ValueError("Hãy vẽ khung và chọn loại phương tiện, hoặc chọn Không xác định")
    clean["bbox"] = None if status == "rejected" else box
    return clean


def compare(a, b):
    return [k for k in KEYS if a.get(k, "") != b.get(k, "")]


def kappa(pairs, weighted=False):
    # Linear distance for ordinal ratings. Constant marginals give undefined kappa.
    n = len(pairs)
    def cost(x, y):
        return abs(int(x)-int(y)) if weighted else int(x != y)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(cost(x, y)*nx*ny for x, nx in left.items() for y, ny in right.items())
    observed = sum(cost(x, y) for x, y in pairs)
    return round(1 - observed*n/expected, 6) if expected else None


def metrics(rows):
    # rows = [(original sample, annotator A, annotator B), ...]
    rows = [(s, a, b) for s, a, b in rows
            if a and b and a["status"] in FINISHED and b["status"] in FINISHED]
    results = []
    for field in KEYS:
        pairs = []
        for s, a, b in rows:
            if field != "status" and (a["status"] != "done" or b["status"] != "done"):
                continue
            x, y = a.get(field, ""), b.get(field, "")
            if field == "bbox" and (x == s["bbox"] or y == s["bbox"]):
                continue
            if x and y and "unknown" not in (x, y):
                pairs.append((x, y))
        n = len(pairs)
        diff = sum(x != y for x, y in pairs)
        result = dict(attribute=field, valid=n, disagreements=diff,
                      agreement_pct=round(100*(n-diff)/n, 4) if n else None,
                      cohen_kappa=None, weighted_kappa=None, mean_iou=None)
        if field == "bbox":
            if n:
                result["mean_iou"] = round(sum(iou(x, y) for x, y in pairs)/n, 6)
        else:
            result["cohen_kappa"] = kappa(pairs)
            if field == "riders":
                result["weighted_kappa"] = kappa(pairs, weighted=True)
        results.append(result)
    return results


def flat(row):
    return {k: json.dumps(v, ensure_ascii=False, separators=(",", ":")) if isinstance(v, (dict, list))
            else v for k, v in row.items()}
