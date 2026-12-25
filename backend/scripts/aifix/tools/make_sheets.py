import csv, sys, cv2, numpy as np
from pathlib import Path
rows = []
for grp in ("main", "detrac"):
    for i, f in enumerate(sorted(Path(grp).glob("*.jpg"))):
        rows.append({"key": f"{grp[0].upper()}{i+1:03d}", "group": grp, "track_id": f.stem, "file": str(f).replace("\\", "/")})
with open("index.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, ["key", "group", "track_id", "file"]); w.writeheader(); w.writerows(rows)
CW, CH, COLS, PER = 210, 190, 6, 30
for grp in ("main", "detrac"):
    items = [r for r in rows if r["group"] == grp]
    for s in range(0, len(items), PER):
        chunk = items[s:s + PER]; n_rows = (len(chunk) + COLS - 1) // COLS
        sheet = np.full((n_rows * CH, COLS * CW, 3), 255, np.uint8)
        for k, r in enumerate(chunk):
            im = cv2.imread(r["file"]); h, w = im.shape[:2]; sc = min((CW - 10) / w, (CH - 30) / h)
            im = cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_CUBIC)
            y, x = (k // COLS) * CH, (k % COLS) * CW
            sheet[y + 2:y + 2 + im.shape[0], x + 5:x + 5 + im.shape[1]] = im
            cv2.putText(sheet, r["key"], (x + 5, y + CH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
        cv2.imwrite(f"sheet_{grp}_{s // PER + 1}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
print(len(rows))
