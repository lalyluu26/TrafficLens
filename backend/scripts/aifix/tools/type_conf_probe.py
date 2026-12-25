"""Read-only: would a threshold on the type confidence (vehicle_conf) mark the wrong trucks as "other vehicle"
without hitting the right ones? Main stack: eye-checked labels (class_tracks.csv, column seen).
UA-DETRAC f3: ground-truth raw type of each track (track_gt_map.csv) joined with vehicle_conf (db_tracks.csv).

  backend/.venv/Scripts/python backend/scripts/aifix/tools/type_conf_probe.py backend/data/eval/<recheck>/classes/class_tracks.csv \
      backend/data/eval/<experiment dir>
"""
import csv, sys
from collections import Counter, defaultdict
main_csv, f3 = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(main_csv, encoding="utf-8")))
print("seen values:", Counter(r["seen"] for r in rows).most_common(20))
TH = (0.20, 0.25, 0.30, 0.35)
def ok(r):
    s = r["seen"].strip()
    if not s: return None
    return s == r["vehicle_type"]
print("\nMain stack: tracks below threshold, by type (right / wrong / unchecked)")
for t in TH:
    c = defaultdict(Counter)
    for r in rows:
        if float(r["vehicle_conf"]) < t:
            c[r["vehicle_type"]][{True: "right", False: "wrong", None: "unchecked"}[ok(r)]] += 1
    print(f"  < {t:.2f}: " + "; ".join(f"{k} {dict(v)}" for k, v in sorted(c.items())))
tot = defaultdict(Counter)
for r in rows: tot[r["vehicle_type"]][{True: "right", False: "wrong", None: "unchecked"}[ok(r)]] += 1
print("  all:   " + "; ".join(f"{k} {dict(v)}" for k, v in sorted(tot.items())))
print("\ntruck tracks on the main stack:")
for r in sorted((r for r in rows if r["vehicle_type"] == "truck"), key=lambda r: float(r["vehicle_conf"])):
    print(f"  conf {float(r['vehicle_conf']):.3f}  frames {r['frames']:>3}  seen={r['seen']}  {r['id']}")
# UA-DETRAC
conf = {r["id"]: float(r["vehicle_conf"]) for r in csv.DictReader(open(f"{f3}/db_tracks.csv", encoding="utf-8"))}
gm = list(csv.DictReader(open(f"{f3}/track_gt_map.csv", encoding="utf-8")))
print("\nUA-DETRAC f3: predicted type x ground-truth raw type, with vehicle_conf")
by = defaultdict(list)
for r in gm:
    by[(r["vehicle_type"], r["gt_raw_type"] or "(none)")].append(conf.get(r["track"], float("nan")))
for (p, g), v in sorted(by.items()):
    v.sort()
    print(f"  pred {p:10} gt {g:8} n={len(v):3}  min {v[0]:.3f} med {v[len(v)//2]:.3f}  " + " ".join(f"<{t:.2f}:{sum(x < t for x in v)}" for t in TH))
