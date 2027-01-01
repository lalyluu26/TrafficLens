import csv
import hashlib
import io
import json
import re
import sqlite3
from contextlib import contextmanager

from labels import FIELDS, KEYS, FINISHED, flat, compare, metrics, validate

# Keep the existing SQLite key and CSV column for saved annotations.
DATA_KEY = "assisted"
PEOPLE = ("A", "B")
META = ["sample_id", "video_id", "track_id", "frame_id", "timestamp"]
COLUMNS = ["batch_id", "mode", "annotator", *META, *KEYS]
LEGACY_COLUMNS = ["batch_id", "mode", "annotator", *META, "status",
                  *FIELDS[:6], "bbox"]


def encode_csv(columns, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow(flat(row))
    return buf.getvalue().encode("utf-8-sig")


def meta(sample):
    return {key: sample[key] for key in META}


class Store:
    def __init__(self, folder, db):
        self.folder, self.db = folder, db
        self.reload()
        db.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS labels (
                batch TEXT, mode TEXT, who TEXT, sid TEXT, payload TEXT,
                PRIMARY KEY(batch,mode,who,sid))""")

    def reload(self):
        raw = (self.folder / "batch.json").read_bytes()
        batch = json.loads(raw)
        self.batch_id = hashlib.sha256(raw).hexdigest()[:20]
        self.samples = {s["sample_id"]: s for s in batch["samples"]}
        self.videos = {v["video_id"]: v for v in batch["videos"]}
        if (len(self.samples) != len(batch["samples"]) or not self.samples
                or len(self.videos) != len(batch["videos"]) or not self.videos
                or any(not re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in self.videos)
                or any(s["video_id"] not in self.videos for s in self.samples.values())):
            raise ValueError("Danh sách mẫu không hợp lệ")

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.db, timeout=10)
        try:
            with con:
                yield con
        finally:
            con.close()

    @staticmethod
    def initial(sample):
        return dict(status="pending", bbox=sample["bbox"],
                    **{k: sample["initial"].get(k, "") for k in FIELDS})

    def read(self, con=None):
        if con is None:
            with self.connect() as connection:
                return self.read(connection)
        rows = {who: {} for who in (*PEOPLE, "final")}
        for who, sid, payload in con.execute(
                "SELECT who,sid,payload FROM labels WHERE batch=? AND mode=?", (self.batch_id, DATA_KEY)):
            rows[who][sid] = {**dict.fromkeys(FIELDS, ""), **json.loads(payload)}
        return rows

    def ready(self, rows):
        return all(len(rows[p]) == len(self.samples) and
                   all(x["status"] in FINISHED for x in rows[p].values()) for p in PEOPLE)

    def save(self, who, values, importing=False):
        if who not in (*PEOPLE, "final") or not values:
            raise ValueError("Thiếu dữ liệu hoặc sai người gán nhãn")
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            rows = self.read(con)
            for sid, value in values.items():
                if sid not in self.samples or not isinstance(value, dict):
                    raise ValueError("Mẫu không hợp lệ")
                video = self.videos[self.samples[sid]["video_id"]]
                record = validate(value, video, final=who == "final")
                if who == "final":
                    if not self.ready(rows) or not compare(rows["A"][sid], rows["B"][sid]):
                        raise ValueError("Chỉ phân xử bất đồng sau khi cả hai hoàn tất")
                    reason = value.get("reason", "")
                    if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
                        raise ValueError("Cần lý do phân xử từ 1 đến 500 ký tự")
                    record["reason"] = reason.strip()
                elif rows[who].get(sid) == record:
                    continue
                elif rows["final"]:
                    raise ValueError("Đã phân xử. Các nhãn gốc được giữ nguyên.")
                elif importing and sid in rows[who]:
                    raise ValueError(f"CSV xung đột với nhãn đã lưu tại {sid}. Không nhập đè.")
                con.execute("INSERT OR REPLACE INTO labels VALUES(?,?,?,?,?)",
                            (self.batch_id, DATA_KEY, who, sid, json.dumps(record, ensure_ascii=False)))

    def import_csv(self, who, content):
        if who not in PEOPLE:
            raise ValueError("Sai người gán nhãn")
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
        if reader.fieldnames not in (COLUMNS, LEGACY_COLUMNS):
            raise ValueError("Không đúng tiêu đề CSV")
        values = {}
        for row in reader:
            row = {**dict.fromkeys(FIELDS, ""), **row}
            sid = row["sample_id"]
            if (sid not in self.samples or sid in values or None in row or None in row.values()
                    or row["batch_id"] != self.batch_id or row["annotator"] != who or row["mode"] != DATA_KEY
                    or any(row[k] != str(v) for k, v in meta(self.samples[sid]).items())):
                raise ValueError(f"Dòng {reader.line_num} sai lô, mẫu, nguồn, người hoặc trùng ID")
            row["bbox"] = json.loads(row["bbox"]) if row["bbox"] else None
            values[sid] = row
        if not values:
            raise ValueError("CSV không có mẫu")
        changes = {}
        for sid, row in values.items():
            if row["status"] == "pending" and all(
                    row[k] == v for k, v in self.initial(self.samples[sid]).items()):
                continue
            changes[sid] = row
        if changes:
            self.save(who, changes, importing=True)
        return len(changes)

    def personal(self, who, rows, *, reviewed=False):
        if who not in PEOPLE:
            raise ValueError("Sai người gán nhãn")
        return encode_csv(COLUMNS, (dict(batch_id=self.batch_id, mode=DATA_KEY, annotator=who,
                                         **meta(s), **rows[who].get(sid, self.initial(s)))
                                    for sid, s in self.samples.items()
                                    if not reviewed or rows[who].get(sid, {}).get("status") == "done"))

    def comparisons(self, rows):
        if not self.ready(rows):
            raise ValueError("Cần hoàn tất cả A và B trước khi đối chiếu")
        return [dict(sample_id=sid, a=rows["A"][sid], b=rows["B"][sid], final=rows["final"].get(sid),
                     diff=compare(rows["A"][sid], rows["B"][sid])) for sid in self.samples]

    def statistics(self, rows):
        output = []
        for vid, v in self.videos.items():
            ids = [k for k, s in self.samples.items() if s["video_id"] == vid]
            stats = dict(v)
            for who in PEOPLE:
                group = [rows[who].get(sid, {}) for sid in ids]
                stats[who+"_done"] = sum(r.get("status") in FINISHED for r in group)
                stats[who+"_review"] = sum(r.get("status") == "review" for r in group)
                stats[who+"_pending"] = len(ids)-stats[who+"_done"]-stats[who+"_review"]
                stats[who+"_motos"] = sum(r.get("status") == "done" and r.get("vehicle_type") == "motorcycle"
                                          for r in group)
            output.append(stats)
        return output

    def report(self):
        rows = self.read()
        return metrics([(s, rows["A"].get(k), rows["B"].get(k)) for k, s in self.samples.items()])

    def exports(self):
        rows = self.read()
        files = {f"annotations_{who}.csv": self.personal(who, rows) for who in PEOPLE}
        sample_rows = [dict(**meta(s), bbox=s["bbox"], views=s["views"],
                            **{k: s["initial"].get(k, "") for k in FIELDS})
                       for s in self.samples.values()]
        files["samples.csv"] = encode_csv([*META, "bbox", "views", *FIELDS], sample_rows)
        stats, report = self.statistics(rows), self.report()
        diffs, decisions, final = [], [], []
        if self.ready(rows):
            for item in self.comparisons(rows):
                sid = item["sample_id"]
                for key in item["diff"]:
                    diffs.append(dict(sample_id=sid, attribute=key, A=item["a"][key], B=item["b"][key]))
                result = item["final"] if item["diff"] else item["a"]
                if result:
                    if item["diff"]:
                        reason = result["reason"]
                        if reason.lstrip().startswith(("=", "+", "-", "@")):
                            reason = "'" + reason
                        decisions.append(dict(sample_id=sid, **{**result, "reason": reason}))
                    if result["status"] == "done":
                        final.append({**meta(self.samples[sid]), **{k: result[k] for k in KEYS}})
        for stat in stats:
            stat["final_motos"] = sum(r["vehicle_type"] == "motorcycle" and r["video_id"] == stat["video_id"]
                                      for r in final)
        files["dataset_statistics.csv"] = encode_csv(list(dict.fromkeys(k for row in stats for k in row)), stats)
        files["agreement_metrics.csv"] = encode_csv(list(report[0]), report)
        files["disagreements.csv"] = encode_csv(["sample_id", "attribute", "A", "B"], diffs)
        files["adjudication.csv"] = encode_csv(["sample_id", *KEYS, "reason"], decisions)
        files["final_annotations.csv"] = encode_csv([*META, *KEYS], final)
        return files
