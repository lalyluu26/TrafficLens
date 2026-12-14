"""Optional read-only retrievalBaseline v1 catalog for OCR, ASR and object counts."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from ..core.errors import ServiceUnavailableError
from ..core.util import norm


def fold(text):
    return " ".join(norm(text).split())


def filter_catalog(path: Path | None, hits: list, filters: dict) -> tuple[list, dict]:
    if not path:
        raise ServiceUnavailableError("Chưa cấu hình catalog OCR/ASR/đối tượng.")
    matched = []
    missing = 0
    try:
        uri = path.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            if dict(db.execute("SELECT key, value FROM meta")).get("schema_version") != "1":
                raise ValueError("Unknown catalog version")
            modalities = {row[0] for row in db.execute("SELECT DISTINCT kind FROM coverage")}
            if not set(filters) <= modalities:
                raise ServiceUnavailableError("Catalog chưa xử lý loại dữ liệu được yêu cầu.")
            for hit in hits:
                e = hit["entity"]
                name = Path(e["filename"]).stem
                ids = [e["video_id"], name]
                if name.startswith("L") and "_V" in name:
                    ids.extend(["batch1_" + name, "batch2_" + name])
                placeholders = ",".join("?" for _ in ids)
                rows = db.execute(
                    f"SELECT video_id, time FROM frames WHERE video_id IN ({placeholders}) AND frame_id=?",
                    [*ids, e["frame_id"]],
                ).fetchall()
                if len(rows) != 1 or (rows[0][1] is not None and abs(rows[0][1] - e["time"]) > 0.05):
                    missing += 1
                    continue
                key = (rows[0][0], e["frame_id"])
                coverage = {r[0] for r in db.execute(
                    "SELECT kind FROM coverage WHERE video_id=? AND frame_id=?", key)}
                if not set(filters) <= coverage:
                    missing += 1
                    continue
                if "objects" in filters:
                    counts = dict(db.execute(
                        "SELECT label, count FROM objects WHERE video_id=? AND frame_id=?", key))
                    if any(counts.get(k, 0) < v for k, v in filters["objects"].items()):
                        continue
                for kind in ("ocr", "asr"):
                    if kind in filters:
                        row = db.execute(f"SELECT text FROM {kind} WHERE video_id=? AND frame_id=?", key).fetchone()
                        if not row or fold(filters[kind]) not in fold(row[0] or ""):
                            break
                else:
                    matched.append(hit)
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        raise ServiceUnavailableError("Không đọc được catalog metadata v1.") from exc
    return matched, {"scope": "retrieved_candidates_only", "candidate_count": len(hits),
                     "matched": len(matched), "unprocessed_candidates": missing}
