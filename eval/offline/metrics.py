"""Conservative, object-level evaluation. No AI track ID is ground truth."""
from __future__ import annotations

import hashlib
import json
import math
from statistics import mean

QUALITY_KEYS = ("precision", "recall", "f1", "precision_at_5", "recall_at_5", "mrr")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def evaluate(case, truth, results, judgment=None):
    empty = {key: None for key in QUALITY_KEYS}
    if truth["status"] != "VERIFIED" or not truth["exhaustive"]:
        return "NEEDS_MANUAL_VERIFICATION", empty, "Ground Truth chưa xác minh đầy đủ."
    objects = {obj["object_id"]: obj for obj in truth["objects"]}
    if case["group"] == "no_results":
        if not truth.get("absence_verified") or objects:
            return "NEEDS_MANUAL_VERIFICATION", empty, "Chưa xác minh sự vắng mặt trong toàn bộ phạm vi."
        return ("PASS" if not results else "FAIL"), empty, "Yêu cầu kết quả rỗng."
    if not objects:
        return "NEEDS_MANUAL_VERIFICATION", empty, "Thiếu danh sách đối tượng phù hợp."
    # The API DTO has no object bounding box. Do not guess identity from labels/time.
    # Reviewer assigns each real thumbnail to an independently observed object (or null).
    labels = []
    if results:
        if not judgment or judgment.get("status") != "VERIFIED" or not judgment.get("reviewer"):
            return "NEEDS_MANUAL_VERIFICATION", empty, "Cần đối chiếu thumbnail với ảnh/video gốc."
        if judgment.get("results_sha256") != digest(results) or judgment.get("truth_sha256") != digest(truth):
            return "NEEDS_MANUAL_VERIFICATION", empty, "Đối chiếu thủ công thuộc kết quả/Ground Truth khác."
        entries = judgment.get("entries", [])
        if len(entries) != len(results) or [e.get("rank") for e in entries] != list(range(1, len(results) + 1)):
            return "NEEDS_MANUAL_VERIFICATION", empty, "Phải đối chiếu mọi hạng kết quả, kể cả không phù hợp."
        for result, entry in zip(results, entries):
            object_id = entry.get("object_id")
            if "object_id" not in entry or not entry.get("evidence") or not entry.get("reason"):
                return "NEEDS_MANUAL_VERIFICATION", empty, "Thiếu nhãn, minh chứng hoặc lý do đối chiếu."
            if object_id is not None:
                obj = objects.get(object_id)
                if not obj:
                    return "NEEDS_MANUAL_VERIFICATION", empty, "Object ID không thuộc Ground Truth."
                # Never accept a track ID by itself as identity evidence.
                if result.get("cameraId") != obj["camera_id"] or result.get("sourceName") != obj["video"]:
                    return "NEEDS_MANUAL_VERIFICATION", empty, "Sai camera/video khi đối chiếu."
                offset = result.get("offset")
                if not isinstance(offset, (int, float)) or not obj["appearance_seconds"][0] - 1 <= offset <= obj["appearance_seconds"][1] + 1:
                    return "NEEDS_MANUAL_VERIFICATION", empty, "Mốc thời gian không khớp đối tượng (dung sai 1s)."
            labels.append(object_id)
    # Collapse reviewed fragments of the same physical object, keeping first rank.
    # Irrelevant results remain FP, unless reviewer gives the same physical duplicate key.
    seen = set()
    unique = []
    for i, label in enumerate(labels):
        entry = judgment["entries"][i]
        key = ("gt", label) if label else ("irrelevant", entry.get("duplicate_key") or f"rank:{i}")
        if key in seen:
            continue
        seen.add(key)
        unique.append(label)
    tp = sum(label is not None for label in unique)
    precision = tp / len(unique) if unique else 0.0
    recall = tp / len(objects)
    top = unique[:5]
    top_tp = sum(label is not None for label in top)
    metrics = {"precision": precision, "recall": recall,
               "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
               "precision_at_5": top_tp / 5, "recall_at_5": top_tp / len(objects),
               "mrr": next((1 / rank for rank, label in enumerate(unique, 1) if label), 0.0),
               "tp": tp, "fp": len(unique) - tp, "fn": len(objects) - tp,
               "duplicates_removed": len(labels) - len(unique)}
    passed = precision >= case["pass_criteria"]["min_precision"] and recall >= case["pass_criteria"]["min_recall"]
    return ("PASS" if passed else "FAIL"), metrics, "Đã đối chiếu đối tượng và loại các mảnh track trùng được xác minh."


def percentile(values, quantile):
    values = sorted(values)
    position = (len(values) - 1) * quantile
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def aggregate(records):
    eligible = [r for r in records if r["status"] in ("PASS", "FAIL")]
    ranked = [r for r in eligible if r.get("metrics", {}).get("precision") is not None]
    # Successful real searches only, including ungraded searches; never preflight/error times.
    times = [r["response_ms"] for r in records if r.get("search_completed") and r.get("response_ms") is not None]
    output = {"pass_rate": mean(r["status"] == "PASS" for r in eligible) if eligible else None,
              "quality_included": len(eligible), "quality_excluded": len(records) - len(eligible),
              "ranking_included": len(ranked), "ranking_excluded": len(records) - len(ranked),
              "latency_included": len(times)}
    for key in QUALITY_KEYS:
        output[key] = mean(r["metrics"][key] for r in ranked) if ranked else None
    output.update(response_avg_ms=mean(times) if times else None,
                  response_p50_ms=percentile(times, .5) if times else None,
                  response_p95_ms=percentile(times, .95) if times else None)
    return output
