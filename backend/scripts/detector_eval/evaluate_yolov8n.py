"""Standalone YOLOv8n evaluation on local UA-DETRAC JPG + XML (no tracker/services)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


CLASSES = ("car", "bus", "truck")
TYPE_MAP = {"car": "car", "van": "car", "bus": "bus", "others": "truck", "truck": "truck"}
SYSTEM_CLASSES = {"car", "bus", "truck", "person", "motorcycle", "bicycle"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def xyxy(element):
    left, top, width, height = (float(element.get(k)) for k in ("left", "top", "width", "height"))
    return left, top, left + width, top + height


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    overlap = intersection(a, b)
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0.0


def ignored(box, regions):
    return any(area(box) > 0 and intersection(box, region) / area(box) >= 0.5 for region in regions)


def load_sequence(folder):
    root = ET.parse(folder / (folder.name + ".xml")).getroot()
    if root.tag != "sequence" or root.get("name", folder.name) != folder.name:
        raise ValueError(f"XML sequence does not match {folder}")
    regions = [xyxy(box) for box in root.findall("./ignored_region/box")]
    frames = {}
    for frame in root.findall("./frame"):
        number = int(frame.get("num"))
        if number in frames:
            raise ValueError(f"Duplicate XML frame {folder.name}/{number}")
        targets = []
        for target in frame.findall("./target_list/target"):
            raw = target.find("attribute").get("vehicle_type")
            if raw not in TYPE_MAP:
                raise ValueError(f"Unsupported UA-DETRAC class: {raw}")
            targets.append({"id": int(target.get("id")), "class": TYPE_MAP[raw],
                            "raw_type": raw, "box": xyxy(target.find("box"))})
        frames[number] = targets
    images = sorted(folder.glob("img*.jpg"))
    image_frames = {int(path.stem[3:]) for path in images}
    if image_frames != set(frames) or len(images) != len(image_frames):
        raise ValueError(f"JPG frame IDs and XML frame IDs differ in {folder}")
    if not images:
        raise ValueError(f"No images in {folder}")
    return frames, regions, images


def match(predictions, targets):
    """Confidence-ordered one-to-one matching, IoU >= 0.5. Inputs already select a class."""
    used, pairs = set(), []
    for pred in sorted(predictions, key=lambda p: -p["confidence"]):
        candidates = [(iou(pred["box"], gt["box"]), index)
                      for index, gt in enumerate(targets) if index not in used]
        overlap, index = max(candidates, default=(0.0, -1))
        correct = overlap >= 0.5
        if correct:
            used.add(index)
        pairs.append((pred["confidence"], correct))
    return pairs


def pr_curve(pairs, n_gt):
    tp = 0
    recall, precision = [], []
    for rank, (_, correct) in enumerate(sorted(pairs, key=lambda pair: -pair[0]), 1):
        tp += int(correct)
        recall.append(tp / n_gt if n_gt else 0.0)
        precision.append(tp / rank)
    return recall, precision


def ap50(pairs, n_gt):
    """VOC all-point interpolated AP, same convention as scripts/eval/eval_common.py."""
    if not n_gt:
        return None
    recall, precision = pr_curve(pairs, n_gt)
    envelope = [0.0] * len(precision)
    best = 0.0
    for index in range(len(precision) - 1, -1, -1):
        best = max(best, precision[index])
        envelope[index] = best
    previous, value = 0.0, 0.0
    for rec, prec in zip(recall, envelope):
        value += (rec - previous) * prec
        previous = rec
    return value


def summarize(pairs, n_gt, threshold):
    kept = [correct for confidence, correct in pairs if confidence >= threshold]
    tp = sum(kept)
    fp, fn = len(kept) - tp, n_gt - tp
    return {"gt_boxes": n_gt, "predictions_at_operating_conf": len(kept), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / len(kept) if kept else (0.0 if n_gt else None),
            "recall": tp / n_gt if n_gt else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "ap50": ap50(pairs, n_gt)}


def score(frames, operating_conf, classes=CLASSES):
    classes = tuple(classes)
    if not classes or len(set(classes)) != len(classes) or not set(classes).issubset((*CLASSES, "motorcycle")):
        raise ValueError("Evaluation classes must be a nonempty subset of car/bus/truck/motorcycle")
    rows, curves = [], {}
    sequences = sorted({frame["sequence"] for frame in frames})
    for scope in ["all", *sequences]:
        selected = [frame for frame in frames if scope == "all" or frame["sequence"] == scope]
        for cls in [*classes, "vehicle"]:
            pairs, n_gt = [], 0
            ids = set()
            for frame in selected:
                gts = [g for g in frame["targets"]
                       if g["class"] in classes and (cls == "vehicle" or g["class"] == cls)]
                preds = [p for p in frame["predictions"]
                         if p["class"] in classes and (cls == "vehicle" or p["class"] == cls)]
                n_gt += len(gts)
                ids.update((frame["sequence"], g["id"]) for g in gts)
                pairs.extend(match(preds, gts))
            rows.append({"scope": scope, "class": cls, "frames": len(selected), "gt_vehicles": len(ids),
                         **summarize(pairs, n_gt, operating_conf)})
            if scope == "all":
                curves[cls] = pr_curve(pairs, n_gt)
    return rows, curves


def evaluate(args):
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "trafficlens-yolov8n-detection":
        raise ValueError("Input manifest is not a TrafficLens detector evaluation package")
    classes = tuple(args.classes or manifest.get("evaluation_classes", ["car", "bus"]))
    if not set(classes).issubset(manifest.get("evaluation_classes", CLASSES)):
        raise ValueError("Requested classes are outside this dataset's declared evaluation scope")
    if not 0 <= args.ap_conf <= args.operating_conf <= 1:
        raise ValueError("Require 0 <= ap_conf <= operating_conf <= 1")
    if args.batch < 1 or args.stride < 1 or args.warmup < 0 or args.benchmark_images < 1:
        raise ValueError("Invalid batch/stride/warmup/benchmark parameters")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output must be new or empty: {args.output}")
    print(f"Verifying {len(manifest['files'])} input checksums...", flush=True)
    for item in manifest["files"]:
        path = args.input / item["path"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Input checksum mismatch: {path}")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Enable GPU in Kaggle Session options / Accelerator.")

    print(f"Loading local checkpoint on {args.device}...", flush=True)
    model = YOLO(str(args.input / "yolov8n.pt"))
    class_ids = [index for index, name in model.names.items() if name in SYSTEM_CLASSES]
    if {model.names[index] for index in class_ids} != SYSTEM_CLASSES:
        raise ValueError("Checkpoint is missing expected COCO classes")
    jobs, totals = [], {}
    for name in manifest["sequences"]:
        gt, regions, images = load_sequence(args.input / "raw" / name)
        images = images[::args.stride]
        totals[name] = len(images)
        jobs.extend((name, path, gt[int(path.stem[3:])], regions) for path in images)
    if not jobs:
        raise ValueError("No frames to evaluate")
    options = dict(imgsz=args.imgsz, device=args.device, half=False, rect=True, iou=0.7,
                   max_det=300, classes=class_ids, verbose=False, augment=False)

    def read(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        if image.shape[:2] != (540, 960):
            raise ValueError(f"Expected original UA-DETRAC 960x540 images: {path}, got {image.shape}")
        return image

    def sync():
        if args.device != "cpu":
            torch.cuda.synchronize(int(args.device))

    print(f"Warm-up; then evaluating {len(jobs)} frames, batch={args.batch}...", flush=True)
    first = read(jobs[0][1])
    for _ in range(args.warmup):
        model.predict(first, conf=args.ap_conf, **options)
    sync()
    records, batch_times = [], []
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for offset in range(0, len(jobs), args.batch):
            batch = jobs[offset:offset + args.batch]
            images = [read(job[1]) for job in batch]
            sync()
            tick = time.perf_counter()
            results = model.predict(images, conf=args.ap_conf, **options)
            sync()
            batch_times.append((time.perf_counter() - tick, len(batch)))
            for job, result in zip(batch, results, strict=True):
                name, path, targets, regions = job
                predictions = [{"class": model.names[int(cls)], "confidence": float(conf), "box": box}
                               for box, conf, cls in zip(result.boxes.xyxy.cpu().tolist(),
                                                         result.boxes.conf.cpu().tolist(),
                                                         result.boxes.cls.cpu().tolist(), strict=True)]
                kept_gt = [g for g in targets if not ignored(g["box"], regions)]
                kept_pred = [p for p in predictions if not ignored(p["box"], regions)]
                record = {"sequence": name, "frame": int(path.stem[3:]),
                          "targets": kept_gt, "predictions": kept_pred,
                          "ignored_gt": len(targets) - len(kept_gt),
                          "ignored_predictions": len(predictions) - len(kept_pred)}
                records.append(record)
                handle.write(json.dumps(record) + "\n")
            print(f"Evaluated {min(offset + args.batch, len(jobs))}/{len(jobs)} frames", flush=True)
    evaluation_wall_seconds = time.perf_counter() - started
    rows, curves = score(records, args.operating_conf, classes)
    benchmark = [read(job[1]) for job in jobs[:args.benchmark_images]]
    for _ in range(args.warmup):
        model.predict(benchmark[0], conf=args.operating_conf, **options)
    latencies = []
    for image in benchmark:
        sync()
        tick = time.perf_counter()
        model.predict(image, conf=args.operating_conf, **options)
        sync()
        latencies.append((time.perf_counter() - tick) * 1000)
    supported = [row["ap50"] for row in rows
                 if row["scope"] == "all" and row["class"] in classes and row["ap50"] is not None]
    training = (model.ckpt or {}).get("train_args", {}) or {}
    metrics = {"evaluation_code_sha256": sha256(__file__),
               "checkpoint_metadata": {"task": model.task, "parameters": sum(p.numel() for p in model.model.parameters()),
                "scale": model.model.yaml.get("scale"), "model_yaml": str(model.model.yaml.get("yaml_file", "")),
                "training_data_reference": str(training["data"]) if training.get("data") is not None else None,
                "checkpoint_ultralytics": (model.ckpt or {}).get("version")},
               "configuration": {"classes": list(classes), "imgsz": args.imgsz, "rect": True, "half": False, "nms_iou": 0.7,
                "max_det": 300, "ap_conf": args.ap_conf, "operating_conf": args.operating_conf,
                "batch": args.batch, "stride": args.stride, "device": args.device, "warmup": args.warmup},
               "environment": {"torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "opencv": cv2.__version__, "torch_threads": torch.get_num_threads(),
                "gpu": torch.cuda.get_device_name(int(args.device))
                if args.device != "cpu" else None},
               "input_manifest": manifest, "frames_by_sequence": totals, "rows": rows,
               "map50_supported_classes": statistics.mean(supported) if supported else None,
               "timing": {"evaluation_wall_seconds": evaluation_wall_seconds,
                "batch_predict_ms_per_image": sum(t for t, _ in batch_times) * 1000 / len(jobs),
                "batch1_benchmark_images": len(latencies), "batch1_predict_mean_ms": statistics.mean(latencies),
                "batch1_predict_p50_ms": float(np.percentile(latencies, 50)),
                "batch1_predict_p95_ms": float(np.percentile(latencies, 95))},
               "ignored_gt_boxes": sum(frame["ignored_gt"] for frame in records),
               "ignored_prediction_boxes": sum(frame["ignored_predictions"] for frame in records),
               "non_scored_predictions": dict(Counter(p["class"] for frame in records
                    for p in frame["predictions"] if p["class"] not in classes))}
    (args.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib.pyplot as plt
    for cls, (recall, precision) in curves.items():
        if recall:
            plt.step(recall, precision, where="post", label=cls)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output / "pr_curve.png", dpi=160)
    plt.close()
    report = ["# Đánh giá YOLOv8n trên dữ liệu UA-DETRAC cục bộ", "",
              f"Tổng {len(jobs)} ảnh; số ảnh từng chuỗi: {totals}.", "",
              f"Precision/Recall tại confidence {args.operating_conf}; ghép một-một IoU ≥ 0,5.",
              f"AP50 dùng prediction từ confidence {args.ap_conf}, nội suy VOC all-point.", "",
              "| Phạm vi | Lớp | Xe GT | Box GT | Precision | Recall | F1 | AP50 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda value: "—" if value is None else f"{value:.4f}"
    for row in rows:
        report.append(f"| {row['scope']} | {row['class']} | {row['gt_vehicles']} | {row['gt_boxes']} | "
                      + " | ".join(fmt(row[key]) for key in ("precision", "recall", "f1", "ap50")) + " |")
    report.extend(["", f"mAP50 trung bình các lớp có GT: {fmt(metrics['map50_supported_classes'])}.", "",
        f"Thiết bị: {metrics['environment']['gpu'] or 'CPU'}; FP32; imgsz={args.imgsz}.",
        f"Batch=1, confidence={args.operating_conf}: trung bình {statistics.mean(latencies):.2f} ms/ảnh "
        f"trên {len(latencies)} ảnh đầu sau {args.warmup} lượt warm-up.", "",
        "## Phạm vi và giới hạn", "",
        "- Chấm detector sau NMS, trước ByteTrack; không chấm tracking, CLIP, thuộc tính người hoặc tìm kiếm.",
        "- Dùng JPG gốc đã có trên máy; không mô phỏng nén JPEG của simulator/Offline.",
        f"- Phạm vi lớp: {', '.join(classes)}. van → car; chỉ ánh xạ others → truck nếu chấm truck.",
        "- vehicle gộp các lớp đang chấm và bỏ qua phân biệt loại; không phải một lớp dùng tính mAP.",
        "- Loại GT và prediction có ít nhất 50% diện tích nằm trong một vùng ignored_region (đối xứng).",
        "- Người, xe máy và xe đạp không có GT tương ứng nên không được chấm trong thí nghiệm này.",
        "- Đây là đánh giá trên các chuỗi cục bộ đã chọn, không phải kết quả benchmark toàn bộ UA-DETRAC.",
        "- Tốc độ là thời gian gọi predict có đồng bộ GPU, gồm tiền xử lý/suy luận/NMS và overhead Python; "
        "không gồm đọc ảnh, tải model, truyền mạng, Kafka hoặc Spark.",
        "- Batch=1 dùng các ảnh đầu, chỉ là mẫu đo tốc độ; batch lớn phục vụ tăng tốc đánh giá.",
        ("- Số đo GPU Kaggle không đại diện cho tốc độ CPU của hệ thống đang triển khai."
         if args.device != "cpu" else "- Số đo CPU này thuộc container đánh giá riêng; không phải độ trễ toàn pipeline Streaming."),
        "- Các frame gần nhau có tương quan; số box không phải số xe độc lập. Đọc thêm cột Xe GT.",
        "- Thư viện/GPU khác có thể tạo sai khác số học nhỏ; phiên bản và SHA256 đã lưu trong metrics.json.",
        "- Lớp ít xe GT cần được diễn giải thận trọng; thiếu GT thì AP là null.", ""])
    (args.output / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=None)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--operating-conf", type=float, default=0.25)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--benchmark-images", type=int, default=30)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
