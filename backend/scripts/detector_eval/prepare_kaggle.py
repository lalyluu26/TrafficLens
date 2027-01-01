"""Package selected local JPG/XML sequences and the deployment checkpoint; generate a self-contained notebook."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from evaluate_yolov8n import CLASSES, TYPE_MAP, load_sequence, sha256


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def notebook():
    runner = (HERE / "evaluate_yolov8n.py").read_text(encoding="utf-8")
    blocks = [
        ("markdown", "# TrafficLens — đánh giá YOLOv8n trên UA-DETRAC\n\n"
         "1. Upload ZIP dữ liệu thành một **private Kaggle Dataset** và Add Input vào notebook.\n"
         "2. Trong Session options, bật GPU và Internet (Internet chỉ để cài đúng phiên bản ultralytics).\n"
         "3. Run All. Notebook chỉ suy luận và chấm điểm, không huấn luyện.\n"
         "4. Tải ZIP kết quả cuối notebook. Tốc độ là của GPU Kaggle.\n\n"
         "Dữ liệu là JPG + XML đã có trong dự án, không cần video MP4. "
         "Chấm tất cả ảnh của hai chuỗi đã chọn, không phải toàn bộ UA-DETRAC."),
        ("code", "from pathlib import Path\nimport json, sys, subprocess\n"
         "candidates = []\n"
         "for path in Path('/kaggle/input').rglob('manifest.json'):\n"
         "    try:\n"
         "        info = json.loads(path.read_text())\n"
         "    except (ValueError, OSError):\n"
         "        continue\n"
         "    if info.get('kind') == 'trafficlens-yolov8n-detection':\n"
         "        candidates.append((path.parent, info))\n"
         "assert len(candidates) == 1, f'Add Input đúng một gói dữ liệu đã chuẩn bị; tìm thấy: {candidates}'\n"
         "INPUT, MANIFEST = candidates[0]\n"
         "print('Input:', INPUT)\nprint(json.dumps(MANIFEST['sequences'], indent=2))\n"
         "version = MANIFEST['runtime']['ultralytics']\n"
         "subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', f'ultralytics=={version}'], check=True)"),
        ("code", "import torch\n"
         "assert torch.cuda.is_available(), 'Hãy bật GPU trong Session options / Accelerator rồi chạy lại.'\n"
         "print('GPU:', torch.cuda.get_device_name(0))\n"
         "print('Torch:', torch.__version__)\n"
         "# Notebook dùng GPU 0; có hai GPU cũng không cần dùng cả hai cho model nhỏ này.\n"
         "BATCH = 16\nIMGSZ = 640\nOPERATING_CONF = 0.25\nSTRIDE = 1\nCLASSES = MANIFEST.get('evaluation_classes', ['car', 'bus'])"),
        ("code", "%%writefile /kaggle/working/evaluate_yolov8n.py\n" + runner),
        ("code", "from datetime import datetime, timezone\n"
         "OUTPUT = Path('/kaggle/working') / ('yolov8n-eval-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))\n"
         "command = [sys.executable, '/kaggle/working/evaluate_yolov8n.py',\n"
         "           '--input', str(INPUT), '--output', str(OUTPUT), '--device', '0',\n"
         "           '--batch', str(BATCH), '--imgsz', str(IMGSZ),\n"
         "           '--operating-conf', str(OPERATING_CONF), '--stride', str(STRIDE), '--classes', *CLASSES]\n"
         "print(' '.join(command))\nsubprocess.run(command, check=True)"),
        ("code", "from IPython.display import Markdown, display, Image, FileLink\n"
         "import pandas as pd\nimport shutil\n"
         "display(pd.read_csv(OUTPUT / 'metrics.csv'))\n"
         "display(Image(filename=str(OUTPUT / 'pr_curve.png')))\n"
         "display(Markdown((OUTPUT / 'report.md').read_text()))\n"
         "archive = shutil.make_archive(str(OUTPUT), 'zip', OUTPUT)\n"
         "display(FileLink(Path(archive).name))\n"
         "print('Lưu output bằng Save Version / Save & Run All nếu cần giữ kết quả sau khi tắt phiên.')"),
    ]
    cells = []
    for index, (kind, source) in enumerate(blocks):
        cell = {"id": f"trafficlens-{index}", "cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=REPO / "tools/annotation/work/raw")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", default=["MVI_20011", "MVI_20032"])
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=["car", "bus"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "trafficlens-yolov8n-input.zip"
    notebook_path = args.out / "evaluate-yolov8n-kaggle.ipynb"
    if archive.exists() or notebook_path.exists():
        raise FileExistsError("Use a fresh output directory to preserve earlier packages")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    runtime = json.loads(args.runtime.read_text(encoding="utf-8-sig"))
    if not runtime.get("ultralytics"):
        raise ValueError("runtime.json must contain the deployment ultralytics version")
    files = [(args.weights, "yolov8n.pt")]
    replacements = {}
    sequences = {}
    for name in args.sequences:
        folder = args.raw / name
        gt, regions, images = load_sequence(folder)
        original_boxes = [g for rows in gt.values() for g in rows]
        selected_boxes = [g for g in original_boxes if g["class"] in args.classes]
        xml = ET.parse(folder / f"{name}.xml").getroot()
        for frame in xml.findall("./frame"):
            target_list = frame.find("target_list")
            if target_list is not None:
                for target in list(target_list):
                    raw = target.find("attribute").get("vehicle_type")
                    if TYPE_MAP[raw] not in args.classes:
                        target_list.remove(target)
                if "density" in frame.attrib:
                    frame.set("density", str(len(target_list)))
        replacements[f"raw/{name}/{name}.xml"] = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
        sequences[name] = {"images": len(images), "xml_frames": len(gt), "ignored_regions": len(regions),
                           "first_frame": min(gt), "last_frame": max(gt),
                           "gt_boxes_before_ignore": len(selected_boxes),
                           "gt_vehicles_before_ignore": len({g['id'] for g in selected_boxes}),
                           "excluded_gt_boxes": len(original_boxes) - len(selected_boxes)}
        files.extend((path, f"raw/{name}/{path.name}") for path in [folder / f"{name}.xml", *images])
    manifest = {"kind": "trafficlens-yolov8n-detection", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "sequences": sequences, "runtime": runtime, "checkpoint_sha256": sha256(args.weights),
                "scope": "Selected local JPG/XML sequences, not the full UA-DETRAC benchmark",
                "evaluation_classes": args.classes,
                "class_mapping": {key: value for key, value in TYPE_MAP.items() if value in args.classes},
                "derived_xml": True, "source_xml_unchanged": True,
                "runner_sha256": sha256(HERE / "evaluate_yolov8n.py"),
                "files": [{"path": name,
                           "bytes": len(replacements[name]) if name in replacements else path.stat().st_size,
                           "sha256": hashlib.sha256(replacements[name]).hexdigest() if name in replacements else sha256(path)}
                          for path, name in files]}
    manifest["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    manifest["working_tree_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip())
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as handle:
        handle.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for path, name in files:
            if name in replacements:
                handle.writestr(name, replacements[name])
            else:
                handle.write(path, name)
    notebook_path.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"archive": str(archive), "archive_MB": round(archive.stat().st_size / 1e6, 2),
                      "notebook": str(notebook_path), "sequences": sequences}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
