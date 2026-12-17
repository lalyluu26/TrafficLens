"""Extract real video frames only; never calls search or the AI pipeline."""
from pathlib import Path
import hashlib
import json
import os

import cv2
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def main():
    manifest = []
    for camera in range(1, 4):
        for split in (1, 2):
            name = f"camera{camera}_offline_{split}.mp4"
            source = REPO / f"src/video_mock/TrafficVideos/camera{camera}/offline/{name}"
            target = ROOT / "data" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.link(source, target)  # same bytes, no second video allocation
            frames = ROOT / "data" / "evidence" / source.stem
            frames.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(source))
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            sheet = Image.new("RGB", (1920, 1500), "white")
            saved = []
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % round(fps) == 0:
                    second = index / fps
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    filename = f"frame_{round(second):02d}.jpg"
                    image.save(frames / filename, quality=92)
                    tile = image.resize((480, 270))
                    n = len(saved)
                    x, y = (n % 4) * 480, (n // 4) * 300
                    sheet.paste(tile, (x, y + 30))
                    ImageDraw.Draw(sheet).text((x + 6, y + 6), f"{source.stem} | {second:.3f}s", fill="black")
                    saved.append({"offset_seconds": second, "frame_index": index, "image": f"data/evidence/{source.stem}/{filename}"})
                index += 1
            cap.release()
            sheet.save(frames / "contact_sheet.jpg", quality=92)
            manifest.append({"name": name, "camera_id": f"CAM-0{camera}", "split": "baseline" if split == 1 else "extended", "original": source.relative_to(REPO).as_posix(), "path": f"data/{name}", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "fps": fps, "frame_count": count, "decoded_frame_count": index, "duration_seconds": count / fps, "frames": saved})
    (ROOT / "data/manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
