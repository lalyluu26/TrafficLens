"""Prepare an explicitly selected video interval for manual detection labeling; no AI."""

import argparse
import csv
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    import av
    import cv2
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--start", type=float, default=60)
    parser.add_argument("--end", type=float, default=80)
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--classes", nargs="+", choices=["car", "bus", "motorcycle", "truck"],
                        default=["car", "bus", "motorcycle", "truck"])
    args = parser.parse_args()
    if not 0 <= args.start < args.end or args.sample_fps <= 0:
        raise ValueError("Invalid interval or sample rate")
    if not args.source.is_file() or not args.ffmpeg.is_file():
        raise FileNotFoundError("Missing input video or FFmpeg")
    args.output.mkdir(parents=True, exist_ok=False)
    images = args.output / "images"
    images.mkdir()
    samples, tiles = [], []
    next_time = args.start
    first_time = None
    with av.open(str(args.source)) as container:
        for number, frame in enumerate(container.decode(video=0), 1):
            if frame.time is None:
                raise ValueError("Video has frames without presentation timestamps")
            if first_time is None:
                first_time = frame.time
            timestamp = frame.time - first_time
            if timestamp >= args.end:
                break
            if timestamp + 1e-7 < next_time:
                continue
            if next_time >= args.end:
                break
            image = frame.to_ndarray(format="bgr24")
            local = len(samples) + 1
            filename = f"frame_{local:04d}.png"
            if not cv2.imwrite(str(images / filename), image):
                raise OSError(filename)
            height, width = image.shape[:2]
            samples.append({"frame_id": local, "image": "images/" + filename,
                            "source_frame_id_1based": number, "source_pts_seconds": frame.time,
                            "source_time_seconds": timestamp, "target_time_seconds": next_time,
                            "clip_time_seconds": timestamp - args.start, "width": width, "height": height})
            tile = cv2.resize(image, (424, 240))
            cv2.rectangle(tile, (0, 0), (424, 28), (0, 0, 0), -1)
            cv2.putText(tile, f"#{local} source {timestamp:.3f}s frame {number}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 1)
            tiles.append(tile)
            next_time += 1 / args.sample_fps
    expected = len(np.arange(args.start, args.end, 1 / args.sample_fps))
    if len(samples) != expected:
        raise ValueError(f"Interval not fully covered: {len(samples)} / {expected} samples")
    def time_token(value):
        return f"{value:04.0f}" if float(value).is_integer() else str(value).replace('.', 'p')

    batch_name = f"dot3_{time_token(args.start)}_{time_token(args.end)}"
    clip = args.output / f"{batch_name}.mp4"
    command = [str(args.ffmpeg), "-hide_banner", "-loglevel", "error", "-n", "-ss", str(args.start),
               "-i", str(args.source), "-t", str(args.end - args.start), "-map", "0:v:0", "-an",
               "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-fps_mode", "passthrough", str(clip)]
    subprocess.run(command, check=True)
    with (args.output / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(args.output / "contact_sheet.jpg"), sheet)
    manifest = {"kind": "trafficlens-manual-detection-labeling", "source": str(args.source.resolve()),
                "source_sha256": digest(args.source), "interval_seconds": [args.start, args.end],
                "end_exclusive": True, "sample_fps": args.sample_fps, "sample_rule": "first source frame at or after each target timestamp",
                "sample_count": len(samples), "classes": args.classes,
                "excluded_classes": [name for name in ["car", "bus", "motorcycle", "truck"] if name not in args.classes],
                "excluded_video": "camera1_offline_1.mp4",
                "label_status": "unreviewed", "source_images_are_lossless_decoded_png": True,
                "preview_clip_is_reencoded": True, "inference_run": False,
                "preview_clip": clip.name, "clip_sha256": digest(clip), "ffmpeg_command": command, "frames": samples}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    annotations = {"status": "unreviewed", "classes": manifest["classes"], "bbox_format": "xyxy in original image pixels",
                   "frames": [{**item, "reviewed": False, "objects": [], "ignored_regions": []} for item in samples]}
    (args.output / "annotations-template.json").write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = f"""# Lô gán nhãn: {args.source.name}, [{args.start:g}, {args.end:g}) giây

Chỉ dùng video đợt 3.mp4. Không dùng camera1_offline_1.mp4 trong lô bổ sung này.
{len(samples)} ảnh PNG gốc được lấy {args.sample_fps:g} ảnh/giây từ giây {args.start:g} đến trước giây {args.end:g}.
Clip MP4 là bản xem trước đã mã hóa lại; ảnh PNG trích trực tiếp từ video gốc.
frames.csv ghi số frame và thời gian gốc, không đánh đồng số ảnh mẫu với frame video.

Chưa có nhãn chuẩn. objects=[] và reviewed=false là CHƯA GÁN NHÃN, không phải ảnh
đã xác nhận không có xe. Không dùng template hiện tại để tính Precision/Recall/AP.

Gán tất cả các lớp được khai báo trong manifest.json trong các frame được chọn, kể cả xe
YOLO không tìm được. Chốt quy tắc vùng bỏ qua và đối tượng khó nhìn trước khi chấm.
Một frame chỉ được đặt reviewed=true sau khi kiểm tra đầy đủ các đối tượng trong phạm vi.
car gồm van; bus là xe buýt/xe khách; motorcycle là xe máy; truck là xe tải.
Không tự chuyển xe không chắc loại thành bus.

Lô này độc lập với bộ A/B 329 mẫu hiện có, không ghi đè tiến độ gán nhãn cũ.
Template JSON là định dạng staging; chưa được nối vào giao diện gán nhãn hoặc bộ
chấm UA-DETRAC. Cần bước nhập/xuất nhãn detection và hỗ trợ kích thước 848x480.
Nếu dùng lô này chọn tham số/cải tiến, giữ video khác làm tập kiểm tra độc lập.
"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    archive = args.output / f"{batch_name}-labeling.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as handle:
        for path in sorted(args.output.rglob("*")):
            if path.is_file() and path != archive:
                handle.write(path, str(path.relative_to(args.output)))
    print(json.dumps({"output": str(args.output), "samples": len(samples),
                      "archive_MB": round(archive.stat().st_size / 1e6, 2)}, indent=2))


if __name__ == "__main__":
    main()
