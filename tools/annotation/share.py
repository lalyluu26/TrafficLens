"""Create an offline annotator kit without SQLite, exports, model or working files."""
import argparse
import json
import zipfile
from pathlib import Path

from common import DATA, ROOT


def package(folder, dest):
    batch = json.loads((folder/"batch.json").read_bytes())
    files = ["app.py", "storage.py", "labels.py", "common.py", "run.cmd",
             "requirements.txt", "guideline.md", "README.md", "videos.json"]
    with zipfile.ZipFile(dest, "x", allowZip64=True) as archive:
        for name in files:
            archive.write(ROOT/name, name)
        for file in (ROOT/"static").iterdir():
            if file.is_file() and file.suffix in (".js", ".html", ".css"):
                archive.write(file, "static/"+file.name)
        archive.write(folder/"batch.json", "data/batch.json", compress_type=zipfile.ZIP_DEFLATED)
        for v in batch["videos"]:
            for n in range(1,v["frames"]+1):
                file = Path("images")/v["video_id"]/f"img{n:05}.jpg"
                archive.write(folder/file, Path("data")/file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ROOT/"exports/TrafficLens-B.zip")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    package(args.data, args.out)
    print(args.out)
