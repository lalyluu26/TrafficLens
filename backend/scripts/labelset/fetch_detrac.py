"""Download the UA-DETRAC sequences of tools/annotation/videos.json that are missing on this computer.

Source: the Kaggle copy named in tools/annotation/README.md. The archive has 9.9 GB; only the byte ranges of the wanted
sequences are read (about 40-100 MB each). Files go to tools/annotation/work/raw (ignored by git), where the
annotation tool looks first. A sequence that is already complete, there or in backend/data/raw/detrac, is skipped.

    python -X utf8 backend/scripts/labelset/fetch_detrac.py [MVI_20051 ...]
"""

from __future__ import annotations

import io
import re
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "annotation"))
from common import RAW, ROOT, source, videos  # noqa: E402

URL = "https://www.kaggle.com/api/v1/datasets/download/bratjay/ua-detrac-orig"
CHUNK = 8 << 20


class RemoteFile(io.RawIOBase):
    """A file on a web server read through HTTP ranges; keeps the last block it fetched."""

    def __init__(self, url: str) -> None:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            if r.status != 206:
                raise OSError(f"The server does not support partial downloads (HTTP {r.status})")
            self.url, self.size = r.geturl(), int(r.headers["Content-Range"].split("/")[1])
        self.pos, self.start, self.block = 0, 0, b""

    def get(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(request, timeout=60) as r:
                    data = r.read()
                if len(data) == end - start:
                    return data
            except OSError:
                if attempt == 3:
                    raise
            time.sleep(2)
        raise OSError(f"Incomplete download at byte {start}")

    def load(self, start: int, end: int) -> None:
        end = min(end, self.size)
        with ThreadPoolExecutor(4) as pool:
            self.block = b"".join(pool.map(lambda s: self.get(s, min(end, s + CHUNK)), range(start, end, CHUNK)))
        self.start = start

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.start <= self.pos and self.pos + n <= self.start + len(self.block)):
            self.load(self.pos, max(self.pos + n, self.pos + (1 << 16)))
        out = self.block[self.pos - self.start : self.pos - self.start + n]
        self.pos += n
        return out


def wanted(name: str, video: str) -> str | None:
    """The file name of a frame or of the annotation file of ``video``; anything else in the archive is ignored."""
    folder, _, file = name.rpartition("/")
    if folder.endswith(f"/{video}") and re.fullmatch(r"img\d{5}\.jpg", file) or file == f"{video}.xml":
        return file
    return None


def fetch(names: list[str]) -> None:
    remote = RemoteFile(URL)
    remote.load(remote.size - (24 << 20), remote.size)  # the list of 141,039 files at the end of the archive
    archive = zipfile.ZipFile(remote)
    for video in names:
        begin, files = time.perf_counter(), {}
        for info in archive.infolist():
            if file := wanted(info.filename, video):
                files.setdefault(file, info)
        frames = [i for f, i in files.items() if f.endswith(".jpg")]
        if not frames or f"{video}.xml" not in files:
            raise SystemExit(f"{video}: not in the archive")
        target = RAW / video
        target.mkdir(parents=True, exist_ok=True)
        remote.load(min(i.header_offset for i in frames), max(i.header_offset + i.compress_size for i in frames) + 4096)
        for file, info in sorted(files.items(), key=lambda item: item[0].endswith(".xml")):  # read() checks each CRC
            (target / file).write_bytes(archive.read(info))
        print(f"{video}: {len(frames)} frames in {time.perf_counter() - begin:.0f}s", flush=True)


def missing(names: list[str]) -> list[str]:
    out = []
    for name in names:
        try:
            source(RAW, name)
        except FileNotFoundError:
            out.append(name)
    return out


if __name__ == "__main__":
    names = missing(sys.argv[1:] or videos(ROOT / "videos.json"))
    print("missing:", ", ".join(names) or "nothing", flush=True)
    if names:
        fetch(names)
