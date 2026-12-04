"""Shared helpers of the UA-DETRAC overlay: paths, sequence config, XML annotations, ffmpeg/ffprobe, original tools.

Nothing in scripts/detrac edits the original code base. The original tools in scripts/ are reused as they are:
run as a subprocess (``run_original``) or loaded by file path (``load_original``), because an adapter may share
the module name of the tool it wraps (scripts/detrac/detrac_to_mp4.py wraps scripts/detrac_to_mp4.py).

Data layout (``data_dir()`` = backend/data on the host, /data inside the containers)::

    raw/detrac/<SEQ>/imgXXXXX.jpg, raw/detrac/<SEQ>/<SEQ>.xml     step 1
    processed/videos/<SEQ>.mp4                                     step 2
    manifest.detrac.csv (original tool), manifest.detrac.jsonl     step 3
    osm/<SEQ>.geojson, osm/cameras.geojson, osm/cache/             step 4
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent  # backend/scripts/detrac
SCRIPTS_DIR = HERE.parent  # backend/scripts: the original tools
BACKEND_DIR = SCRIPTS_DIR.parent
LOCATIONS_FILE = HERE / "detrac_locations.json"
DATASET_CONFIG = BACKEND_DIR / "config" / "dataset.detrac.yaml"
DEFAULT_FPS = 25.0  # UA-DETRAC: every sequence is recorded at 25 fps, 960x540 (Wen et al., CVIU 2020)
FRAME_RE = re.compile(r"^img(\d{5})\.jpg$")
SEQUENCE_RE = re.compile(r"^MVI_\d{5}$")
FPS_ATTRIBUTES = ("fps", "frame_rate", "framerate", "frameRate")


def data_dir() -> Path:
    """backend/data on the host; the containers set TL_DETRAC_DATA_DIR=/data."""
    return Path(os.environ.get("TL_DETRAC_DATA_DIR") or BACKEND_DIR / "data")


def use_utf8_output() -> None:
    """Road names are Chinese and messages Vietnamese: never crash on a legacy console code page (cp1258...)."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def dod(ok: bool, message: str) -> bool:
    print(f"[DoD {'PASS' if ok else 'FAIL'}] {message}", flush=True)
    return ok


def rel_to_data(path: Path) -> str:
    """Path relative to the data root, POSIX style: valid on the host (backend/data) and in Docker (/data)."""
    return path.resolve().relative_to(data_dir().resolve()).as_posix()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- sequences (detrac_locations.json)
@dataclass(frozen=True)
class Sequence:
    name: str  # MVI_20011
    camera_id: str  # DETRAC-20011
    title: str
    intersection: str
    lat: float
    lng: float
    recorded_at: datetime  # SYNTHETIC: UA-DETRAC publishes no capture time
    osm_nodes: tuple[int, ...] = ()
    aliases: tuple[str, ...] = ()

    @property
    def raw_dir(self) -> Path:
        return data_dir() / "raw" / "detrac" / self.name

    @property
    def xml_path(self) -> Path:
        return self.raw_dir / f"{self.name}.xml"

    @property
    def video_path(self) -> Path:
        return data_dir() / "processed" / "videos" / f"{self.name}.mp4"

    @property
    def geojson_path(self) -> Path:
        return data_dir() / "osm" / f"{self.name}.geojson"

    @property
    def source(self) -> str:
        """Value of events.source for this sequence."""
        return f"ua-detrac/{self.name}"


def load_config(path: Path = LOCATIONS_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_sequences(only: list[str] | None = None, path: Path = LOCATIONS_FILE) -> list[Sequence]:
    cfg = load_config(path)
    out: list[Sequence] = []
    for name, spec in cfg["sequences"].items():
        if not SEQUENCE_RE.match(name):
            raise SystemExit(f"[LỖI] Tên sequence không hợp lệ trong {path.name}: {name!r}")
        if only and name not in only:
            continue
        out.append(
            Sequence(
                name=name,
                camera_id=spec["camera_id"],
                title=spec.get("name", name),
                intersection=spec.get("intersection", ""),
                lat=float(spec["lat"]),
                lng=float(spec["lng"]),
                recorded_at=datetime.fromisoformat(spec["recorded_at"]),
                osm_nodes=tuple(int(n) for n in spec.get("osm_nodes", [])),
                aliases=tuple(str(a) for a in spec.get("aliases", [])),
            )
        )
    if only and (missing := sorted(set(only) - {s.name for s in out})):
        raise SystemExit(f"[LỖI] {', '.join(missing)} không có trong {path.name}")
    return out


def frame_numbers(folder: Path) -> list[int]:
    if not folder.is_dir():
        return []
    return sorted(int(m.group(1)) for p in folder.iterdir() if (m := FRAME_RE.match(p.name)))


# --------------------------------------------------------------------------- XML annotations
@dataclass(frozen=True)
class Box:
    frame: int
    track_id: int
    vehicle_type: str
    speed: float
    truncation: float


@dataclass
class Annotation:
    name: str
    camera_state: str = ""
    weather: str = ""
    fps: float | None = None  # only when the XML declares one (UA-DETRAC does not)
    ignored_regions: int = 0
    density: dict[int, int] = field(default_factory=dict)  # frame -> vehicles in frame
    boxes: list[Box] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return max(self.density, default=0)

    @property
    def vehicles(self) -> int:
        return len({b.track_id for b in self.boxes})


def parse_annotation(path: Path) -> Annotation:
    """UA-DETRAC XML (``<sequence><sequence_attribute/><ignored_region/><frame num density>...``)."""
    root = ET.parse(path).getroot()
    if root.tag != "sequence":
        raise ValueError(f"{path}: thẻ gốc là <{root.tag}>, cần <sequence>")
    seq_attr = root.find("sequence_attribute")
    attrs = {**root.attrib, **(seq_attr.attrib if seq_attr is not None else {})}
    fps = next((float(attrs[k]) for k in FPS_ATTRIBUTES if attrs.get(k)), None)
    ann = Annotation(
        name=root.get("name") or path.stem,
        camera_state=attrs.get("camera_state", ""),
        weather=attrs.get("sence_weather", attrs.get("scene_weather", "")),  # sic: "sence" in UA-DETRAC
        fps=fps,
        ignored_regions=len(root.findall("./ignored_region/box")),
    )
    for frame in root.iterfind("./frame"):
        num = int(frame.get("num", 0))
        targets = frame.findall("./target_list/target")
        ann.density[num] = int(frame.get("density", len(targets)))
        for target in targets:
            attr = target.find("attribute")
            get = attr.get if attr is not None else (lambda _k, d=None: d)
            ann.boxes.append(
                Box(
                    frame=num,
                    track_id=int(target.get("id", 0)),
                    vehicle_type=get("vehicle_type", "others") or "others",
                    speed=float(get("speed", 0) or 0),
                    truncation=float(get("truncation_ratio", 0) or 0),
                )
            )
    return ann


# --------------------------------------------------------------------------- ffmpeg / ffprobe
def find_tool(name: str) -> str | None:
    """ffmpeg / ffprobe from $FFMPEG_DIR, PATH, then the winget folder (PATH of an old shell is not refreshed)."""
    exe = f"{name}.exe" if os.name == "nt" else name
    if custom := os.environ.get("FFMPEG_DIR"):
        candidate = Path(custom) / exe
        if candidate.is_file():
            return str(candidate)
    if found := shutil.which(name):
        return found
    if os.name == "nt" and (local := os.environ.get("LOCALAPPDATA")):
        for candidate in sorted((Path(local) / "Microsoft" / "WinGet" / "Packages").glob(f"*FFmpeg*/*/bin/{exe}")):
            return str(candidate)
    return None


def require_tool(name: str) -> str:
    path = find_tool(name)
    if path is None:
        raise SystemExit(
            f"[LỖI] Không tìm thấy {name}. Cài ffmpeg (Windows: winget install Gyan.FFmpeg.Essentials; "
            f"Ubuntu: apt install ffmpeg; macOS: brew install ffmpeg) hoặc đặt FFMPEG_DIR=<thư mục bin>."
        )
    return path


def ffprobe_video(path: Path, count_frames: bool = True) -> dict:
    """Stream facts of the first video stream; ``count_frames`` decodes every frame (catches broken streams)."""
    cmd = [require_tool("ffprobe"), "-v", "error", "-select_streams", "v:0"]
    if count_frames:
        cmd.append("-count_frames")
    cmd += [
        "-show_entries",
        "stream=codec_name,profile,pix_fmt,color_range,width,height,r_frame_rate,avg_frame_rate,nb_frames,"
        "nb_read_frames,duration"
        ":format=format_name,duration,size",
        "-of", "json", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    info = json.loads(res.stdout or "{}") if res.returncode == 0 else {}
    stream = (info.get("streams") or [{}])[0]
    return {"stream": stream, "format": info.get("format", {}), "stderr": res.stderr.strip(), "returncode": res.returncode}


def ratio(value: str | None) -> float:
    """'25/1' -> 25.0"""
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    num, _, den = value.partition("/")
    return float(num) / float(den or 1)


def jpeg_size(path: Path) -> tuple[int, int]:
    """(width, height) from the JPEG SOF marker, stdlib only."""
    with path.open("rb") as fh:
        if fh.read(2) != b"\xff\xd8":
            raise ValueError(f"{path} không phải JPEG")
        while True:
            marker = fh.read(2)
            if len(marker) < 2 or marker[0] != 0xFF:
                raise ValueError(f"{path}: không đọc được kích thước JPEG")
            kind = marker[1]
            if kind in (0xD8, 0x01) or 0xD0 <= kind <= 0xD7:
                continue
            length = int.from_bytes(fh.read(2), "big")
            if kind in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                segment = fh.read(5)
                return int.from_bytes(segment[3:5], "big"), int.from_bytes(segment[1:3], "big")
            fh.seek(length - 2, os.SEEK_CUR)


# --------------------------------------------------------------------------- original tools (read-only reuse)
def load_original(name: str) -> ModuleType:
    """Import scripts/<name>.py by file path under a private module name (never shadowed by an adapter)."""
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"trafficlens_original_{name}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[LỖI] Không nạp được công cụ gốc {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses in the module resolve their annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def run_original(name: str, *args: str) -> None:
    """Run an original tool unchanged, in UTF-8 mode (its messages are Vietnamese, road names Chinese)."""
    cmd = [sys.executable, "-X", "utf8", "-I", str(SCRIPTS_DIR / f"{name}.py"), *args]
    print("$ " + shlex.join(["python", f"scripts/{name}.py", *args]), flush=True)
    subprocess.run(cmd, check=True)


def seconds(fps: float, frames: int) -> timedelta:
    return timedelta(seconds=frames / fps)
