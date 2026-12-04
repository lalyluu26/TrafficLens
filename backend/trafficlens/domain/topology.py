"""Dataset manifest: camera catalogue, gazetteer aliases, camera-network topology and video recording times.

Loaded from ``config/dataset.yaml`` (thesis section 2.3.2: directed topology graph with a valid travel-time
window per edge, section 2.5.3: gazetteer mapping place names to camera ids).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from ..core.util import norm, parse_iso

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraSpec:
    id: str
    name: str
    location: str = ""
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    min_seconds: float
    max_seconds: float


@dataclass(frozen=True)
class VideoSpec:
    file: str
    recorded_at: datetime | None
    tags: tuple[str, ...] = ()


@dataclass
class Topology:
    cameras: list[CameraSpec] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    videos: dict[str, VideoSpec] = field(default_factory=dict)
    default_min_seconds: float = 0.0
    default_max_seconds: float = 600.0

    @classmethod
    def load(cls, path: Path, default_min: float, default_max: float) -> "Topology":
        topo = cls(default_min_seconds=default_min, default_max_seconds=default_max)
        if not path.exists():
            logger.warning("Dataset config %s not found: no seeded cameras, all-pairs topology", path)
            return topo
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        topo.cameras = [
            CameraSpec(
                id=str(c["id"]),
                name=str(c.get("name", c["id"])),
                location=str(c.get("location", "")),
                aliases=tuple(str(a) for a in c.get("aliases", [])),
            )
            for c in data.get("cameras", [])
        ]
        for e in data.get("edges", []):
            edge = Edge(
                source=str(e["from"]),
                target=str(e["to"]),
                min_seconds=float(e.get("min_seconds", default_min)),
                max_seconds=float(e.get("max_seconds", default_max)),
            )
            topo.edges.append(edge)
            if e.get("bidirectional", False):
                topo.edges.append(Edge(edge.target, edge.source, edge.min_seconds, edge.max_seconds))
        for v in data.get("videos", []):
            recorded = v.get("recorded_at")
            spec = VideoSpec(
                file=str(v["file"]),
                recorded_at=parse_iso(str(recorded)) if recorded else None,
                tags=tuple(str(t) for t in v.get("tags", [])),
            )
            topo.videos[norm(spec.file)] = spec
        return topo

    def video(self, filename: str) -> VideoSpec | None:
        return self.videos.get(norm(filename))

    def successors(self, camera_id: str, all_cameras: list[str]) -> list[Edge]:
        """Cameras a vehicle leaving ``camera_id`` can reach next (all pairs when no edge is declared)."""
        if not self.edges:
            return [
                Edge(camera_id, other, self.default_min_seconds, self.default_max_seconds)
                for other in all_cameras
                if other != camera_id
            ]
        return [e for e in self.edges if e.source == camera_id]

    def predecessors(self, camera_id: str, all_cameras: list[str]) -> list[Edge]:
        if not self.edges:
            return [
                Edge(other, camera_id, self.default_min_seconds, self.default_max_seconds)
                for other in all_cameras
                if other != camera_id
            ]
        return [e for e in self.edges if e.target == camera_id]

    def aliases(self) -> dict[str, str]:
        """Normalised (no diacritics) alias → camera id."""
        out: dict[str, str] = {}
        for cam in self.cameras:
            for alias in (cam.name, cam.location.split("·")[0], *cam.aliases):
                key = norm(alias)
                if key:
                    out[key] = cam.id
        return out
