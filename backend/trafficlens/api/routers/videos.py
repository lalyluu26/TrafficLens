from __future__ import annotations

from fastapi import APIRouter, File, Request, UploadFile

from ...services.video_service import IncomingFile
from ..deps import container_of

router = APIRouter(tags=["videos"])


@router.post("/videos", status_code=201)
def upload_videos(request: Request, files: list[UploadFile] = File(default=[])) -> dict[str, list[str]]:
    """Multipart field ``files`` (several MP4). The frontend then refreshes ``GET /state``."""
    incoming = [IncomingFile(f.filename or "video.mp4", f.file, f.content_type or "video/mp4") for f in files]
    ids = container_of(request).videos.upload(incoming)
    return {"ids": ids}
