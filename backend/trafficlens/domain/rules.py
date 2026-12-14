"""Business rules ported from ``src/services/selectors.ts`` and ``mock/service.ts``.

Messages are kept word-for-word so the frontend shows the same Vietnamese text in both modes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol


class RunLike(Protocol):
    id: str
    source_id: str
    mode: str
    status: str
    elapsed: int
    indexed: int
    seq: int


class CameraLike(Protocol):
    runs: Sequence[RunLike]


MSG = {
    "camera_name_required": "Nhập tên camera.",
    "camera_name_invalid": "Tên camera không hợp lệ.",
    "camera_not_empty": "Chỉ xóa camera trống.",
    "camera_not_found": "Không tìm thấy camera.",
    "camera_missing": "Camera không tồn tại.",
    "queue_empty": "Thêm video vào hàng chờ trước.",
    "source_not_ready": "Nguồn video chưa sẵn sàng.",
    "source_has_stream": "Video đã có lượt Streaming. Với lượt hoàn tất, dùng Reset và phát lại.",
    "reorder_waiting_only": "Chỉ sắp xếp video chờ phát.",
    "remove_waiting_only": "Chỉ bỏ video chờ phát.",
    "offline_invalid": "Nguồn video hoặc camera không hợp lệ.",
    "offline_exists": "Video đã có dữ liệu Offline. Muốn AI chạy lại, dùng Xử lý lại trong Dữ liệu lịch sử của camera.",
    "offline_not_found": "Không tìm thấy lượt Offline.",
    "stream_not_found": "Không tìm thấy lượt Streaming.",
    "video_referenced": "Video còn được tham chiếu.",
    "reselect_api": "FastAPI dùng URL video từ server; không cần chọn lại file.",
    "query_required": "Nhập mô tả cần tìm.",
    "image_required": "Chọn ảnh tham chiếu.",
    "time_order": "Giờ bắt đầu phải trước hoặc bằng giờ kết thúc.",
    "collection_name_required": "Nhập tên bộ sưu tập.",
    "collection_exists": "Tên bộ sưu tập đã tồn tại.",
    "upload_empty": "Chọn ít nhất một video MP4.",
    "upload_mp4": "Bản mẫu hỗ trợ video MP4.",
    "upload_unreadable": "Trình duyệt không đọc được video. Hãy chọn MP4 H.264.",
}

RESET_OFFLINE = "Chỉ áp dụng cho lượt Streaming."
RESET_INCOMPLETE = "Chỉ Reset khi đã phát và xử lý AI hoàn tất."
RESET_SAVED = (
    "Đã có kết quả tham chiếu trong Kho cá nhân hoặc Bộ sưu tập. "
    "Không thể Reset; kết quả đã lưu được giữ nguyên."
)
RESET_SOURCE = "Chọn lại file nguồn trước khi Reset và phát lại."

REPROCESS_STREAMING = "Chỉ áp dụng cho lượt Offline. Với Streaming, dùng Reset và phát lại."
REPROCESS_SAVED = (
    "Đã có kết quả tham chiếu trong Kho cá nhân hoặc Bộ sưu tập. "
    "Không thể xử lý lại; kết quả đã lưu được giữ nguyên."
)
REPROCESS_SOURCE = "Chọn lại file nguồn trước khi xử lý lại."


def result_prefix(run_id: str) -> str:
    """Saved-result references and Reset locking depend on this prefix (``r_{runId}_``)."""
    return f"r_{run_id}_"


def ordered(runs: Iterable[RunLike]) -> list[RunLike]:
    return sorted(runs, key=lambda r: r.seq)


def active_run(camera: CameraLike) -> RunLike | None:
    for run in ordered(camera.runs):
        if run.mode != "offline" and run.status in ("playing", "pausing", "paused"):
            return run
    return None


def queue(camera: CameraLike) -> list[RunLike]:
    return [r for r in ordered(camera.runs) if r.status == "waiting" and r.mode != "offline"]


def is_complete(run: RunLike, duration: int | None) -> bool:
    return run.status == "played" and duration is not None and run.indexed >= duration


def reset_reason(
    run: RunLike, duration: int | None, saved_ids: Iterable[str], source_available: bool = True
) -> str:
    if run.mode == "offline":
        return RESET_OFFLINE
    if not is_complete(run, duration):
        return RESET_INCOMPLETE
    prefix = result_prefix(run.id)
    if any(saved_id.startswith(prefix) for saved_id in saved_ids):
        return RESET_SAVED
    if not source_available:
        return RESET_SOURCE
    return ""


def reprocess_reason(run: RunLike, saved_ids: Iterable[str], source_available: bool = True) -> str:
    """Why an Offline run cannot be processed again ("" = allowed). Unlike Reset, a run still
    processing may be restarted: that is how a run stuck while the pipeline was down is recovered."""
    if run.mode != "offline":
        return REPROCESS_STREAMING
    prefix = result_prefix(run.id)
    if any(saved_id.startswith(prefix) for saved_id in saved_ids):
        return REPROCESS_SAVED
    if not source_available:
        return REPROCESS_SOURCE
    return ""


def clamp_stages(
    elapsed: int, kafka: int, spark: int, ai: int, indexed: int
) -> tuple[int, int, int, int]:
    """Enforce ``indexed <= ai <= spark <= kafka <= elapsed`` (later stages never pass earlier ones)."""
    kafka = min(kafka, elapsed)
    spark = min(spark, kafka)
    ai = min(ai, spark)
    indexed = min(indexed, ai)
    return kafka, spark, ai, indexed
