"""``DomainCommand`` discriminated union, identical to ``src/types/index.ts`` plus additive trace commands."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import Field, TypeAdapter

from .base import ApiModel
from .state import SearchMode, SortMode, RetrievalOptions


class CameraInput(ApiModel):
    name: str = ""
    location: str = ""


class UiPatch(ApiModel):
    manage_tab: str | None = None
    source_filter: str | None = None
    camera_filter: str | None = None
    playlist_tab: str | None = None
    collection: str | None = None
    saved_filter: str | None = None
    guide_section: str | None = None


class SearchPatch(ApiModel):
    """Partial ``SearchState``; ``model_fields_set`` distinguishes "set to null" from "not sent"."""

    options: RetrievalOptions | None = None
    mode: SearchMode | None = None
    query: str | None = None
    camera: str | None = None
    date: str | None = None
    start: str | None = None
    end: str | None = None
    sort: SortMode | None = None
    group: bool | None = None
    image_name: str | None = None
    reference_id: str | None = None
    executed: bool | None = None
    snapshot_ids: list[str] | None = None
    page: int | None = None
    last_searched: str | None = None


class UiUpdate(ApiModel):
    type: Literal["ui.update"]
    patch: UiPatch


class CameraCreate(ApiModel):
    type: Literal["camera.create"]
    input: CameraInput


class CameraUpdate(ApiModel):
    type: Literal["camera.update"]
    id: str
    input: CameraInput


class CameraDelete(ApiModel):
    type: Literal["camera.delete"]
    id: str


class CameraControl(ApiModel):
    type: Literal["camera.control"]
    id: str


class VideoDelete(ApiModel):
    type: Literal["video.delete"]
    id: str


class VideoReselect(ApiModel):
    type: Literal["video.reselect"]
    id: str


class QueueAdd(ApiModel):
    type: Literal["queue.add"]
    camera_id: str
    source_ids: list[str]


class QueueReorder(ApiModel):
    type: Literal["queue.reorder"]
    camera_id: str
    run_id: str
    direction: Literal[-1, 1]


class QueueRemove(ApiModel):
    type: Literal["queue.remove"]
    camera_id: str
    run_id: str


class OfflineProcess(ApiModel):
    type: Literal["offline.process"]
    camera_id: str
    source_id: str


class StreamReset(ApiModel):
    type: Literal["stream.reset"]
    camera_id: str
    run_id: str


class OfflineReprocess(ApiModel):
    type: Literal["offline.reprocess"]
    camera_id: str
    run_id: str


class SearchUpdate(ApiModel):
    type: Literal["search.update"]
    patch: SearchPatch


class SearchExecute(ApiModel):
    type: Literal["search.execute"]
    history: bool = True
    image_b64: str | None = Field(default=None, max_length=14_000_000)


class HistoryDelete(ApiModel):
    type: Literal["history.delete"]
    id: str | None = None


class SavedAdd(ApiModel):
    type: Literal["saved.add"]
    id: str


class SavedRemove(ApiModel):
    type: Literal["saved.remove"]
    id: str


class SavedNote(ApiModel):
    type: Literal["saved.note"]
    id: str
    note: str


class SavedCollections(ApiModel):
    type: Literal["saved.collections"]
    id: str
    collection_ids: list[str]


class CollectionSave(ApiModel):
    type: Literal["collection.save"]
    id: str | None = None
    name: str
    description: str = ""


class CollectionDelete(ApiModel):
    type: Literal["collection.delete"]
    id: str


class TraceStart(ApiModel):
    """Additive: trace the vehicle of a search result across cameras."""

    type: Literal["trace.start"]
    result_id: str


class TraceClear(ApiModel):
    type: Literal["trace.clear"]


DomainCommand = Annotated[
    Union[
        UiUpdate,
        CameraCreate,
        CameraUpdate,
        CameraDelete,
        CameraControl,
        VideoDelete,
        VideoReselect,
        QueueAdd,
        QueueReorder,
        QueueRemove,
        OfflineProcess,
        OfflineReprocess,
        StreamReset,
        SearchUpdate,
        SearchExecute,
        HistoryDelete,
        SavedAdd,
        SavedRemove,
        SavedNote,
        SavedCollections,
        CollectionSave,
        CollectionDelete,
        TraceStart,
        TraceClear,
    ],
    Field(discriminator="type"),
]

command_adapter: TypeAdapter[DomainCommand] = TypeAdapter(DomainCommand)
