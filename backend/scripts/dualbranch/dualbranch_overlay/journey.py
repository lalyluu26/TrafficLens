"""Order of the cameras: in a question ("xe buýt ở camera A rồi đến camera B") and in the trace of one vehicle.

* The original parser reads two cameras as "A or B", so vehicles that were seen at A only came back as well.
  :func:`take_route` keeps the order; :class:`RouteSearch` returns the vehicles of A that appear at B afterwards.
* Online linking lets several tracks of B choose the same track of A. They share one global identity and the original
  trace listed all of them, B after B. :func:`one_per_visit` keeps one track per camera visit, along the camera graph.

The links themselves (Re-ID vectors, travel-time windows, thresholds) are those of the installed linker.
"""

from __future__ import annotations

import copy
import functools
import logging
import re
from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from qdrant_client import models
from sqlalchemy import select

from trafficlens.core.util import iso, norm
from trafficlens.db.models import RunRow, TrackRow
from trafficlens.domain.topology import Edge, Topology
from trafficlens.infra.vectors import point_id
from trafficlens.nlq import parser as nlq
from trafficlens.pipeline import linking
from trafficlens.repositories.catalog import CameraRepository
from trafficlens.repositories.library import DocumentRepository
from trafficlens.schemas.state import SearchState, TraceState, TraceStep

logger = logging.getLogger(__name__)
DOCUMENT = "dual_route"  # the journeys behind the results that the UI is showing
MAX_SEEDS = 1000  # tracks of the first camera that are followed, best ones first
WORKERS = 16  # requests to the vector database at the same time; one takes about 50 ms, nearly all of it waiting

# ------------------------------------------------------------------------------------------------------- the question
_THEN = ("rồi", "sau đó", "tiếp theo", "tiếp đó", "kế đó", "trước khi", "then", "->", "→", "=>")
_AFTER = ("sau khi", "trước đó", "after")  # "ở B sau khi qua A": the second camera came first
_TO = ("đến", "tới", "sang", "qua", "về", "vào", "to", "into")
_VERBS = ("đi", "chạy", "di", "chuyển", "quay", "rẽ", "lại")
_AT = ("ở", "tại", "khu", "vực", "phía", "the")
_COORDINATORS = ("và", "hoặc", "hay", "or", "and")


def _typed(token: str) -> str:
    return token.lower().strip(".,;:!?\"'()…“”")


def _is(token: str, words: Iterable[str]) -> bool:
    """Typed with its diacritics or with none: "đến" and "den", but not "đen"."""
    typed = _typed(token)
    return any(typed in (w, norm(w)) for w in words)


def _phrase(tokens: Sequence[str], phrases: Iterable[str]) -> int | None:
    """Index of the first of these phrases in the tokens."""
    typed = [_typed(t) for t in tokens]
    for i in range(len(typed)):
        for phrase in phrases:
            for words in (phrase.split(), norm(phrase).split()):
                if typed[i : i + len(words)] == words:
                    return i
    return None


def name_cameras(text: str, cameras: dict[str, str]) -> str:
    """"camera A" → "CAM-01" when exactly one camera has a name that ends with this letter ("Giao lộ A")."""
    letters: dict[str, list[str]] = {}
    for camera_id, name in cameras.items():
        last = norm(name).split()[-1:]
        if last and re.fullmatch("[a-z]", last[0]):
            letters.setdefault(last[0], []).append(camera_id)

    def replace(match: re.Match[str]) -> str:
        found = letters.get(match.group(1).lower(), [])
        return found[0] if len(found) == 1 else match.group(0)

    return re.sub(r"(?<!\w)cam(?:era)?[ \-_]?([a-z])(?!\w)", replace, text, flags=re.IGNORECASE)


def _order(between: Sequence[str]) -> tuple[int, int]:
    """(1 = then, -1 = the other way round, 0 = no order; first word that belongs to the order)."""
    for phrases, sign in ((_AFTER, -1), (_THEN, 1)):
        start = _phrase(between, phrases)
        if start is not None:
            return sign, start
    end = len(between)
    while end and _is(between[end - 1], _AT):
        end -= 1
    if not end or not _is(between[end - 1], _TO) or any(_is(w, _COORDINATORS) for w in between):
        return 0, 0
    start = end - 1
    while start and _is(between[start - 1], _VERBS):
        start -= 1
    return 1, start


def take_route(text: str, aliases: dict[str, str], cameras: Iterable[str]) -> tuple[list[str], str]:
    """(["CAM-01", "CAM-02"], the text without the cameras and the words of the order); ([], text) without an order."""
    toks, known, mentions = nlq._Tokens.build(text), set(cameras), []

    def mention(match: re.Match[str], camera_id: str) -> None:
        span = toks.span(match.start(), match.end())
        toks.consume(match.start(), match.end())
        mentions.append((span[0], span[-1] + 1, camera_id))

    for match in list(toks.finditer(nlq.CAMERA_RE)):
        camera_id = f"CAM-{int(match.group(1)):02d}"
        if camera_id in known:
            mention(match, camera_id)
    for alias, camera_id in sorted(aliases.items(), key=lambda item: -len(item[0])):
        for match in toks.phrase(alias):
            mention(match, camera_id)
    mentions.sort()
    route, signs = [m[2] for m in mentions[:1]], set()
    gone = {i for start, end, _ in mentions for i in range(start, end)}
    for (_, left, _), (right, _, camera_id) in zip(mentions, mentions[1:]):
        sign, start = _order(toks.original[left:right])
        signs.add(sign)
        gone.update(range(left + start, right))
        if camera_id != route[-1]:
            route.append(camera_id)
    if len(route) < 2 or len(signs) != 1 or 0 in signs:  # "A và B", or a sentence that goes both ways
        return [], text
    rest = " ".join(w for i, w in enumerate(toks.original) if i not in gone)
    return (route if signs == {1} else route[::-1]), rest


# ---------------------------------------------------------------------------------------------------------- the links
def edges_between(topology: Topology, source: str, target: str, cameras: list[str]) -> list[Edge]:
    """The shortest way from one camera to another in the camera graph; empty when there is none."""
    queue, seen = deque([(source, [])]), {source}
    while queue:
        camera, way = queue.popleft()
        for edge in topology.successors(camera, cameras):
            if edge.target == target:
                return [*way, edge]
            if edge.target not in seen:
                seen.add(edge.target)
                queue.append((edge.target, [*way, edge]))
    return []


def vectors_of(index: Any, track_ids: Iterable[str]) -> dict[str, list[float]]:
    """The appearance vectors of many tracks in one request (VectorIndex.vector_of reads one)."""
    ids = list(dict.fromkeys(track_ids))
    if not hasattr(index, "collection"):  # another vector database
        return {i: v for i in ids if (v := index.vector_of(i)) is not None}
    found = {}
    for start in range(0, len(ids), 500):
        points = index.client.retrieve(index.collection, ids=[point_id(i) for i in ids[start : start + 500]], with_vectors=True, with_payload=models.PayloadSelectorInclude(include=["track_id"]))
        found.update({str(p.payload["track_id"]): p.vector for p in points if isinstance(p.vector, list)})
    return found


def _cosine(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b:
        return 0.0
    size = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def pair_score(linker: Any, edge: Edge, before: TrackRow, after: TrackRow, vectors: dict[str, list[float]]) -> float:
    """Link score of two given tracks. 0: not the same class, contradicting plates or outside the travel time."""
    from trafficlens.services.trace_service import signature

    dt = after.first_time.timestamp() - before.last_time.timestamp()
    # looked up in the module: aifix replaces it
    return linking.link_score(_cosine(vectors.get(before.id), vectors.get(after.id)), dt, edge, signature(before), signature(after), linker.weights)


def one_per_visit(linker: Any, seed: TrackRow, linked: list[TrackRow], vectors: dict[str, list[float]], cameras: list[str]) -> list[tuple[TrackRow, float]]:
    """The way of the seed through the tracks of its global identity: every step follows an edge of the camera graph, so
    two steps in a row are never at the same camera. The score of a step is that of the link to the step before it."""
    left = {t.id: t for t in linked if t.id != seed.id}

    def best(current: TrackRow, backward: bool) -> tuple[TrackRow, float] | None:
        found = []
        for edge in (linker.topology.predecessors if backward else linker.topology.successors)(current.camera_id, cameras):
            for t in left.values():
                if t.camera_id == (edge.source if backward else edge.target):
                    score = pair_score(linker, edge, t, current, vectors) if backward else pair_score(linker, edge, current, t, vectors)
                    if score > 0:
                        found.append((t, score))
        return max(found, key=lambda item: item[1], default=None)

    steps, own, current = [], 1.0, seed
    while step := best(current, backward=True):
        current, score = left.pop(step[0].id), step[1]
        if steps:
            steps[0] = (steps[0][0], score)
        else:
            own = score
        steps.insert(0, (current, 1.0))
    steps.append((seed, own))
    current = seed
    while step := best(current, backward=False):
        current = left.pop(step[0].id)
        steps.append(step)
    return steps


# ------------------------------------------------------------------------------------------------------------- search
class RouteSearch:
    """Which of these tracks of the first camera appear at the next cameras of the route?"""

    def __init__(self, ctx: Any, linker: Any) -> None:
        self.ctx, self.linker = ctx, linker

    def run(self, session: Any, route: list[str], seeds: list[TrackRow], runs: list[str]) -> tuple[dict[str, list[tuple[str, float]]], list[Edge]]:
        """({seed id: [(track id, link score), …] with the seed first}, the edges that were followed)."""
        cameras = CameraRepository(session).ids()
        ways = [edges_between(self.linker.topology, a, b, cameras) for a, b in zip(route, route[1:])]
        if not all(ways):
            return {}, []
        edges, allowed = [e for way in ways for e in way], set(runs)
        journeys = {t.id: [(t, 1.0)] for t in seeds}
        vectors = vectors_of(self.ctx.vectors, journeys)  # of the seeds: they are what is searched at every camera
        for edge in edges:
            journeys = self._hop(session, edge, journeys, vectors, allowed)
        return {seed: [(t.id, round(score, 4)) for t, score in steps] for seed, steps in journeys.items()}, edges

    def _hop(self, session: Any, edge: Edge, journeys: dict, vectors: dict, allowed: set[str]) -> dict:
        T = TrackRow
        identities = {steps[-1][0].global_id for steps in journeys.values()} - {None}
        linked: dict[str, list[TrackRow]] = {}
        if identities:
            for t in session.scalars(select(T).where(T.camera_id == edge.target, T.global_id.in_(identities), T.run_id.in_(allowed))):
                linked.setdefault(t.global_id, []).append(t)
        vectors = {**vectors_of(self.ctx.vectors, [t.id for group in linked.values() for t in group]), **vectors}
        options, unlinked = [], []  # (linked by the pipeline, score, seed, track)
        for seed, steps in journeys.items():
            current = steps[-1][0]
            own = {**vectors, current.id: vectors.get(seed)}
            scored = [(True, s, seed, t) for t in linked.get(current.global_id, []) if (s := pair_score(self.linker, edge, current, t, own)) > 0]
            options += scored
            if not scored and vectors.get(seed):
                unlinked.append((seed, current, vectors[seed]))
        options += self._search(session, edge, unlinked, allowed)
        out, taken = {}, set()
        for _, score, seed, track in sorted(options, key=lambda o: (o[0], o[1]), reverse=True):
            if seed not in out and track.id not in taken:  # one vehicle at B was one vehicle at A
                out[seed] = [*journeys[seed], (track, score)]
                taken.add(track.id)
        return out

    def _search(self, session: Any, edge: Edge, unlinked: list[tuple[str, TrackRow, list[float]]], allowed: set[str]) -> list[tuple[bool, float, str, TrackRow]]:
        """No link from the pipeline (e.g. B was processed before A): the two tracks must choose each other."""
        from trafficlens.services.trace_service import signature

        if not unlinked:
            return []
        linker = copy.copy(self.linker)
        linker.topology = Topology(edges=[edge])
        cameras, threshold = [edge.source, edge.target], self.ctx.settings.trace_threshold
        # the threads only talk to the vector database; the rows are read here, where the session belongs
        ahead = [(signature(current), vector, cameras, threshold, [current.id]) for _, current, vector in unlinked]
        with ThreadPoolExecutor(WORKERS) as pool:
            chosen = list(pool.map(lambda a: linker.best_successor(*a), ahead))
            ids = {found[0].track_id for found in chosen if found}
            # a track with a link score belongs to another vehicle already
            rows = {t.id: t for t in session.scalars(select(TrackRow).where(TrackRow.id.in_(ids), TrackRow.run_id.in_(allowed), TrackRow.link_score.is_(None)))}
            vectors = vectors_of(self.ctx.vectors, rows)
            behind = [(signature(t), vectors[i], cameras, threshold, [i]) for i, t in rows.items() if i in vectors]
            back = {a[0].track_id: found[0].track_id for a, found in zip(behind, pool.map(lambda a: linker.best_previous(*a), behind)) if found}
        return [(False, found[1], seed, rows[found[0].track_id]) for (seed, current, _), found in zip(unlinked, chosen)
                if found and back.get(found[0].track_id) == current.id]


def _span(seconds: float) -> str:
    seconds = max(0, round(seconds))
    return f"{seconds} giây" if seconds < 120 else f"{seconds // 60} phút {seconds % 60:02d} giây"


def _form(q: SearchState) -> tuple[Any, ...]:
    return q.query, q.camera, q.date, q.start, q.end


def install_search() -> None:
    """After services.install_search: this wraps the hooks that are in place then."""
    from trafficlens.services.search_service import SearchService

    prepare, text_candidates, execute = SearchService.prepare, SearchService._text_candidates, SearchService.execute

    def follow(self, session, q, parsed, searchable, prepared):
        """(track ids, scores, document) of a question with an order of cameras."""
        route, names = parsed._route, CameraRepository(session).names()
        if q.camera not in ("all", route[0]):
            parsed.notes.append(f"Bộ lọc camera {q.camera} không khớp camera đầu tiên trong câu hỏi ({route[0]}).")
            return [], {}, None
        first = parsed.model_copy(update={"filters": parsed.filters.model_copy(update={"cameras": route[:1]})})  # same notes
        seeds, scores = text_candidates(self, session, q, first, searchable, prepared)
        seeds = sorted(self._apply_ui_filters(q, seeds), key=lambda t: -scores.get(t.id, 0.0))
        if len(seeds) > MAX_SEEDS:
            parsed.notes.append(f"Chỉ xét {MAX_SEEDS} trong {len(seeds)} đối tượng ở {names.get(route[0], route[0])}; hãy mô tả cụ thể hơn.")
        journeys, edges = self.route.run(session, route, seeds[:MAX_SEEDS], searchable)
        if not edges:
            parsed.notes.append("Sơ đồ camera không có đường đi theo thứ tự này.")
        else:
            parsed.notes.append(f"{len(journeys)} trong {len(seeds)} đối tượng ở {names.get(route[0], route[0])} nối được sang {names.get(route[-1], route[-1])}. "
                                "Liên kết dựa trên hình dáng và thời gian di chuyển, cần xem ảnh để xác nhận.")
        rows = {t.id: t for t in session.scalars(select(TrackRow).where(TrackRow.id.in_([i for steps in journeys.values() for i, _ in steps])))}
        top = max((scores.get(i, 0.0) for i in journeys), default=0.0)
        ranks, labels = {}, {}
        for seed, steps in journeys.items():
            link = sum(score for _, score in steps[1:]) / (len(steps) - 1)
            ranks[seed] = link * (scores.get(seed, 0.0) / top) if parsed.semantic_text and top > 0 else link
            last = rows[steps[-1][0]]
            labels[seed] = f"đến {names.get(last.camera_id, last.camera_id)} sau {_span((last.first_time - rows[seed].last_time).total_seconds())}"
        return list(journeys), ranks, {"route": route, "journeys": journeys, "labels": labels}

    @functools.wraps(prepare)
    def _prepare(self, image_b64=None):
        prepared = prepare(self, image_b64)
        parsed = prepared.parsed
        if getattr(parsed, "_route", None):  # the slow part, outside the global lock
            with self.ctx.db.session() as session:
                q = SearchState.model_validate(DocumentRepository(session).get("search") or {})
                parsed._journeys = (_form(q), follow(self, session, q, parsed, self._searchable_runs(session), prepared))
        return prepared

    @functools.wraps(text_candidates)
    def _text_candidates(self, session, q, parsed, searchable, prepared=None):
        if not getattr(parsed, "_route", None):
            return text_candidates(self, session, q, parsed, searchable, prepared)
        if parsed._journeys is None or parsed._journeys[0] != _form(q):  # the form changed after prepare()
            parsed._journeys = (_form(q), follow(self, session, q, parsed, searchable, prepared))
        ids, scores, _ = parsed._journeys[1]
        rows = {t.id: t for t in session.scalars(select(TrackRow).where(TrackRow.id.in_(ids)))}
        return [rows[i] for i in ids if i in rows], scores

    @functools.wraps(execute)
    def _execute(self, session, add_history, prepared=None):
        parsed = execute(self, session, add_history, prepared)
        found = getattr(parsed, "_journeys", None)
        DocumentRepository(session).put(DOCUMENT, found[1][2] if found else None)
        return parsed

    SearchService.prepare, SearchService._text_candidates, SearchService.execute = _prepare, _text_candidates, _execute


def install_results() -> None:
    """The card of the vehicle at A says when it reached B."""
    from trafficlens.services.results import ResultMapper

    load = ResultMapper.load

    @functools.wraps(load)
    def _load(self, session, ids, scores):
        results = load(self, session, ids, scores)
        labels = (DocumentRepository(session).get(DOCUMENT) or {}).get("labels", {})
        for result in results:
            if result.id in labels:
                result.title = f"{result.title} · {labels[result.id]}"
        return results

    ResultMapper.load = _load


# -------------------------------------------------------------------------------------------------------------- trace
def install_trace() -> None:
    from trafficlens.services.trace_service import TraceService

    start = TraceService.start

    def steps_of(self, session, seed: str, steps: list[tuple[TrackRow, float]], method: str) -> list[TraceStep]:
        names = CameraRepository(session).names()
        return [TraceStep(result_id=t.id, camera_id=t.camera_id, camera_name=names.get(t.camera_id, t.camera_id), time=iso(t.best_time) or "",
                          offset=t.best_offset_ms // 1000, score=round(score, 3), method="seed" if t.id == seed else method,
                          thumbnail_url=self.ctx.thumbnail_url(t.id) if t.thumbnail_key else None) for t, score in steps]

    def tracks(session, ids: list[str]) -> list[TrackRow]:
        rows = {t.id: t for t in session.scalars(select(TrackRow).where(TrackRow.id.in_(ids))) if session.get(RunRow, t.run_id) is not None}
        return [rows[i] for i in ids if i in rows]

    @functools.wraps(start)
    def _start(self, session, result_id, query=None):
        trace: TraceState = start(self, session, result_id, query)
        asked = (DocumentRepository(session).get(DOCUMENT) or {}).get("journeys", {}).get(result_id)
        found = tracks(session, [i for i, _ in asked]) if asked else []
        if asked and len(found) == len(asked):  # the journey that answers "ở A rồi đến B"
            same = len({t.global_id for t in found}) == 1 and found[0].global_id is not None
            steps = [(t, score) for t, (_, score) in zip(found, asked)]
            trace = trace.model_copy(update={"status": "done", "method": "global_id" if same else "expansion", "steps": steps_of(self, session, result_id, steps, "global_id" if same else "reid"),
                                             "note": "Lộ trình theo thứ tự camera trong câu hỏi."})
        elif trace.method == "global_id":
            linked = tracks(session, [step.result_id for step in trace.steps])
            seed = next(t for t in linked if t.id == result_id)
            steps = one_per_visit(self.linker, seed, linked, vectors_of(self.ctx.vectors, [t.id for t in linked]), CameraRepository(session).ids())
            if len(steps) > 1:
                hidden = len(linked) - len(steps)
                note = trace.note + (f" Mỗi lần xe qua một camera chỉ giữ lượt khớp nhất; đã bỏ {hidden} lượt khác cùng định danh." if hidden else "")
                trace = trace.model_copy(update={"steps": steps_of(self, session, result_id, steps, "global_id"), "note": note})
            else:  # only other tracks of the same camera share the identity: search the neighbouring cameras instead
                expanded = self._expand(session, seed)
                method = "expansion" if len(expanded) > 1 else "none"
                trace = trace.model_copy(update={"status": "done" if len(expanded) > 1 else "empty", "method": method, "note": self._note(method, len(expanded)),
                                                 "steps": [steps_of(self, session, result_id, [(t, score)], how)[0] for t, score, how in expanded]})
        DocumentRepository(session).put("trace", trace.to_json_dict())
        return trace

    TraceService.start = _start


def install() -> None:
    """RouteSearch itself is attached by services.install_container."""
    install_search()
    install_results()
    install_trace()
