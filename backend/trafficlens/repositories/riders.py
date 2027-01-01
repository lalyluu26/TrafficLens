"""Relational per-person predicates. Each slot binds a separate rider on one track."""
from sqlalchemy import delete, or_, select
from sqlalchemy.orm import aliased

from ..core.util import utcnow
from ..db.models import RiderRow, TrackRow
from ..pipeline.riders import VERSION


def summary(attributes):
    if not attributes:
        return {}
    return dict(attribute_version=VERSION, rider_count=attributes.get("count"), rider_status=attributes["status"])


def columns(attributes):
    if not attributes:
        return {}
    return dict(**summary(attributes), rider_count_conf=attributes.get("countConf"),
                rider_evidence={"frames": attributes.get("frames", 0),
                                **{key: attributes[key] for key in ("countEvidence", "countReason") if key in attributes}},
                attributes_updated_at=utcnow())


def replace_people(session, track_id, attributes):
    if attributes is None:
        return
    session.flush()
    session.execute(delete(RiderRow).where(RiderRow.track_id == track_id))
    for slot, p in enumerate(attributes["people"], 1):
        session.add(RiderRow(track_id=track_id, slot=slot, rider_index=p.get("riderIndex"), role=p["role"],
                             shirt_color=p.get("shirtColor"), helmet_status=p["helmetStatus"],
                             helmet_color=p.get("helmetColor"), evidence=p))


def filter_riders(stmt, count, riders):
    if count is not None:
        stmt = stmt.where(TrackRow.rider_status == "unknown" if count == "unknown" else TrackRow.rider_count == int(count))
    if not riders:
        return stmt
    people = [aliased(RiderRow) for _ in riders]
    query = select(1).select_from(people[0]).correlate(TrackRow)
    for i, (p, rule) in enumerate(zip(people, riders, strict=True)):
        if i:
            query = query.join_from(people[0], p, people[0].track_id == p.track_id)
        query = query.where(p.track_id == TrackRow.id, *(p.slot != previous.slot for previous in people[:i]))
        if rule.role:
            query = query.where(p.role == rule.role)
        if rule.rider_index:
            query = query.where(p.rider_index == rule.rider_index)
        if rule.helmet_status:
            query = query.where(p.helmet_status == rule.helmet_status)
        if rule.shirt_color:
            query = query.where(color_predicate(p.shirt_color, rule.shirt_color))
        if rule.helmet_color:
            query = query.where(p.helmet_status == "helmet",
                                color_predicate(p.helmet_color, rule.helmet_color))
    return stmt.where(query.exists())


def color_predicate(column, values):
    known = [value for value in values if value != "unknown"]
    return or_(column.in_(known), column.is_(None)) if "unknown" in values else column.in_(known)
