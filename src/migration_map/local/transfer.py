"""Version two of the ingestion boundary. The original MVP keys remain untouched."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..contract import PLATFORMS
from ..ingest import normalize, parse_time
from ..vectors import fingerprint
from .corpus import check


@dataclass(frozen=True)
class Layout:
    time: str = "datetime"
    body: str = "comment"
    group: str = "group"
    author: str = "author"
    message_id: str = "message_id"


@dataclass(frozen=True)
class Message:
    platform: str
    scope: str
    moment: datetime
    group: str
    author: str
    body: str
    message_id: str

    @property
    def month(self):
        return self.moment.strftime("%Y-%m")

    @property
    def normalized(self):
        return normalize(self.body)

    @property
    def event(self):
        origin = [self.platform, self.scope, self.group]
        if self.message_id:
            return fingerprint([*origin, "id", self.message_id])
        return fingerprint(
            [*origin, "fields", self.moment.isoformat(), self.author, self.body]
        )


def adapt(record, platform, scope, layout=Layout()):
    check(
        platform in PLATFORMS and scope and record[layout.group].strip(),
        "Define platform, scope and group",
    )
    return Message(
        platform,
        scope,
        parse_time(record[layout.time]),
        record[layout.group],
        record[layout.author],
        record[layout.body],
        (record.get(layout.message_id) or "").strip(),
    )


def read_csv(path: Path, platform, scope, layout=Layout()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream, strict=True):
            yield adapt(record, platform, scope, layout)


def combine(deliveries):
    """Deduplicate overlapping snapshots by maximum multiplicity. Distinct independent batches add."""
    seen, signatures, events = {}, {}, {}
    for batch, kind, records in deliveries:
        check(
            batch and kind in ("independent", "snapshot"), "Declare batch and semantics"
        )
        messages = list(records)
        stamp = kind, tuple(messages)
        if batch in seen:
            check(seen[batch] == stamp, "Changed batch")
            continue
        seen[batch] = stamp
        multiplicity = Counter()
        for row_id, m in enumerate(messages, 1):
            if not m.body.strip() or len(m.normalized) < 5:
                continue
            if kind == "independent":
                key = ("independent", batch, row_id)
            else:
                event = m.event
                check(
                    signatures.setdefault(event, m) == m,
                    "Conflicting versions of a message",
                )
                multiplicity[event] += 1
                key = ("snapshot", event, 1 if m.message_id else multiplicity[event])
            events.setdefault(key, (batch, row_id, m))
    return list(events.values())
