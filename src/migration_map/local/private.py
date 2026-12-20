"""Record locators and deliberately conservative local previews."""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import pandas as pd

from ...data_loader import REQUIRED_COLUMNS, _parse_malformed_csv_line
from ..bundle import digest
from ..ingest import normalize
from ..storage import load_json, save_json
from ..vectors import text_key
from .corpus import Corpus, check

WORD = re.compile(r"[а-яё]+")
TOKEN = re.compile(
    r"(?:https?://|www\.)\S+|\S*(?:@|[./\\]\w)\S*|\w+|[?!,.:]+|[^\s]", re.IGNORECASE
)
PERSON = {"Name", "Surn", "Patr", "Orgn", "Trad", "Abbr", "Init", "Geox"}
HIDDEN = "[…]"


@lru_cache(maxsize=1)
def morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=120000)
def common(word):
    if not WORD.fullmatch(word) or not morph().word_is_known(word):
        return False
    return not any(PERSON.intersection(p.tag.grammemes) for p in morph().parse(word))


def masked(text, allowed, limit=520):
    """Preserve only common Russian dictionary words. Never interpolate metadata."""
    clean = unicodedata.normalize("NFKC", text).casefold()
    out = []
    for token in TOKEN.findall(clean):
        if token in allowed or re.fullmatch(r"[?!,.:]+", token):
            out.append(token)
        elif not out or out[-1] != HIDDEN:
            out.append(HIDDEN)
    result = re.sub(r" ([?!,.:])", r"\1", " ".join(out))
    return (result[:limit] + "…" if len(result) > limit else result) or HIDDEN


def _iter_records(stream, platform):
    csv.field_size_limit(2**25)
    if platform == "youtube":
        for line in iter(stream.readline, b""):
            parsed = _parse_malformed_csv_line(line.decode("utf-8"))
            yield [parsed[k] for k in REQUIRED_COLUMNS] if parsed else None
    elif platform == "telegram":
        lines = (line.decode("utf-8") for line in iter(stream.readline, b""))
        yield from csv.reader(lines, strict=True)
    else:
        raise ValueError("Invalid source")


def indexed(path, platform, expected):
    check(digest(path) == expected, "Source checksum changed")
    with path.open("rb") as stream:
        check(
            next(csv.reader([stream.readline().decode("utf-8-sig")]))
            == REQUIRED_COLUMNS
        )
        start = stream.tell()
        for row_id, fields in enumerate(_iter_records(stream, platform), 1):
            yield row_id, start, fields
            start = stream.tell()
    check(digest(path) == expected, "Source changed during indexing")


def original(path, platform, expected, offset, normalized, row_hash):
    # Read the same open handle that passed the checksum test.
    with path.open("rb") as stream:
        check(
            hashlib.file_digest(stream, "sha256").hexdigest() == expected,
            "Source checksum changed",
        )
        stream.seek(int(offset))
        record = next(_iter_records(stream, platform))
        check(
            record
            and len(record) == 4
            and text_key(record[3]) == row_hash
            and normalize(record[3]) == normalized,
            "Record mismatch",
        )
        return record[3]


def author_value(raw):
    return unicodedata.normalize("NFKC", raw).strip().casefold()


def build(c):
    out = c.out
    stamp = out / "privacy-index.json"
    if stamp.exists():
        verify(c)
        return
    groups, locators = set(), []
    for batch, (path, platform) in c.inputs().items():
        subset = c.rows[c.rows.batch == batch]
        needed = dict(zip(subset.row_id, subset.idx, strict=True))
        for row, start, fields in indexed(path, platform, batch):
            if row not in needed:
                continue
            idx = needed.pop(row)
            check(
                fields and len(fields) == 4 and normalize(fields[3]) == c.texts[idx],
                "Bad parsed locator",
            )
            groups.update(WORD.findall(author_value(fields[2])))
            locators.append((batch, row, start, text_key(fields[3])))
        check(not needed)
    pd.DataFrame(
        locators, columns=["batch", "row_id", "offset", "row_hash"]
    ).to_parquet(out / "locations.parquet", compression="zstd", index=False)
    frequency = Counter(w for t in c.texts for w in set(WORD.findall(t)))
    allowed = {
        w for w, n in frequency.items() if n >= 5 and w not in groups and common(w)
    }
    save_json(out / "allowed.json", sorted(allowed))
    files = {
        f: digest(out / f) for f in ("locations.parquet", "allowed.json", "index.json")
    }
    save_json(stamp, {"files": files, "version": 1})
    print("verified parsed locations, common words", len(locators), len(allowed))


def verify(c):
    stamp = load_json(c.out / "privacy-index.json")
    check(
        stamp["version"] == 1
        and all(digest(c.out / f) == h for f, h in stamp["files"].items())
    )
    return set(load_json(c.out / "allowed.json"))


if __name__ == "__main__":
    from pathlib import Path

    build(Corpus(Path("../map-work/private/next").resolve()))
