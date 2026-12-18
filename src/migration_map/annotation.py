"""Generate an unlabelled local review sheet after splitting by normalized text."""

from __future__ import annotations

import csv
import io
import random
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .sample import SPLITS, split_rows
from .storage import atomic, load_json, require_local, save_json
from .vectors import fingerprint, text_key


def lexical(cfg):
    options = cfg["method"]["tfidf"].copy()
    options["ngram_range"] = tuple(options["ngram_range"])
    return TfidfVectorizer(dtype=np.float32, **options)


def review_text(text):
    """Strip obvious contacts and protect spreadsheet cells. Review locally only."""
    redacted = re.sub(
        r"(?i)(?:https?://|www\.)\S+|\S*@\S+|\+?(?:\d[\s()\-]*){6,}|\b\S+\.(?:ru|com|net|me|org)/\S*",
        "[скрыто]",
        text,
    )
    return "'" + redacted[:2000]


def draw_pairs(matrix, amount, seed):
    if amount % 2 or amount < 2:
        raise ValueError("Choose an even number of pairs")
    generator = random.Random(seed)
    order = list(range(matrix.shape[0]))
    generator.shuffle(order)
    selected = {}
    for index in order:
        scores = (matrix @ matrix[index].T).toarray().ravel()
        scores[index] = -1
        other = int(np.argmax(scores))
        if scores[other] > 0:
            selected[tuple(sorted([index, other]))] = "lexical"
        if len(selected) == amount // 2:
            break
    if len(selected) < amount // 2 or len(order) * (len(order) - 1) // 2 < amount:
        raise ValueError("Not enough distinct texts for annotation")
    while len(selected) < amount:
        selected.setdefault(tuple(sorted(generator.sample(order, 2))), "random")
    records = list(selected.items())
    generator.shuffle(records)
    return records


def prepare_pairs(root: Path, sample: dict, config: dict) -> dict:
    root = require_local(root)
    folder = root / "samples" / sample["sample_id"] / "review"
    index = folder / "pairs.json"
    if index.exists():
        return load_json(index)
    cfg = config["annotation"]
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(
        ["Номер", "Часть", "Текст 1", "Текст 2", "Одна подтема (1/0/?)", "Комментарий"]
    )
    pairs = []
    vectorizer = lexical(config)
    for split in SPLITS:
        rows = split_rows(root, sample, split)
        texts = sorted({r["normalized"] for r in rows})
        if split == "train":
            vectorizer.fit([r["normalized"] for r in rows])
        matrix = vectorizer.transform(texts)
        batch = draw_pairs(matrix, cfg["pairs_per_split"], config["random_state"])
        for n, ((left, right), source) in enumerate(batch, 1):
            ident = f"{split}-{n:04}"
            pairs.append(
                {
                    "id": ident,
                    "split": split,
                    "left": text_key(texts[left]),
                    "right": text_key(texts[right]),
                    "sampling": source,
                    "label": None,
                    "label_origin": "unlabelled",
                }
            )
            writer.writerow(
                [
                    ident,
                    split,
                    review_text(texts[left]),
                    review_text(texts[right]),
                    "",
                    "",
                ]
            )
    # Do not overwrite any sheet that might already be under manual review.
    dest = folder / "annotation.csv"
    if not dest.exists():
        atomic(dest, buf.getvalue().encode("utf-8-sig"))
    result = {
        "sample": sample["sample_id"],
        "criteria": cfg,
        "pair_id": fingerprint(pairs),
        "pairs": pairs,
    }
    save_json(index, result)
    return result


def same_topic(left: int, right: int) -> bool:
    return bool(left >= 0 and left == right)


def pair_predictions(pairs, split, texts, labels):
    lookup = {text_key(t): int(a) for t, a in zip(texts, labels, strict=True)}
    return {
        p["id"]: same_topic(lookup[p["left"]], lookup[p["right"]])
        for p in pairs["pairs"]
        if p["split"] == split
    }
