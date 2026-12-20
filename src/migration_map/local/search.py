"""Local exact retrieval. Raw messages are never submitted as similarity queries."""

from __future__ import annotations

import random
import secrets
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from ..bundle import digest
from ..contract import MODES, PLATFORMS
from ..encoder import MiniLM
from ..ingest import normalize
from ..storage import load_json, save_json
from ..vectors import fingerprint, text_key
from .corpus import MONTHS, Corpus, check
from .grouping import signature
from .private import masked, original, verify
from .review import read_sheet, write_sheet

METHODS = ("tfidf", "minilm", "hybrid")
# Invented before running retrieval. Never train a partition on the queries.
QUERIES = (
    "Где выгодно поменять деньги",
    "Можно ли снять наличные без карты",
    "Как узнать комиссию за перевод",
    "Где принимают карты для оплаты",
    "Как открыть счёт в банке",
    "Какой курс сегодня",
    "Как перевести деньги за границу",
    "Банкомат не вернул карту",
    "Сколько денег взять на неделю",
    "Как заплатить за аренду",
    "Где можно разменять крупную купюру",
    "Как вернуть ошибочный платёж",
)
SEARCH_COLUMNS = ["Номер", "Запрос", "Результат", "Полезен"]
LEXICAL = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 60000,
    "sublinear_tf": True,
}


def lexical_index(c, *, persist=False):
    """Cache numeric arrays only. Loading the vocabulary must never execute model code."""
    ident = fingerprint([c.meta, LEXICAL])
    folder = c.out / "lexical"
    stamp = folder / "manifest.json"
    file = folder / "matrix.npz"
    if stamp.exists():
        spec = load_json(stamp)
        check(spec["source"] == ident and spec["matrix"] == digest(file))
        matrix = sparse.load_npz(file)
        lex = TfidfVectorizer(
            **LEXICAL, dtype=np.float32, vocabulary=spec["vocabulary"]
        )
        lex.idf_ = np.asarray(spec["idf"], dtype=np.float32)
        check(matrix.shape == (len(c.texts), len(spec["idf"])))
        return lex, matrix
    lex = TfidfVectorizer(**LEXICAL, dtype=np.float32)
    matrix = lex.fit_transform(c.texts)
    if persist:
        folder.mkdir(exist_ok=True)
        sparse.save_npz(file, matrix, compressed=False)
        save_json(
            stamp,
            {
                "source": ident,
                "vocabulary": {w: int(i) for w, i in lex.vocabulary_.items()},
                "idf": lex.idf_.tolist(),
                "matrix": digest(file),
            },
        )
    return lex, matrix


def top(scores, ids, n):
    order = np.lexsort((ids, -scores))
    return ids[order[:n]].tolist()


def rank_fusion(lists, n=5):
    totals = defaultdict(float)
    for result in lists:
        for rank, i in enumerate(result, 1):
            totals[i] += 1 / (60 + rank)
    return sorted(totals, key=lambda i: (-totals[i], i))[:n]


def relevance(pools, responses):
    output = {}
    for method in METHODS:
        counts = [sum(responses[i] for i in q[method]) for q in pools]
        output[method] = {
            "p5": sum(counts) / (len(counts) * 5),
            "empty": counts.count(0) / len(counts),
        }
    return output


class Index:
    def __init__(self, corpus, *, permitted=PLATFORMS, device="cpu"):
        self.c = corpus
        self.permitted = frozenset(permitted)
        self.device = device
        self.allowed = verify(corpus)
        self.location = pd.read_parquet(corpus.out / "locations.parquet").set_index(
            ["batch", "row_id"]
        )
        self.inputs = corpus.inputs()
        self.study = load_json(corpus.out / "questions.json")
        check(self.study["study"] == fingerprint(corpus.meta))
        with np.load(corpus.out / "questions.npz", allow_pickle=False) as data:
            self.questions = data["labels"]
            self.distances = data["distances"]
        check(self.study["version"] == signature(self.questions[corpus.ids]))
        self.version = fingerprint(
            [corpus.meta["source"]["pin"], self.study["version"]]
        )
        self.frames = {
            (p, m): df
            for (p, m), df in corpus.rows.groupby(["platform", "month"])
            if p in permitted
        }
        self.leaves = {
            t["id"]: int(t["id"][1:]) for t in corpus.atlas["topics"] if t["parent"]
        }
        self.leaves["unassigned"] = -1
        self.topics = {k: [v] for k, v in self.leaves.items()}
        for t in corpus.atlas["topics"]:
            if t["parent"]:
                self.topics.setdefault(t["parent"], []).append(self.leaves[t["id"]])
        self.handles = {}
        self.encoder = self.lexical = None

    def filter(self, f):
        key = f["platform"], f["month"]
        check(key in self.frames and f["mode"] in MODES, "Unavailable slice")
        df = self.frames[key]
        df = df[df[f["mode"]]]
        if f["topic"] != "*":
            check(f["topic"] in self.topics)
            df = df[np.isin(self.c.labels[df.idx], self.topics[f["topic"]])]
        q = f.get("question")
        if q is not None:
            check(
                key[0] == "telegram"
                and key[1] in MONTHS
                and f["topic"] == "t03"
                and type(q) is int
                and (q == -1 or str(q) in self.study["terms"])
            )
            df = df[self.questions[df.idx] == q]
        return df

    def _encode(self, query):
        if self.encoder is None:
            spec = self.c.meta["features"]
            cfg = spec["settings"]
            self.encoder = MiniLM(
                self.c.root.parent / "models" / cfg["revision"],
                cfg,
                1,
                spec["files"],
                self.device,
            )
        return self.encoder.encode([query])[0]

    def _tfidf(self, query, source):
        if self.lexical is None:
            self.lexical, self.sparse = lexical_index(self.c)
        return (
            self.sparse[source]
            if source is not None
            else self.lexical.transform([query])
        )

    def rank(self, ids, method, query="", source=None):
        check(method in METHODS and (source is not None or query.strip()))
        ids = np.unique(ids)
        if source is not None:
            check(source in ids)
            ids = ids[ids != source]
        else:
            query = normalize(query)
            check(bool(query.strip()))
        if not len(ids):
            return []
        depth = 50 if method == "hybrid" else 5
        lists = []
        if method != "minilm":
            v = self._tfidf(query, source)
            scores = (self.sparse[ids] @ v.T).toarray().ravel()
            useful = scores > 0
            lists.append(top(scores[useful], ids[useful], depth))
        if method != "tfidf":
            v = self.c.x[source] if source is not None else self._encode(query)
            lists.append(top(self.c.x[ids] @ v, ids, depth))
        return rank_fusion(lists) if method == "hybrid" else lists[0]

    def _issue(self, f, row):
        if len(self.handles) >= 5000:
            self.handles.pop(next(iter(self.handles)))
        token = secrets.token_urlsafe(20)
        self.handles[token] = (fingerprint(f), int(row))
        return token

    def _resolve(self, f, frame, token):
        scope, row = self.handles[token]
        check(scope == fingerprint(f) and row in frame.index)
        return frame.loc[row]

    def browse(
        self, f, *, method="minilm", query="", similar=None, offset=0, copies=None
    ):
        start = perf_counter()
        check(
            type(offset) is int
            and 0 <= offset <= len(self.c.rows)
            and isinstance(query, str)
            and len(query) <= 300
        )
        frame = self.filter(f)
        source = None
        if similar or copies:
            source = int(self._resolve(f, frame, similar or copies).idx)
        freq = frame.idx.value_counts()
        if copies:
            result = frame[frame.idx == source]
        elif similar or query.strip():
            ids = self.rank(freq.index.to_numpy(), method, query, source)
            first = frame.drop_duplicates("idx")
            lookup = dict(zip(first.idx, first.index, strict=True))
            result = frame.loc[[lookup[i] for i in ids]]
        else:
            result = frame.drop_duplicates("idx")
        items = []
        for pos, row in result.iloc[offset : offset + 10].iterrows():
            i = int(row.idx)
            pilot = (
                f["platform"] == "telegram"
                and f["month"] in MONTHS
                and self.c.labels[i] == 3
            )
            k = int(self.questions[i]) if pilot else None
            items.append(
                {
                    "ref": self._issue(f, pos),
                    "preview": masked(self.c.texts[i], self.allowed),
                    "occurrences": int(freq[i]),
                    "cluster": int(self.c.labels[i]),
                    "question": k,
                    "distance": float(self.c.distance[i]),
                    "threshold": self.c.meta["limit"],
                    "qDistance": float(self.distances[i]) if pilot else None,
                    "qThreshold": self.study["threshold"],
                }
            )
        return {
            "items": items,
            "total": len(result),
            "messages": len(frame),
            "unique": len(freq),
            "ms": round(1000 * (perf_counter() - start), 1),
        }

    def reveal(self, f, token):
        row = self._resolve(f, self.filter(f), token)
        path, platform = self.inputs[row.batch]
        info = self.location.loc[(row.batch, int(row.row_id))]
        return original(
            path,
            platform,
            row.batch,
            info.offset,
            self.c.texts[int(row.idx)],
            info.row_hash,
        )

    def propose(self, f, token, scope, target):
        check(scope in ("occurrence", "text", "node") and target in self.leaves)
        row = self._resolve(f, self.filter(f), token)
        idx = int(row.idx)
        old = int(self.c.labels[idx])
        check(self.leaves[target] != old)
        selector = {
            "occurrence": [row.batch, int(row.row_id)],
            "text": text_key(self.c.texts[idx]),
            "node": old,
        }[scope]
        entry = {
            "version": self.version,
            "scope": scope,
            "selector": selector,
            "old": old,
            "target": target,
        }
        file = self.c.out / "proposals" / (fingerprint(entry) + ".json")
        check(self.applicable(entry))
        save_json(file, entry)
        return {"saved": True}

    def applicable(self, entry):
        if entry["version"] != self.version or entry["target"] not in self.leaves:
            return False
        key = entry["selector"]
        match entry["scope"]:
            case "node":
                return key == entry["old"] and key in self.leaves.values()
            case "text":
                return any(
                    self.c.labels[i] == entry["old"] and text_key(t) == key
                    for i, t in enumerate(self.c.texts)
                )
            case "occurrence":
                rows = self.c.rows
                ids = rows[(rows.batch == key[0]) & (rows.row_id == key[1])].idx
                return len(ids) == 1 and self.c.labels[ids.iloc[0]] == entry["old"]
        return False


def search_sheet(index):
    folder = index.c.out / "review"
    stamp = folder / "retrieval.json"
    cfg = {
        "queries": QUERIES,
        "version": index.version,
        "methods": METHODS,
        "seed": 42,
        "depth": 50,
    }
    if stamp.exists():
        check(load_json(stamp)["config"] == fingerprint(cfg))
        return
    rng = random.Random(42)
    rows, pools, timings = [], [], defaultdict(list)
    for n, query in enumerate(QUERIES):
        f = {
            "platform": "telegram",
            "month": MONTHS[n % 2],
            "mode": "mirror" if n % 4 >= 2 else "all",
            "topic": "t03",
        }
        lists = {}
        for method in METHODS:
            result = index.browse(f, query=query, method=method)
            timings[method].append(result["ms"])
            frame = index.filter(f)
            lists[method] = [
                int(index._resolve(f, frame, item["ref"]).idx)
                for item in result["items"]
            ]
        union = sorted(set().union(*lists.values()))
        rng.shuffle(union)
        codes = {}
        for idx in union:
            code = f"S{len(rows) + 1:04}"
            codes[idx] = code
            rows.append(
                [code, query, "'" + masked(index.c.texts[idx], index.allowed), ""]
            )
        pools.append(
            dict(filters=f, **{k: [codes[i] for i in v] for k, v in lists.items()})
        )
    write_sheet(folder / "search.csv", SEARCH_COLUMNS, rows)
    save_json(stamp, {"config": fingerprint(cfg), "pools": pools, "timings": timings})
    print("queries, unique judgments", len(pools), len(rows))
    for k, v in timings.items():
        print(k, "first, warm p50/p95 ms", v[0], np.percentile(v[1:], [50, 95]))


def score_search(folder):
    import csv

    with (folder / "search.csv").open(encoding="utf-8-sig", newline="") as stream:
        expected = {
            r["Номер"]: [r["Запрос"], r["Результат"]]
            for r in csv.DictReader(stream, delimiter=";")
        }
    result = read_sheet(folder / "search-filled.csv", SEARCH_COLUMNS, expected, 3)
    check(all(v in (["1"], ["0"]) for v in result.values()))
    return relevance(
        load_json(folder / "retrieval.json")["pools"],
        {k: int(v[0]) for k, v in result.items()},
    )


if __name__ == "__main__":
    import sys

    out = Path("../map-work/private/next").resolve()
    if sys.argv[1:] == ["cache"]:
        corpus = Corpus(out)
        before, matrix = lexical_index(corpus, persist=True)
        after, loaded = lexical_index(corpus)
        check((matrix != loaded).nnz == 0)
        check(
            np.allclose(
                before.transform(QUERIES).toarray(), after.transform(QUERIES).toarray()
            )
        )
        print("Verified local TF-IDF index", loaded.shape)
    elif sys.argv[1:] == ["score"]:
        print(score_search(out / "review"))
    else:
        search_sheet(Index(Corpus(out)))
