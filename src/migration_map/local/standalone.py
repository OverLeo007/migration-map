"""Build the private, file:// edition. Never write the artifact to a repository."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

from ..contract import MODES, validate
from ..encoder import model_files
from ..ingest import normalize
from ..storage import load_json, require_local
from ..vectors import text_key
from .corpus import Corpus, check, check_slices
from .private import indexed, masked
from .search import Index, lexical_index
from .trees import leaf_numbers, validate_export

PROJECT = Path(__file__).resolve().parents[3]
HOME = PROJECT.parent
BLOCK = 1024
WIDTH = 384


def originals(index):
    """Match every occurrence against the pinned file, without exporting locators."""
    corpus = index.c
    result = [None] * len(corpus.rows)
    locations = index.location.to_dict("index")
    for batch, (path, platform) in index.inputs.items():
        # input-state.json is pinned and contains the original absolute paths.
        # A relocated working directory keeps raw/ and the same source hashes.
        path = corpus.root / "raw" / path.name
        subset = corpus.rows[corpus.rows.batch == batch]
        needed = {r.row_id: (r.Index, r.idx) for r in subset.itertuples()}
        for number, start, fields in indexed(path, platform, batch):
            if number not in needed:
                continue
            pos, i = needed.pop(number)
            ref = locations.pop((batch, number))
            check(fields and len(fields) == 4 and start == ref["offset"])
            check(text_key(fields[3]) == ref["row_hash"])
            check(normalize(fields[3]) == corpus.texts[i])
            result[pos] = fields[3]
        check(not needed)
    check(not locations and None not in result)
    return result


class Package:
    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        self.stream.write(text.encode("utf-8"))

    def block(self, name, content, compress=True):
        check(re.fullmatch(r"[a-z0-9-]+", name))
        if compress:
            content = gzip.compress(content, compresslevel=3, mtime=0)
        self.write(f'<script type="application/octet-stream" id="mm-{name}">')
        self.stream.write(base64.b64encode(content))
        self.write("</script>\n")

    def json(self, name, data):
        self.block(
            name,
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode("utf-8"),
        )

    def strings(self, name, data):
        for i in range(0, len(data), BLOCK):
            self.json(f"{name}-{i // BLOCK}", data[i : i + BLOCK])

    def matrix(self, name, rows):
        check(rows.shape[1] == WIDTH and rows.dtype == np.float32)
        for i in range(0, len(rows), BLOCK):
            part = rows[i : i + BLOCK]
            check(np.isfinite(part).all())
            self.block(f"{name}-{i // BLOCK}", part.tobytes(), compress=False)


def write_records(pkg, index):
    c = index.c
    check_slices(c.rows, c.labels, c.atlas)
    check(np.array_equal(c.rows.index, np.arange(len(c.rows))))
    check(len(c.texts) == len(c.x) and c.rows["all"].all())
    validate(c.atlas)
    trees = load_json(c.out / "trees.json")
    for tree in trees:
        tree["title"] = "PCA · " + tree["title"]
    trees.extend(load_json(c.out / "extra-trees.json"))
    for tree in trees:
        validate_export(tree, c.atlas["series"])
        check(tree["source"] == index.version)
        tree["leafNumbers"] = leaf_numbers(tree)
    atlas = {k: c.atlas[k] for k in ("mapVersion", "method", "formatVersion", "series")}
    atlas["topics"] = [
        {k: v for k, v in t.items() if k != "example"} for t in c.atlas["topics"]
    ]
    init = {
        "atlas": atlas,
        "study": index.study,
        "trees": trees,
        "strata": load_json(c.out / "strata.json"),
    }
    check(len(init["trees"]) == 10 and list(MODES) == ["all", "exact", "mirror"])
    frames = {}
    for (platform, month), df in index.frames.items():
        # One word per occurrence, with two repeat flags in the low bits.
        frame = np.array(
            [df.index, df.idx * 4 + df["exact"] * 2 + df["mirror"]], dtype="<u4"
        )
        name = f"{platform}-{month}"
        frames[name] = len(df)
        pkg.block(name, frame.tobytes())
    init["local"] = {
        "version": index.version,
        "frames": frames,
        "block": BLOCK,
        "topics": index.topics,
        "threshold": c.meta["limit"],
        "size": len(c.x),
    }
    pkg.json("init", init)
    for name, vec, dtype in (
        ("labels", c.labels, "<i4"),
        ("questions", index.questions, "<i4"),
        ("distance", c.distance, "<f4"),
        ("qd", index.distances, "<f4"),
    ):
        check(len(vec) == len(c.texts))
        pkg.block(name, np.asarray(vec, dtype=dtype).tobytes())
    pkg.strings("preview", [masked(t, index.allowed) for t in c.texts])
    pkg.strings("raw", originals(index))
    print(
        "Verified messages, distinct texts, slices, trees:",
        len(c.rows),
        len(c.texts),
        len(c.atlas["series"]),
        len(init["trees"]),
        flush=True,
    )


def write_search(pkg, index):
    c = index.c
    lex, csr = lexical_index(c)
    csr = csr.tocsr()
    pkg.json("terms", lex.get_feature_names_out().tolist())
    for name, values, dtype in (
        ("idf", lex.idf_, "<f4"),
        ("ptr", csr.indptr, "<u4"),
        ("col", csr.indices, "<u4"),
        ("tf", csr.data, "<f4"),
    ):
        pkg.block(name, np.asarray(values, dtype=dtype).tobytes())
    spec = c.meta["features"]
    cfg = spec["settings"]
    path = c.root.parent / "models" / cfg["revision"]
    check(model_files(path) == spec["files"])
    config = load_json(path / "config.json")
    check(config["model_type"] == "bert" and config["hidden_act"] == "gelu")
    check(config["hidden_size"] == WIDTH and config["num_attention_heads"] == 12)
    tokenizer = load_json(path / "tokenizer.json")
    check(tokenizer["model"]["type"] == "Unigram")
    pkg.json(
        "tokenizer",
        {
            "vocab": tokenizer["model"]["vocab"],
            "layers": config["num_hidden_layers"],
            "limit": cfg["max_seq_length"],
            "eps": config["layer_norm_eps"],
        },
    )
    with safe_open(path / "model.safetensors", framework="np") as weights:
        parts, offsets, cursor = [], {}, 0
        for key in weights.keys():  # noqa: SIM118 - safe_open is not iterable
            if key == "embeddings.position_ids" or key.startswith("pooler."):
                continue
            arr = weights.get_tensor(key)
            if key == "embeddings.word_embeddings.weight":
                pkg.matrix("words", arr)
                continue
            check(arr.dtype == np.float32 and np.isfinite(arr).all())
            offsets[key] = [cursor, cursor + arr.size]
            parts.append(arr.ravel())
            cursor += arr.size
        pkg.json("weights", offsets)
        data = np.concatenate(parts)
        for k, start in enumerate(range(0, cursor, 1024**2)):
            pkg.block(
                f"layer-{k}", data[start : start + 1024**2].tobytes(), compress=False
            )
    pkg.matrix("vectors", c.x)


def ui(pkg):
    dist = PROJECT / "map-ui/dist"
    (js,) = (dist / "assets").glob("*.js")
    (css,) = (dist / "assets").glob("*.css")
    code = js.read_text(encoding="utf-8")
    style = css.read_text(encoding="utf-8")
    check("</script" not in code.lower() and "</style" not in style.lower())
    check("fetch(" not in code and "import.meta" not in code)
    for font in (dist / "assets").glob("*.woff2"):
        uri = "data:font/woff2;base64," + base64.b64encode(font.read_bytes()).decode()
        style = style.replace("./" + font.name, uri)
    check(
        all(
            url.strip("'\"").startswith("data:")
            for url in re.findall(r"url\((.*?)\)", style)
        )
    )
    pkg.write("""<!DOCTYPE html>
<html lang="ru"><head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; font-src data:; connect-src 'none'; form-action 'none'; base-uri 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Migration Map · Локальная карта обсуждений</title>
""")
    pkg.write(f"<style>{style}</style></head><body>")
    pkg.write('<div id="root"><main>Открываем локальную карту…</main></div>\n')
    return code


def build(work):
    dest = require_local(HOME) / "Migration-Map.html"
    index = Index(Corpus(work.resolve() / "private/next"))
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        path = Path(temp) / dest.name
        with path.open("xb") as file:
            pkg = Package(file)
            code = ui(pkg)
            write_records(pkg, index)
            # Render the interface before the browser finishes reading the weights.
            pkg.write("<script>\n" + code + "\n</script>\n")
            write_search(pkg, index)
            pkg.write('<span hidden id="mm-ready"></span></body></html>\n')
        check(not dest.is_symlink())
        path.replace(dest)
    print("Private local HTML, bytes:", dest.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=HOME / "map-work")
    build(parser.parse_args().work)
