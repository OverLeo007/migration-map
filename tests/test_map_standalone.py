import base64
import gzip
import io
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.migration_map.bundle import digest
from src.migration_map.local.standalone import Package, originals
from src.migration_map.vectors import text_key


def test_private_blocks_escape_script_like_text_and_preserve_floats():
    target = io.BytesIO()
    pkg = Package(target)
    texts = ["</script><script>1</script>", "Привет\n<script>"]
    matrix = np.arange(384 * 1025, dtype=np.float32).reshape(-1, 384)
    pkg.strings("raw", texts)
    pkg.matrix("vectors", matrix)
    with pytest.raises(ValueError):
        pkg.block('bad"id', b"")
    packed = target.getvalue()
    assert packed.count(b"</script>") == 3
    data = [base64.b64decode(b) for b in re.findall(rb">([^<]+)</script>", packed)]
    assert json.loads(gzip.decompress(data[0])) == texts
    assert b"".join(data[1:]) == matrix.tobytes()


def test_originals_preserve_occurrences_and_fail_on_mismatch(tmp_path):
    path = tmp_path / "raw" / "sample.csv"
    path.parent.mkdir()
    header = b"datetime,author,group,comment\n"
    path.write_bytes(header + b"t,a,g,Hello\nt,b,g,HELLO\n")
    batch = digest(path)
    c = SimpleNamespace(
        root=tmp_path,
        texts=["hello"],
        rows=pd.DataFrame({"batch": [batch, batch], "row_id": [2, 1], "idx": [0, 0]}),
    )
    locations = pd.DataFrame(
        {
            "batch": [batch, batch],
            "row_id": [1, 2],
            "offset": [len(header), len(header) + 12],
            "row_hash": [text_key("Hello"), text_key("HELLO")],
        }
    ).set_index(["batch", "row_id"])
    index = SimpleNamespace(c=c, location=locations, inputs={batch: (path, "telegram")})
    assert originals(index) == ["HELLO", "Hello"]
    locations["row_hash"] = "wrong"
    with pytest.raises(ValueError):
        originals(index)
    path.write_bytes(header)
    with pytest.raises(ValueError):
        originals(index)
