from pathlib import Path

import pytest

from src.migration_map.bundle import TARGET, manifest, verify
from src.migration_map.contract import canonical, validate
from src.migration_map.demo import demo_map


def site(tmp_path: Path) -> Path:
    assets = tmp_path / "assets"
    assets.mkdir(parents=True)
    for name in (
        "index-abc.js",
        "index-abc.css",
        "manrope-latin-wght-normal-x.woff2",
        "manrope-cyrillic-wght-normal-y.woff2",
    ):
        (assets / name).write_bytes(b"fixture")
    (tmp_path / "index.html").write_text(
        '<script src="/migration-map/assets/index-abc.js"></script>'
        '<link rel="stylesheet" href="/migration-map/assets/index-abc.css">',
        encoding="utf-8",
    )
    (tmp_path / "map.json").write_bytes(canonical(demo_map("demo-A")))
    (tmp_path / ".nojekyll").touch()
    (tmp_path / "licenses.txt").touch()
    return tmp_path


def test_map_demo_versions_periods_and_abstention():
    a, b = demo_map("demo-A"), demo_map("demo-B")
    for data in (a, b):
        validate(data, public=True)
        assert any(row["total"] == 0 for row in data["series"])
        assert any(row["unassigned"] > 0 for row in data["series"])
        assert {row["platform"] for row in data["series"]} == {"telegram", "youtube"}
    assert a["mapVersion"] != b["mapVersion"] and a["topics"] == b["topics"]
    assert a["series"] == b["series"]


def test_offline_demo_has_only_inline_assets_and_refuses_a_modified_site(tmp_path):
    from src.migration_map.offline import export_html

    dist = tmp_path / "dist"
    root = site(dist / "migration-map")
    (dist / "manifest.json").write_bytes(canonical(manifest(root, "demo-A")))
    out = export_html(dist, tmp_path / "demo.html")
    content = out.read_text(encoding="utf-8")
    assert 'id="offline-map"' in content and '"source":"synthetic"' in content
    assert "default-src 'none'" in content and " src=" not in content
    (root / "assets" / "index-abc.js").write_bytes(b"modified")
    with pytest.raises(ValueError):
        export_html(dist, tmp_path / "demo.html")
    assert out.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda a: a.update(author="actor"),
        lambda a: a["topics"][2].update(group="fictional"),
        lambda a: a["topics"][2].update(example="An unapproved hint"),
        lambda a: a["topics"][2].update(x=float("nan")),
        lambda a: a["series"][0].update(total=0),
        lambda a: a["series"][0]["counts"].update(comment=1),
        lambda a: a["series"].pop(),
        lambda a: a.update(source="local", method="tfidf"),
    ],
)
def test_public_contract_fails_closed(corrupt):
    data = demo_map("demo-A")
    corrupt(data)
    with pytest.raises(ValueError):
        validate(data, public=True)


def test_wrong_target_version_and_changed_file_stop_transfer(tmp_path):
    root = site(tmp_path)
    expected = manifest(root, "demo-A")
    verify(root, expected)
    with pytest.raises(ValueError):
        verify(root, expected, target=TARGET.replace("gh-pages", "main"))
    with pytest.raises(ValueError):
        manifest(root, "demo-B")
    (root / "assets/index-abc.js").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(root, expected)


@pytest.mark.parametrize(
    "name", [".env", "debug.log", "assets/index-abc.js.map", "assets/private.json"]
)
def test_extra_file_stops_transfer(tmp_path, name):
    root = site(tmp_path)
    (root / name).touch()
    with pytest.raises(ValueError):
        manifest(root, "demo-A")


def test_hard_link_stops_transfer(tmp_path):
    root = site(tmp_path)
    target = tmp_path.parent / (tmp_path.name + ".fixture")
    target.hardlink_to(root / "licenses.txt")
    with pytest.raises(ValueError):
        manifest(root, "demo-A")
