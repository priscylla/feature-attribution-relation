from __future__ import annotations

import pandas as pd
import pytest

from farel.storage import ArtifactStore, read_parquet, write_json, write_parquet
from farel.storage.store import MARKER


def test_get_or_create_writes_once_and_records_marker(store: ArtifactStore):
    calls = []

    def writer(out):
        calls.append(out)
        write_json({"v": 1}, out / "x.json")
        return {"rows": 3}

    ref = store.get_or_create("stage", "art-1", writer, config={"a": 1}, parents=["p-1"])
    assert ref.created and (ref.path / "x.json").is_file()
    marker = store.marker("stage", "art-1")
    assert marker["config"] == {"a": 1}
    assert marker["parents"] == ["p-1"]
    assert marker["summary"] == {"rows": 3}
    assert "numpy" in marker["environment"]["packages"]

    ref2 = store.get_or_create("stage", "art-1", writer)
    assert not ref2.created and len(calls) == 1
    assert store.list_ids("stage") == ["art-1"]


def test_failed_writer_leaves_no_artifact(store: ArtifactStore):
    def failing(out):
        (out / "partial.txt").write_text("half")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        store.get_or_create("stage", "art-x", failing)
    assert not store.path("stage", "art-x").exists()
    assert not store.is_complete("stage", "art-x")
    assert list((store.root / "stage" / ".tmp").iterdir()) == []

    # A later successful attempt (resume) works normally.
    ref = store.get_or_create("stage", "art-x", lambda out: None)
    assert ref.created and (ref.path / MARKER).is_file()


def test_directory_without_marker_is_an_error(store: ArtifactStore):
    store.path("stage", "art-y").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="without marker"):
        store.get_or_create("stage", "art-y", lambda out: None)


def test_invalid_artifact_id(store: ArtifactStore):
    with pytest.raises(ValueError):
        store.path("stage", "../escape")


def test_parquet_roundtrip_and_byte_identical(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": [0.5, None, 2.0], "c": ["x", "y", "z"]})
    write_parquet(df, tmp_path / "1.parquet")
    write_parquet(df, tmp_path / "2.parquet")
    assert (tmp_path / "1.parquet").read_bytes() == (tmp_path / "2.parquet").read_bytes()
    back = read_parquet(tmp_path / "1.parquet")
    pd.testing.assert_frame_equal(back, df, check_dtype=False)


def test_marker_records_file_manifest_and_verify_detects_tampering(store: ArtifactStore):
    from farel.storage import ArtifactIntegrityError

    def writer(out):
        write_json({"v": 1}, out / "a.json")
        (out / "sub").mkdir()
        (out / "sub" / "b.txt").write_text("hello")

    ref = store.get_or_create("stage", "art-i", writer)
    files = store.marker("stage", "art-i")["files"]
    assert set(files) == {"a.json", "sub/b.txt"}
    assert len(files["sub/b.txt"]["sha256"]) == 64
    assert store.verify("stage", "art-i") == []

    # same-size corruption: only the full (hash) check detects it
    (ref.path / "sub" / "b.txt").write_text("jello")
    assert store.check("stage", "art-i") == []
    assert store.verify("stage", "art-i") == ["hash mismatch: sub/b.txt"]

    # size change and extra file are detected cheaply, and reuse refuses the artifact
    (ref.path / "sub" / "b.txt").write_text("hello!!")
    (ref.path / "extra.txt").write_text("x")
    problems = store.check("stage", "art-i")
    assert problems == ["unexpected file: extra.txt", "size mismatch: sub/b.txt"]
    with pytest.raises(ArtifactIntegrityError):
        store.get_or_create("stage", "art-i", writer)

    (ref.path / "a.json").unlink()
    assert "missing file: a.json" in store.verify("stage", "art-i")


def test_reuse_check_can_be_disabled(tmp_path):
    lax = ArtifactStore(tmp_path / "s", check_on_reuse=False)
    ref = lax.get_or_create("stage", "a", lambda out: (out / "f").write_text("1") and None)
    (ref.path / "f").write_text("12345")
    assert not lax.get_or_create("stage", "a", lambda out: None).created


def test_cli_store_verify(tmp_path, capsys):
    from farel.cli import main

    store = ArtifactStore(tmp_path / "s")
    ref = store.get_or_create("st", "a", lambda out: (out / "f.txt").write_text("abc") and None)
    assert main(["store", "verify", "--store", str(tmp_path / "s")]) == 0
    (ref.path / "f.txt").write_text("abd")
    assert main(["store", "verify", "--store", str(tmp_path / "s")]) == 1
    assert "hash mismatch: f.txt" in capsys.readouterr().out
