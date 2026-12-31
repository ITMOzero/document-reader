from hashlib import sha256

import pytest
from typer.testing import CliRunner

from document_search import corpus
from document_search.cli import app


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    section = root / "book" / "section.asc"
    section.parent.mkdir(parents=True)
    section.write_bytes(b"=== Example\n")
    manifest = tmp_path / "example.sha256"
    manifest.write_text(f"{sha256(section.read_bytes()).hexdigest()}  book/section.asc\n")
    monkeypatch.setattr(corpus, "MANIFEST", manifest)
    monkeypatch.setattr(corpus, "BASE_URL", root.as_uri())
    return section


def test_download_preserves_paths_and_reuses_files(tmp_path, source):
    output = tmp_path / "raw"
    assert corpus.download_corpus(output) == 1
    assert (output / "book/section.asc").read_bytes() == source.read_bytes()

    source.unlink()
    assert corpus.download_corpus(output) == 1
    assert corpus.download_corpus(output, offline=True) == 1


def test_changed_local_file_is_preserved(tmp_path, source):
    output = tmp_path / "raw"
    corpus.download_corpus(output)
    local = output / "book/section.asc"
    local.write_bytes(b"local edits")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        corpus.download_corpus(output)
    assert local.read_bytes() == b"local edits"


def test_invalid_download_is_not_saved(tmp_path, source):
    source.write_bytes(b"unexpected response")
    output = tmp_path / "raw"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        corpus.download_corpus(output)
    assert not (output / "book/section.asc").exists()


def test_download_cli_offline_requires_local_copy(tmp_path, source):
    runner = CliRunner()
    args = ["download", "--output-dir", str(tmp_path / "raw")]
    missing = runner.invoke(app, [*args, "--offline"])
    assert missing.exit_code == 1
    assert "Missing" in missing.stderr
    assert runner.invoke(app, args).exit_code == 0
    assert runner.invoke(app, [*args, "--offline"]).exit_code == 0
