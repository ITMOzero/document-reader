from hashlib import sha256

import pytest
from typer.testing import CliRunner

from document_search import corpus
from document_search.cli import app
from document_search.models import Document
from document_search.parsing.asciidoc_parser import CHAPTERS
from document_search.parsing.prepare import prepare_document

runner = CliRunner()


@pytest.fixture
def sources(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    root.mkdir()
    files = {
        CHAPTERS[0]: "== Введение\nСм. <<merge>>.\n",
        CHAPTERS[1]: "== Ветки\ninclude::merge.asc[]\n",
        "merge.asc": "[[merge]]\n=== Слияние\nПример.\n",
        CHAPTERS[2]: "== Заключение\n",
    }
    entries = []
    for name, text in files.items():
        data = text.encode("utf-8")
        (root / name).write_bytes(data)
        entries.append(f"{sha256(data).hexdigest()}  {name}")
    manifest = tmp_path / "manifest.sha256"
    manifest.write_text("\n".join(entries), encoding="ascii")
    monkeypatch.setattr(corpus, "MANIFEST", manifest)
    return root


def test_prepare_then_validate(sources, tmp_path):
    output = tmp_path / "processed/document.json"
    args = ["prepare", "--source-dir", str(sources), "--output", str(output)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ["validate", str(output)]).exit_code == 0

    data = output.read_bytes()
    assert "Слияние" in data.decode("utf-8")
    doc = Document.model_validate_json(data)
    assert doc.source.endswith(corpus.REVISION)
    assert [s.section_id for s in doc.sections] == ["1", "2", "2.1", "3"]
    assert doc.sections[0].reference_ids == ["2.1"]
    assert doc.sections[2].parent_id == "2"
    assert doc.sections[2].text == "Пример."

    assert runner.invoke(app, args).exit_code == 0
    assert output.read_bytes() == data


def test_modified_source_preserves_previous_output(sources, tmp_path):
    output = tmp_path / "document.json"
    output.write_bytes(b"previous output")
    (sources / CHAPTERS[0]).write_bytes(b"modified")
    result = runner.invoke(app, ["prepare", "--source-dir", str(sources), "--output", str(output)])
    assert result.exit_code == 1
    assert "Checksum mismatch" in result.stderr
    assert output.read_bytes() == b"previous output"


@pytest.mark.skipif(not corpus.RAW_DIR.exists(), reason="Run document-search download first")
def test_progit_json_round_trip(tmp_path):
    output = tmp_path / "document.json"
    document = prepare_document(output=output)
    restored = Document.model_validate_json(output.read_bytes())
    assert restored == document
    assert len(restored.sections) == 92
    assert sum(s.parent_id is not None for s in restored.sections) == 89
    assert sum(len(s.reference_ids) for s in restored.sections) == 14
