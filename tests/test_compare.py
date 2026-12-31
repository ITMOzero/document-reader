import sys
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from document_search.cli import BASELINE_INDEX, STRUCTURAL_INDEX, app
from document_search.models import Chunk, Document, Section
from document_search.parsing.prepare import DOCUMENT_PATH

np = pytest.importorskip("numpy")

from document_search.indexing.index import VectorIndex  # noqa: E402


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    document = Document(
        source="example",
        sections=[
            Section(section_id="p", title="Git"),
            Section(section_id="a", parent_id="p", title="Теги"),
            Section(section_id="b", parent_id="p", title="Ветки"),
            Section(section_id="c", title="История"),
        ],
    )
    DOCUMENT_PATH.parent.mkdir(parents=True)
    DOCUMENT_PATH.write_text(document.model_dump_json(), encoding="utf-8")
    flat = Chunk(
        chunk_id="flat",
        text="Git Теги Ветки История",
        section_tokens={"p": 1, "a": 1, "b": 1, "c": 2},
    )
    VectorIndex([flat], np.array([[1, 0]])).save(BASELINE_INDEX)
    chunks = [
        Chunk(chunk_id=s.section_id, text=s.title, section_tokens={s.section_id: 1})
        for s in document.sections
    ]
    VectorIndex(chunks, np.array([[0, 1], [1, 0], [3, 4], [1, 4]])).save(STRUCTURAL_INDEX)
    module = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    module.SentenceTransformer.return_value.encode.return_value = np.array([[1, 0]])
    return module.SentenceTransformer


def test_compare_encodes_once_and_shows_union_of_top_results(comparison):
    result = CliRunner().invoke(app, ["compare", " Git ", "--offline", "--top-k", "1"])
    assert result.exit_code == 0, result.output
    assert comparison.call_count == 1
    assert comparison.call_args.kwargs["local_files_only"]
    encode = comparison.return_value.encode
    encode.assert_called_once()
    assert encode.call_args.args[0] == ["query: Git"]
    assert [line.split() for line in result.stdout.splitlines()] == [
        ["Section", "Baseline", "Structural", "Title"],
        ["c", "#1", "1.0000", "#4", "0.2425", "История"],
        ["a", "-", "#1", "1.0000", "Теги"],
    ]


def test_compare_shows_parent_promotion_and_custom_paths(comparison):
    args = ["compare", "Git", "--show-direct"]
    for option, path in [
        ("--document", DOCUMENT_PATH),
        ("--baseline-index", BASELINE_INDEX),
        ("--structural-index", STRUCTURAL_INDEX),
    ]:
        custom = path.rename(path.name)
        args.extend([option, str(custom)])
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    rows = [line.split() for line in result.stdout.splitlines()]
    assert rows[0] == ["Section", "Baseline", "Direct", "Structural", "Title"]
    assert ["p", "-", "#4", "0.0000", "#3", "0.3000", "Git"] in rows
    assert len(rows) == 5


def test_compare_rejects_mismatched_corpus_before_encoding(comparison):
    wrong = Chunk(chunk_id="wrong", text="Other", section_tokens={"unknown": 1})
    VectorIndex([wrong], np.array([[1, 0]])).save(BASELINE_INDEX)
    result = CliRunner().invoke(app, ["compare", "Git"])
    assert result.exit_code == 1
    assert "Baseline index and document must cover the same sections" in result.stderr
    comparison.assert_not_called()
