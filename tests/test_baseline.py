import json
import sys
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from document_search.cli import BASELINE_INDEX, app
from document_search.models import Chunk

np = pytest.importorskip("numpy")

from document_search.indexing.index import VectorIndex  # noqa: E402
from document_search.retrieval.baseline import search_baseline  # noqa: E402


@pytest.fixture
def index():
    chunks = [
        Chunk(chunk_id="a", text="Теги", section_tokens={"2": 1}),
        Chunk(chunk_id="b", text="Ветки", section_tokens={"3": 3, "4": 1}),
        Chunk(chunk_id="c", text="Удаление веток", section_tokens={"3": 2}),
        Chunk(chunk_id="d", text="Создание тегов", section_tokens={"2": 2}),
        Chunk(chunk_id="e", text="История", section_tokens={"1": 1}),
    ]
    return VectorIndex(chunks, np.array([[0, 1], [4, 3], [1, 0], [3, 4], [-1, 0]]))


def test_aggregate_before_cutoff_and_use_best_chunk(index):
    results = search_baseline(index, np.array([1, 0]), top_k=2)
    assert [r.section_id for r in results] == ["3", "2"]
    assert [r.score for r in results] == pytest.approx([1.0, 0.6])


def test_large_top_k_keeps_negative_scores_and_only_assigned_sections(index):
    results = search_baseline(index, np.array([1, 0]), top_k=100)
    assert [r.section_id for r in results] == ["3", "2", "1"]
    assert results[-1].score == pytest.approx(-1)


def test_score_ties_follow_first_appearance(index):
    results = search_baseline(index, np.array([1, 1]))
    assert results[0].score == results[1].score
    assert [r.section_id for r in results] == ["2", "3", "1"]


def test_invalid_top_k(index):
    with pytest.raises(ValueError, match="Top-k"):
        search_baseline(index, np.array([1, 0]), top_k=0)


def test_query_encodes_only_the_question(index, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    index.save(BASELINE_INDEX)
    module = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    encode = module.SentenceTransformer.return_value.encode
    encode.return_value = np.array([[1, 0]])
    runner = CliRunner()
    result = runner.invoke(app, ["query", "  Ветки  ", "--offline"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Rank\tScore\tSection",
        "1\t1.0000\t3",
        "2\t0.6000\t2",
        "3\t-1.0000\t1",
    ]
    assert module.SentenceTransformer.call_args.kwargs["local_files_only"]
    encode.assert_called_once()
    assert encode.call_args.args[0] == ["query: Ветки"]

    sections = [
        {"section_id": str(i), "title": title}
        for i, title in enumerate(["История", "Теги", "Ветки", "Слияние"], 1)
    ]
    document = tmp_path / "source.json"
    document.write_text(json.dumps({"source": "git", "sections": sections}))
    result = runner.invoke(app, ["query", "Git", "--top-k", "1", "--document", str(document)])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ["Rank\tScore\tSection\tTitle", "1\t1.0000\t3\tВетки"]


def test_query_rejects_incomplete_archive(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, embeddings=np.eye(2))
    result = CliRunner().invoke(app, ["query", "Git", "--index", str(path)])
    assert result.exit_code == 1
    assert "Invalid vector index" in result.stderr
