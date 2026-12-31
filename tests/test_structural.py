import sys
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from document_search.cli import STRUCTURAL_INDEX, app
from document_search.models import Chunk, Document, Section
from document_search.parsing.prepare import DOCUMENT_PATH

np = pytest.importorskip("numpy")

from document_search.indexing.index import VectorIndex  # noqa: E402
from document_search.retrieval.structural import aggregate_tree, search_structural  # noqa: E402


@pytest.fixture
def document():
    return Document(
        source="example",
        sections=[
            Section(section_id="root", title="Git"),
            Section(section_id="a", parent_id="root", title="Теги"),
            Section(section_id="b", parent_id="root", title="Ветки"),
            Section(section_id="other", title="Итог", reference_ids=["a", "b"]),
        ],
    )


@pytest.fixture
def index():
    sections = ["root", "a", "a", "b", "other"]
    chunks = [
        Chunk(chunk_id=str(i), text=sid, section_tokens={sid: 1}) for i, sid in enumerate(sections)
    ]
    return VectorIndex(chunks, np.array([[0, 1], [1, 0], [4, 3], [3, 4], [1, 4]]))


def test_two_distinct_children_can_promote_a_parent_before_cutoff(document, index):
    results = search_structural(index, np.array([1, 0]), document, top_k=3)
    assert [r.section_id for r in results] == ["a", "b", "root"]
    assert [r.score for r in results] == pytest.approx([1.0, 0.6, 0.3])


def test_one_strong_child_and_cross_references_do_not_promote(document):
    direct = {"root": 0.7, "a": 0.9, "b": 0.5, "other": 0.1}
    assert aggregate_tree(document, direct) == direct


def test_nested_promotions_use_final_child_scores(document):
    document = Document(
        source="nested",
        sections=[
            *document.sections,
            Section(section_id="x", parent_id="a", title="X"),
            Section(section_id="y", parent_id="a", title="Y"),
            Section(section_id="z", parent_id="a", title="Z"),
        ],
    )
    direct = {"root": 0, "a": 0.2, "b": 0.8, "other": -1, "x": 1, "y": 0.6, "z": -1}
    scores = aggregate_tree(document, direct)
    assert scores["a"] == pytest.approx(0.4)
    assert scores["root"] == pytest.approx(0.2)
    assert direct["root"] == 0


def test_equal_scores_follow_document_order(document, index):
    results = search_structural(index, np.array([0, 1]), document, top_k=10)
    assert [r.section_id for r in results] == ["root", "other", "b", "a"]
    tied = VectorIndex(index.chunks, np.ones((5, 2)))
    results = search_structural(tied, np.array([1, 0]), document)
    assert [r.section_id for r in results] == ["root", "a", "b", "other"]


def test_rejects_mismatched_or_mixed_sections(document, index):
    with pytest.raises(ValueError, match="same sections"):
        aggregate_tree(document, {"root": 0, "a": 1, "b": 0, "unknown": 0})
    index.chunks[0].section_tokens["a"] = 2
    with pytest.raises(ValueError, match="one section per chunk"):
        search_structural(index, np.array([1, 0]), document)


def test_structural_query_uses_default_index_and_tree(tmp_path, monkeypatch, document, index):
    monkeypatch.chdir(tmp_path)
    DOCUMENT_PATH.parent.mkdir(parents=True)
    DOCUMENT_PATH.write_text(document.model_dump_json(), encoding="utf-8")
    index.save(STRUCTURAL_INDEX)
    module = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    encode = module.SentenceTransformer.return_value.encode
    encode.return_value = np.array([[1, 0]])

    result = CliRunner().invoke(
        app, ["query", "Git", "--method", "structural", "--top-k", "3", "--offline"]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Rank\tScore\tSection\tTitle",
        "1\t1.0000\ta\tТеги",
        "2\t0.6000\tb\tВетки",
        "3\t0.3000\troot\tGit",
    ]
    encode.assert_called_once()
