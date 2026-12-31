import json
import sys
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from document_search.cli import BASELINE_INDEX, DEV_QUESTIONS, STRUCTURAL_INDEX, app
from document_search.models import Chunk, Document, Section
from document_search.parsing.prepare import DOCUMENT_PATH

np = pytest.importorskip("numpy")

from document_search.indexing.index import VectorIndex  # noqa: E402

QUESTIONS = [
    {"id": "a", "type": "local", "question": "A?", "relevant_section_ids": ["10"]},
    {"id": "b", "type": "hierarchical", "question": "B?", "relevant_section_ids": ["1", "2"]},
    {
        "id": "c",
        "type": "cross-reference",
        "question": "C?",
        "relevant_section_ids": ["11"],
        "source_section_id": "1",
    },
]


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sections = [Section(section_id=str(i), title=f"Title {i}") for i in range(1, 12)]
    sections[0].reference_ids = ["11"]
    sections[1].parent_id = "1"
    document = Document(source="example", sections=sections)
    DOCUMENT_PATH.parent.mkdir(parents=True)
    DOCUMENT_PATH.write_text(document.model_dump_json())
    DEV_QUESTIONS.parent.mkdir(parents=True)
    DEV_QUESTIONS.write_text(json.dumps(QUESTIONS))

    chunks = [
        Chunk(chunk_id=s.section_id, text=s.title, section_tokens={s.section_id: 1})
        for s in sections
    ]
    # For query [1, 0], rank sections 1..11 in the tree and 11..1 in the flat index.
    vectors = np.array([[1, i] for i in range(11)])
    VectorIndex(chunks, vectors).save(STRUCTURAL_INDEX)
    VectorIndex(chunks, vectors[::-1]).save(BASELINE_INDEX)

    module = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    module.SentenceTransformer.return_value.encode.return_value = np.array([[1, 0]])
    return module.SentenceTransformer


def test_default_evaluation_reuses_each_question_vector(model):
    result = CliRunner().invoke(app, ["evaluate", "--offline"])
    assert result.exit_code == 0, result.output
    assert model.call_count == 1
    assert model.call_args.kwargs["local_files_only"]
    calls = model.return_value.encode.call_args_list
    assert [c.args[0] for c in calls] == [["query: A?"], ["query: B?"], ["query: C?"]]
    rows = [line.split() for line in result.stdout.splitlines()[2:]]
    assert len(rows) == 8
    assert ["overall", "baseline", "3", "0.6667", "0.6667", "0.5333"] in rows
    assert ["overall", "structural", "3", "0.3333", "0.3333", "0.3667"] in rows
    assert ["cross-reference", "structural", "1", "0.0000", "0.0000", "0.0000"] in rows


def test_json_report_for_custom_dataset(model, tmp_path):
    questions = tmp_path / "custom.json"
    questions.write_text(json.dumps(QUESTIONS[:1]))
    result = CliRunner().invoke(app, ["evaluate", "--questions", str(questions), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["source"] == "example"
    assert report["questions"] == QUESTIONS[:1]
    assert report["rankings"]["baseline"]["a"] == [str(i) for i in range(11, 1, -1)]
    assert report["rankings"]["structural"]["a"] == [str(i) for i in range(1, 11)]
    assert report["metrics"]["structural"]["local"] == {"Hit@5": 0, "Recall@5": 0, "MRR@10": 0.1}


@pytest.mark.parametrize(
    "questions",
    [
        [],
        [QUESTIONS[0], QUESTIONS[0]],
        [dict(QUESTIONS[0], relevant_section_ids=["missing"])],
        [dict(QUESTIONS[2], source_section_id="missing")],
    ],
)
def test_invalid_questions_fail_before_model_loading(model, questions):
    DEV_QUESTIONS.write_text(json.dumps(questions))
    result = CliRunner().invoke(app, ["evaluate"])
    assert result.exit_code == 1
    assert "Could not evaluate rankings" in result.stderr
    model.assert_not_called()


def test_rejects_reusing_one_archive_for_both_methods(model):
    result = CliRunner().invoke(app, ["evaluate", "--baseline-index", str(STRUCTURAL_INDEX)])
    assert result.exit_code == 1
    assert "separate baseline and structural indexes" in result.stderr
    model.assert_not_called()
