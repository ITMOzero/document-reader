import pytest
from pydantic import ValidationError

from document_search.models import Chunk, Document, Question, SearchResult, Section


def test_document_preserves_hierarchy_and_forward_references():
    document = Document(
        source="git.html",
        sections=[
            Section(section_id="2", title="Основы Git", reference_ids=["2.4"]),
            Section(section_id="2.4", title="Отмена изменений", parent_id="2"),
        ],
    )
    assert Document.model_validate_json(document.model_dump_json()) == document


@pytest.mark.parametrize(
    ("section", "error"),
    [
        (Section(section_id="2", title="Повтор"), "Duplicate section ID"),
        (Section(section_id="3", title="Цикл", parent_id="3"), "Parent must precede"),
        (Section(section_id="3", title="Ссылка", reference_ids=["4"]), "Unknown reference"),
    ],
)
def test_document_rejects_invalid_structure(section, error):
    with pytest.raises(ValidationError, match=error):
        Document(source="git.html", sections=[Section(section_id="2", title="Основы"), section])


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"2.4": 256}, "2.4"),
        ({"2.3": 80, "2.4": 176}, "2.4"),
        ({"2.9": 128, "2.10": 128}, "2.9"),
    ],
)
def test_chunk_keeps_all_sources_and_selects_one_section(counts, expected):
    chunk = Chunk(chunk_id="c1", text="Git", section_tokens=counts)
    assert chunk.section_tokens == counts
    assert chunk.section_id == expected


@pytest.mark.parametrize("counts", [{}, {"2": 0}, {"2": -1}])
def test_chunk_requires_source_tokens(counts):
    with pytest.raises(ValidationError):
        Chunk(chunk_id="c1", text="Git", section_tokens=counts)


def test_question_requires_a_relevant_section():
    with pytest.raises(ValidationError):
        Question(id="q1", type="local", question="Как отменить коммит?", relevant_section_ids=[])


def test_score_must_be_finite():
    with pytest.raises(ValidationError):
        SearchResult(section_id="2", score=float("nan"))
