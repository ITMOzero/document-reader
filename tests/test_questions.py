from collections import Counter
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from document_search.corpus import RAW_DIR
from document_search.models import Question
from document_search.parsing.prepare import prepare_document

DATA = Path(__file__).parents[1] / "data/questions"


def load_questions(split):
    return TypeAdapter(list[Question]).validate_json((DATA / f"{split}.json").read_bytes())


@pytest.mark.parametrize(("split", "count"), [("dev", 3), ("test", 10)])
def test_balance_and_uniqueness(split, count):
    questions = load_questions(split)
    assert Counter(q.type for q in questions) == {
        "local": count,
        "hierarchical": count,
        "cross-reference": count,
    }


def test_no_split_overlap():
    dev = load_questions("dev")
    test = load_questions("test")
    questions = dev + test
    assert len({q.id for q in questions}) == len(questions)
    assert len({" ".join(q.question.casefold().split()) for q in questions}) == len(questions)
    assert {s for q in dev for s in q.relevant_section_ids}.isdisjoint(
        s for q in test for s in q.relevant_section_ids
    )
    sources = [q.source_section_id for q in questions if q.type == "cross-reference"]
    assert len(set(sources)) == len(sources)


@pytest.mark.parametrize(
    ("kind", "targets", "source"),
    [
        ("local", ["1", "2"], None),
        ("local", ["1"], "2"),
        ("cross-reference", ["1"], None),
        ("cross-reference", ["1"], "1"),
        ("hierarchical", ["1", "1"], None),
    ],
)
def test_invalid_labels(kind, targets, source):
    with pytest.raises(ValidationError):
        Question(
            id="invalid",
            type=kind,
            question="Example?",
            relevant_section_ids=targets,
            source_section_id=source,
        )


@pytest.mark.skipif(not RAW_DIR.exists(), reason="Run document-search download first")
def test_labels_match_document(tmp_path):
    document = prepare_document(output=tmp_path / "document.json")
    sections = {s.section_id: s for s in document.sections}
    for question in load_questions("dev") + load_questions("test"):
        targets = set(question.relevant_section_ids)
        assert targets <= sections.keys(), question.id
        if question.type == "hierarchical":
            assert len(targets) > 1, question.id
            assert sum(sections[t].parent_id not in targets for t in targets) == 1, question.id
        elif question.type == "cross-reference":
            source = sections[question.source_section_id]
            for target in targets:
                # Follow the parent chain up to the chapter named in the source link.
                while target and target not in source.reference_ids:
                    target = sections[target].parent_id
                assert target, question.id
