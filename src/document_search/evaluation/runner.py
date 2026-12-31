"""Evaluate both retrieval methods on one labeled question set."""

from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from ..indexing.embedder import E5Embedder
from ..indexing.index import VectorIndex
from ..models import Document, Question
from ..retrieval.baseline import search_baseline
from ..retrieval.structural import search_structural
from .metrics import evaluate_rankings


class EvaluationReport(BaseModel):
    source: str
    questions: list[Question]
    rankings: dict[str, dict[str, list[str]]]
    metrics: dict[str, dict[str, dict[str, float]]]


def load_questions(path: Path, document: Document) -> list[Question]:
    """Validate labels before loading the encoder or scoring any queries."""
    questions = TypeAdapter(list[Question]).validate_json(path.read_bytes())
    if not questions or len({q.id for q in questions}) != len(questions):
        raise ValueError("Expected a non-empty dataset with unique question IDs")

    section_ids = {s.section_id for s in document.sections}
    for question in questions:
        labels = set(question.relevant_section_ids)
        if question.source_section_id is not None:
            labels.add(question.source_section_id)
        if unknown := labels - section_ids:
            raise ValueError(f"Unknown sections for {question.id}: {', '.join(sorted(unknown))}")
    return questions


def evaluate_questions(
    questions: list[Question],
    document: Document,
    baseline: VectorIndex,
    structural: VectorIndex,
    encoder: E5Embedder,
) -> EvaluationReport:
    """Encode only the question text and reuse its vector for both top-ten rankings."""
    rankings = {"baseline": {}, "structural": {}}
    for question in questions:
        vector = encoder.encode_query(question.question)
        flat = search_baseline(baseline, vector, top_k=10)
        tree = search_structural(structural, vector, document, top_k=10)
        rankings["baseline"][question.id] = [result.section_id for result in flat]
        rankings["structural"][question.id] = [result.section_id for result in tree]

    return EvaluationReport(
        source=document.source,
        questions=questions,
        rankings=rankings,
        metrics={name: evaluate_rankings(questions, rows) for name, rows in rankings.items()},
    )
