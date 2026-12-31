"""Section retrieval metrics, macro-averaged over questions."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean

from ..models import Question


def score_ranking(ranked_ids: Sequence[str], relevant_ids: Sequence[str]) -> dict[str, float]:
    """Score one ranking of section IDs in descending order of relevance."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("A question needs at least one relevant section")

    retrieved = relevant.intersection(ranked_ids[:5])
    rr = next(
        (1 / rank for rank, sid in enumerate(ranked_ids[:10], 1) if sid in relevant),
        0.0,
    )
    return {
        "Hit@5": float(bool(retrieved)),
        "Recall@5": len(retrieved) / len(relevant),
        "RR@10": rr,
    }


def evaluate_rankings(
    questions: Sequence[Question], rankings: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, float]]:
    """Evaluate one method overall and by type. An empty ranking counts as a miss."""
    ids = {q.id for q in questions}
    if not ids or len(ids) != len(questions):
        raise ValueError("Expected a non-empty dataset with unique question IDs")
    if ids != rankings.keys():
        raise ValueError("Rankings must match the question IDs exactly")

    groups = defaultdict(list)
    for question in questions:
        scores = score_ranking(rankings[question.id], question.relevant_section_ids)
        groups["overall"].append(scores)
        groups[question.type].append(scores)

    return {
        group: {
            "Hit@5": fmean(row["Hit@5"] for row in rows),
            "Recall@5": fmean(row["Recall@5"] for row in rows),
            "MRR@10": fmean(row["RR@10"] for row in rows),
        }
        for group, rows in groups.items()
    }
