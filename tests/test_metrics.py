import pytest

from document_search.evaluation.metrics import evaluate_rankings, score_ranking
from document_search.models import Question


@pytest.mark.parametrize(
    ("rank", "hit", "rr"),
    [(1, 1, 1), (5, 1, 1 / 5), (6, 0, 1 / 6), (10, 0, 0.1), (11, 0, 0)],
)
def test_cutoffs(rank, hit, rr):
    ranked = [str(i) for i in range(1, 12)]
    assert score_ranking(ranked, [str(rank)]) == {"Hit@5": hit, "Recall@5": hit, "RR@10": rr}


def test_recall_counts_distinct_targets_only_in_top_five():
    actual = score_ranking(["x", "b", "b", "a", "y", "c"], ["a", "b", "c"])
    assert actual == {"Hit@5": 1, "Recall@5": 2 / 3, "RR@10": 0.5}


def test_macro_average_weights_questions_equally_including_misses():
    questions = [
        Question(id="q1", type="local", question="A?", relevant_section_ids=["1"]),
        Question(id="q2", type="local", question="B?", relevant_section_ids=["2"]),
        Question(id="q3", type="hierarchical", question="C?", relevant_section_ids=["3", "3.1"]),
    ]
    scores = evaluate_rankings(questions, {"q1": ["1"], "q2": [], "q3": ["x", "3"]})
    assert scores["overall"] == {"Hit@5": 2 / 3, "Recall@5": 0.5, "MRR@10": 0.5}
    assert scores["local"]["Recall@5"] == 0.5
    assert scores["hierarchical"]["Hit@5"] == 1
    assert scores["hierarchical"]["Recall@5"] == 0.5


def test_missing_ranking_cannot_silently_change_the_denominator():
    question = Question(id="q1", type="local", question="A?", relevant_section_ids=["1"])
    with pytest.raises(ValueError, match="question IDs"):
        evaluate_rankings([question], {})
