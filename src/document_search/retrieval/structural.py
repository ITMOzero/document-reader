"""Rank sections using direct evidence and support from distinct child branches."""

from collections import defaultdict

import numpy as np

from ..indexing.index import VectorIndex
from ..models import Document, SearchResult
from .ranking import best_chunk_scores, rank_sections


def aggregate_tree(document: Document, direct: dict[str, float]) -> dict[str, float]:
    """Move a parent halfway toward its second-best child if that improves its score."""
    if direct.keys() != {section.section_id for section in document.sections}:
        raise ValueError("Structural index and document must cover the same sections.")

    scores = {s.section_id: direct[s.section_id] for s in document.sections}
    children: dict[str, list[float]] = defaultdict(list)
    # Document validation guarantees that parents precede their children.
    for section in reversed(document.sections):
        sid = section.section_id
        if len(children[sid]) >= 2:
            second = sorted(children[sid], reverse=True)[1]
            if second > direct[sid]:
                scores[sid] = (direct[sid] + second) / 2
        if section.parent_id is not None:
            children[section.parent_id].append(scores[sid])
    return scores


def search_structural(
    index: VectorIndex, query_vector: np.ndarray, document: Document, *, top_k: int = 5
) -> list[SearchResult]:
    """Aggregate over the entire section tree before selecting the top results."""
    if any(len(chunk.section_tokens) != 1 for chunk in index.chunks):
        raise ValueError("Structural search requires one section per chunk.")
    direct = best_chunk_scores(index, query_vector)
    return rank_sections(aggregate_tree(document, direct), top_k)
