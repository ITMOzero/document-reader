"""Rank sections by the best cosine score among their assigned chunks."""

import numpy as np

from ..indexing.index import VectorIndex
from ..models import SearchResult
from .ranking import best_chunk_scores, rank_sections


def search_baseline(
    index: VectorIndex, query_vector: np.ndarray, *, top_k: int = 5
) -> list[SearchResult]:
    """Return unique sections, breaking score ties by first appearance in the index."""
    return rank_sections(best_chunk_scores(index, query_vector), top_k)
