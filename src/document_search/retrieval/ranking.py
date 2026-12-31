"""Common scoring and ranking steps for both retrieval methods."""

import numpy as np

from ..indexing.index import VectorIndex
from ..models import SearchResult


def best_chunk_scores(index: VectorIndex, query_vector: np.ndarray) -> dict[str, float]:
    """Keep the highest cosine score per section in first-appearance order."""
    best: dict[str, float] = {}
    for chunk, score in zip(index.chunks, index.scores(query_vector), strict=True):
        section_id = chunk.section_id
        if section_id not in best or score > best[section_id]:
            best[section_id] = float(score)
    return best


def rank_sections(scores: dict[str, float], top_k: int) -> list[SearchResult]:
    """Select unique sections with stable ordering for equal scores."""
    if top_k < 1:
        raise ValueError("Top-k must be positive")
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)
    return [SearchResult(section_id=sid, score=scores[sid]) for sid in ranked[:top_k]]
