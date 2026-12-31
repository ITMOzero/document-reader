"""Exact cosine search over a small, in-memory collection of chunks."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from pydantic import TypeAdapter

from ..models import Chunk, Document
from .embedder import E5Embedder

CHUNKS = TypeAdapter(list[Chunk])


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        matrix = np.asarray(embeddings, dtype=np.float32)
        if not chunks or matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Expected one vector per chunk in a non-empty index")
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Chunk IDs must be unique")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Chunk vectors must be finite and non-zero")
        self.chunks = list(chunks)
        self.embeddings = matrix / norms

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: E5Embedder) -> VectorIndex:
        return cls(chunks, embedder.encode_passages([chunk.text for chunk in chunks]))

    def scores(self, query: np.ndarray) -> np.ndarray:
        """Return one cosine score per chunk in source order for section aggregation."""
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.embeddings.shape[1],):
            raise ValueError("Query dimension does not match the index")
        norm = np.linalg.norm(query)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Query vector must be finite and non-zero")
        return self.embeddings @ (query / norm)

    def save(self, path: Path) -> None:
        """Keep the chunk order and vectors together without pickled Python objects."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "index.npz"
            np.savez(staged, embeddings=self.embeddings, chunks=CHUNKS.dump_json(self.chunks))
            staged.replace(path)

    @classmethod
    def load(cls, path: Path) -> VectorIndex:
        try:
            with np.load(path, allow_pickle=False) as data:
                chunks = CHUNKS.validate_json(data["chunks"].item())
                return cls(chunks, data["embeddings"])
        except (BadZipFile, EOFError, KeyError, TypeError) as error:
            raise ValueError(f"Invalid vector index at {path}") from error


def load_indexes(
    document: Document, baseline_path: Path, structural_path: Path
) -> tuple[VectorIndex, VectorIndex]:
    """Check both indexes against the same source sections before comparing methods."""
    if baseline_path.resolve() == structural_path.resolve():
        raise ValueError("Choose separate baseline and structural indexes.")
    flat = VectorIndex.load(baseline_path)
    tree = VectorIndex.load(structural_path)
    section_ids = {s.section_id for s in document.sections}
    # Short sections can contribute tokens without owning any baseline chunks.
    if {sid for chunk in flat.chunks for sid in chunk.section_tokens} != section_ids:
        raise ValueError("Baseline index and document must cover the same sections.")
    if any(len(chunk.section_tokens) != 1 for chunk in tree.chunks):
        raise ValueError("Structural search requires one section per chunk.")
    if {chunk.section_id for chunk in tree.chunks} != section_ids:
        raise ValueError("Structural index and document must cover the same sections.")
    if flat.embeddings.shape[1] != tree.embeddings.shape[1]:
        raise ValueError("Embedding dimensions must match across indexes.")
    return flat, tree
