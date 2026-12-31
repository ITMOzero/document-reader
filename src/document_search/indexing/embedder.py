"""Use the same multilingual E5 encoder for both retrieval methods."""

from collections.abc import Sequence

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


class E5Embedder:
    def __init__(self, batch_size: int = 16, *, offline: bool = False):
        from sentence_transformers import SentenceTransformer

        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            MODEL_NAME, revision=MODEL_REVISION, device="cpu", local_files_only=offline
        )

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Expected non-empty input texts")
        return self.model.encode(
            [prefix + text.strip() for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "passage: ")

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([query], "query: ")[0]
