"""Split each section independently for structure-aware retrieval."""

from ..models import Chunk, Document
from .windows import CHUNK_SIZE, OVERLAP, token_windows, tokenized_sections


def section_chunks(
    document: Document, tokenizer, *, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP
) -> list[Chunk]:
    """Restart windows at every heading, including headings without body text."""
    chunks = []
    for section_id, text, offsets in tokenized_sections(document, tokenizer):
        windows = token_windows(text, offsets, chunk_size, overlap)
        for number, (start, end, passage) in enumerate(windows, 1):
            chunks.append(
                Chunk(
                    chunk_id=f"section-{section_id}-{number}",
                    text=passage,
                    section_tokens={section_id: end - start},
                )
            )
    return chunks
