"""Split a flat document into overlapping windows of source tokens."""

from collections import Counter

from ..models import Chunk, Document
from .windows import CHUNK_SIZE, OVERLAP, token_windows, tokenized_sections


def fixed_chunks(
    document: Document, tokenizer, *, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP
) -> list[Chunk]:
    """Translate section-local offsets into one continuous token stream."""
    separator = "\n\n"
    parts = []
    offsets = []
    section_ids = []
    position = 0
    for section_id, part, spans in tokenized_sections(document, tokenizer):
        parts.append(part)
        offsets.extend((position + start, position + end) for start, end in spans)
        section_ids.extend([section_id] * len(spans))
        position += len(part) + len(separator)

    windows = token_windows(separator.join(parts), offsets, chunk_size, overlap)
    return [
        Chunk(
            chunk_id=f"fixed-{number}",
            text=text,
            section_tokens=Counter(section_ids[start:end]),
        )
        for number, (start, end, text) in enumerate(windows, 1)
    ]
