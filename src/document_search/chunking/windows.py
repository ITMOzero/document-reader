"""Shared tokenization and window boundaries for both retrieval methods."""

from collections.abc import Iterator, Sequence

from ..models import Document

CHUNK_SIZE = 256
OVERLAP = 32
type Offsets = Sequence[tuple[int, int]]


def tokenized_sections(document: Document, tokenizer) -> Iterator[tuple[str, str, Offsets]]:
    """Yield each section ID, its own text with heading, and local token offsets."""
    parts = [f"{section.title}\n{section.text}".strip() for section in document.sections]
    encoded = tokenizer(
        parts,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    for section, text, offsets in zip(
        document.sections, parts, encoded["offset_mapping"], strict=True
    ):
        if not offsets:
            raise ValueError(f"No tokens for section {section.section_id}")
        yield section.section_id, text, offsets


def token_windows(
    text: str, offsets: Offsets, chunk_size: int, overlap: int
) -> Iterator[tuple[int, int, str]]:
    """Yield half-open token ranges and the corresponding original text."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size")

    for start in range(0, len(offsets), chunk_size - overlap):
        end = min(start + chunk_size, len(offsets))
        yield start, end, text[offsets[start][0] : offsets[end - 1][1]]
        if end == len(offsets):
            break
