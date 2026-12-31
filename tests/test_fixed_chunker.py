import os
import re

import pytest

from document_search.chunking.fixed_chunker import fixed_chunks
from document_search.models import Document, Section


def word_tokenizer(parts, **kwargs):
    """Treat each non-whitespace sequence as one token for predictable windows."""
    return {"offset_mapping": [[m.span() for m in re.finditer(r"\S+", part)] for part in parts]}


@pytest.fixture
def document():
    return Document(
        source="example",
        sections=[
            Section(section_id="1", title="Git", text="один  два"),
            Section(section_id="1.1", parent_id="1", title="Ветки", text="три четыре пять"),
            Section(section_id="2", title="Итог"),
        ],
    )


def test_windows_cross_sections_and_preserve_source_text(document):
    chunks = fixed_chunks(document, word_tokenizer, chunk_size=4, overlap=2)
    assert [chunk.chunk_id for chunk in chunks] == ["fixed-1", "fixed-2", "fixed-3"]
    assert [chunk.text for chunk in chunks] == [
        "Git\nодин  два\n\nВетки",
        "два\n\nВетки\nтри четыре",
        "три четыре пять\n\nИтог",
    ]
    assert chunks[0].section_tokens == {"1": 3, "1.1": 1}
    assert chunks[1].section_tokens == {"1": 1, "1.1": 3}
    assert [chunk.section_id for chunk in chunks] == ["1", "1.1", "1.1"]


def test_zero_overlap_keeps_short_tail_and_breaks_ties_in_reading_order(document):
    first, last = fixed_chunks(document, word_tokenizer, chunk_size=6, overlap=0)
    assert first.section_tokens == {"1": 3, "1.1": 3}
    assert first.section_id == "1"
    assert last.text == "пять\n\nИтог"
    assert last.section_tokens == {"1.1": 1, "2": 1}


def test_short_document_fits_in_one_window(document):
    (chunk,) = fixed_chunks(document, word_tokenizer)
    assert chunk.section_tokens == {"1": 3, "1.1": 4, "2": 1}


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (3, -1), (3, 3), (3, 4)])
def test_invalid_window_parameters(document, size, overlap):
    with pytest.raises(ValueError):
        fixed_chunks(document, word_tokenizer, chunk_size=size, overlap=overlap)


@pytest.mark.skipif(os.getenv("RUN_E5") != "1", reason="Set RUN_E5=1 to load the E5 tokenizer")
def test_e5_windows_match_flat_token_stream(document):
    from transformers import AutoTokenizer

    from document_search.indexing.embedder import MODEL_NAME, MODEL_REVISION

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    text = "Git\nодин  два\n\nВетки\nтри четыре пять\n\nИтог"
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)[
        "offset_mapping"
    ]
    chunks = fixed_chunks(document, tokenizer, chunk_size=5, overlap=2)
    assert sum(sum(c.section_tokens.values()) for c in chunks) - 2 * (len(chunks) - 1) == len(
        offsets
    )
    for i, chunk in enumerate(chunks):
        window = offsets[i * 3 : i * 3 + 5]
        assert chunk.text == text[window[0][0] : window[-1][1]]
