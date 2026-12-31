import os
from itertools import groupby
from unittest.mock import Mock

import pytest

from document_search.chunking.section_chunker import section_chunks
from document_search.models import Document, Section
from document_search.parsing.prepare import DOCUMENT_PATH


@pytest.fixture
def document():
    return Document(
        source="example",
        sections=[
            Section(section_id="1", title="Git"),
            Section(section_id="1.1", parent_id="1", title="Теги", text="раз  два три четыре"),
            Section(section_id="2", title="Ветки", text="пять"),
        ],
    )


@pytest.fixture
def tokenizer():
    return Mock(
        return_value={
            "offset_mapping": [
                [(0, 3)],
                [(0, 4), (5, 8), (10, 13), (14, 17), (18, 24)],
                [(0, 5), (6, 10)],
            ]
        }
    )


def test_overlap_stops_at_each_heading(document, tokenizer):
    chunks = section_chunks(document, tokenizer, chunk_size=3, overlap=1)
    assert tokenizer.call_args.args[0] == ["Git", "Теги\nраз  два три четыре", "Ветки\nпять"]
    assert [(c.chunk_id, c.text, c.section_tokens) for c in chunks] == [
        ("section-1-1", "Git", {"1": 1}),
        ("section-1.1-1", "Теги\nраз  два", {"1.1": 3}),
        ("section-1.1-2", "два три четыре", {"1.1": 3}),
        ("section-2-1", "Ветки\nпять", {"2": 2}),
    ]


def test_zero_overlap_keeps_each_sections_tail(document, tokenizer):
    chunks = section_chunks(document, tokenizer, chunk_size=4, overlap=0)
    assert [c.text for c in chunks] == ["Git", "Теги\nраз  два три", "четыре", "Ветки\nпять"]


def test_empty_tokenization_identifies_the_section(document, tokenizer):
    tokenizer.return_value["offset_mapping"][1] = []
    with pytest.raises(ValueError, match="No tokens for section 1.1"):
        section_chunks(document, tokenizer)


@pytest.mark.skipif(
    os.getenv("RUN_E5") != "1" or not DOCUMENT_PATH.is_file(),
    reason="Prepare the document and set RUN_E5=1 to check the corpus with E5",
)
def test_e5_preserves_each_sections_token_stream():
    from transformers import AutoTokenizer

    from document_search.indexing.embedder import MODEL_NAME, MODEL_REVISION

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    document = Document.model_validate_json(DOCUMENT_PATH.read_bytes())
    chunks = section_chunks(document, tokenizer)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    groups = groupby(chunks, key=lambda c: c.section_id)
    for section, (sid, group) in zip(document.sections, groups, strict=True):
        assert sid == section.section_id
        text = f"{section.title}\n{section.text}".strip()
        offsets = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        windows = list(group)
        total = sum(c.section_tokens[sid] for c in windows)
        assert total - 32 * (len(windows) - 1) == len(offsets)
        for i, chunk in enumerate(windows):
            spans = offsets[i * 224 : i * 224 + 256]
            assert chunk.section_tokens == {sid: len(spans)}
            assert chunk.text == text[spans[0][0] : spans[-1][1]]
