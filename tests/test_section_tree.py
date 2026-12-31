from collections import Counter

import pytest

from document_search.corpus import RAW_DIR, download_corpus
from document_search.models import Document
from document_search.parsing.asciidoc_parser import ParsedSection, parse_sections
from document_search.parsing.section_tree import build_section_tree


def test_numbering_follows_depth_and_restarts_under_each_parent():
    levels = [1, 2, 3, 4, 4, 2, 3, 1, 2]
    tree = build_section_tree(ParsedSection(level, "Title", None, "") for level in levels)
    assert [(s.section_id, s.parent_id) for s in tree.sections] == [
        ("1", None),
        ("1.1", "1"),
        ("1.1.1", "1.1"),
        ("1.1.1.1", "1.1.1"),
        ("1.1.1.2", "1.1.1"),
        ("1.2", "1"),
        ("1.2.1", "1.2"),
        ("2", None),
        ("2.1", "2"),
    ]


def test_forward_reference_preserves_text():
    tree = build_section_tree(
        [
            ParsedSection(1, "Chapter", None, "See <<merge>>.", ("merge",)),
            ParsedSection(2, "Merging", "merge", "Run git merge."),
        ]
    )
    assert tree.anchor_ids == {"merge": "1.1"}
    assert tree.sections[0].reference_ids == ["1.1"]
    assert tree.sections[0].text == "See <<merge>>."
    assert tree.sections[1].text == "Run git merge."


def test_only_unique_links_to_other_headings_in_the_correct_chapter_are_kept():
    targets = ("self", "figure", "other#ch2", "ch2#merge", "ch2#ch2", "merge")
    tree = build_section_tree(
        [
            ParsedSection(1, "First", "self", "", targets),
            ParsedSection(1, "Second", "ch2", ""),
            ParsedSection(2, "Merge", "merge", ""),
        ]
    )
    assert tree.sections[0].reference_ids == ["2.1", "2"]
    assert tree.sections[1].reference_ids == []
    assert tree.sections[2].reference_ids == []


@pytest.mark.parametrize("levels", [[2], [1, 3], [1, 2, 0]])
def test_invalid_levels_are_rejected(levels):
    with pytest.raises(ValueError, match="Invalid heading level"):
        build_section_tree(ParsedSection(level, "Title", None, "") for level in levels)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="at least one heading"):
        build_section_tree([])


def test_duplicate_anchors_are_rejected():
    heading = ParsedSection(1, "Chapter", "duplicate", "")
    with pytest.raises(ValueError, match="Duplicate heading anchor"):
        build_section_tree([heading, heading])


@pytest.mark.skipif(not RAW_DIR.exists(), reason="Run document-search download first")
def test_progit_tree():
    download_corpus(RAW_DIR, offline=True)
    headings = parse_sections()
    tree = build_section_tree(headings)
    document = Document(source="Pro Git", sections=tree.sections)
    assert len(document.sections) == 92
    assert len(tree.anchor_ids) == 44
    assert tree.anchor_ids["r_basic_merging"] == "3.2.2"
    assert tree.anchor_ids["undoing_git_restore"] == "2.4.3"

    # Check every parent against the latest heading one level above it.
    latest = {0: None}
    for heading, section in zip(headings, document.sections, strict=True):
        assert section.parent_id == latest[heading.level - 1]
        latest[heading.level] = section.section_id
    children = Counter(s.parent_id for s in document.sections)
    assert children[None] == 3
    assert children["2.2"] == 10
    assert children["2.4.3"] == 2
    assert sum(len(h.reference_targets) for h in headings) == 39
    assert {s.section_id: s.reference_ids for s in document.sections if s.reference_ids} == {
        "1.2": ["3"],
        "1.3.1": ["3"],
        "1.3.4": ["2.4"],
        "1.3.5": ["2"],
        "2.2.1": ["3", "1.6.3"],
        "2.2.7": ["1"],
        "2.4.2": ["3"],
        "2.5.2": ["3"],
        "2.5.3": ["3"],
        "2.5.4": ["3"],
        "3.1": ["1.3"],
        "3.5": ["2"],
        "3.6.1": ["3.2.2"],
    }
