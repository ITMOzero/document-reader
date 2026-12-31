from collections import Counter

import pytest

from document_search.corpus import RAW_DIR, download_corpus
from document_search.parsing.asciidoc_parser import CHAPTERS, ParsedSection, parse_sections


@pytest.fixture
def root(tmp_path):
    for number, name in enumerate(CHAPTERS, start=1):
        (tmp_path / name).write_text(f"== Chapter {number}\n", encoding="utf-8")
    return tmp_path


def test_nested_includes_preserve_order_and_heading_boundaries(root):
    (root / CHAPTERS[0]).write_text(
        "[[first]]\n== Первая\nIntro\ninclude::book/part.asc[]\n=== Summary\nEnd\n",
        encoding="utf-8",
    )
    (root / "book").mkdir()
    (root / "book/part.asc").write_text("=== Part\ninclude::child.asc[]")
    (root / "book/child.asc").write_text("[[child]]\n==== Child\nSee <<first>>.")

    assert parse_sections(root) == [
        ParsedSection(1, "Первая", "first", "Intro"),
        ParsedSection(2, "Part", None, ""),
        ParsedSection(3, "Child", "child", "See <<first>>.", ("first",)),
        ParsedSection(2, "Summary", None, "End"),
        ParsedSection(1, "Chapter 2", None, ""),
        ParsedSection(1, "Chapter 3", None, ""),
    ]


def test_extract_reference_targets_only_from_prose(root):
    (root / CHAPTERS[0]).write_text(
        """== Git
See <<merge,merging>> and <<ch02#undo>>.
Ignore `<<literal>>` and show <<merge>> again.
----
<<code>>
----
=== Next
"""
    )
    first, second, *_ = parse_sections(root)
    assert first.reference_targets == ("merge", "ch02#undo", "merge")
    assert second.reference_targets == ()


def test_keep_captions_notes_and_examples_without_treating_them_as_headings(root):
    (root / CHAPTERS[0]).write_text(
        """== Git
[[diagram]]
.Working tree
image::tree.png[Tree]
[NOTE]
====
Run `git status`.(((status)))
====
[source,console]
----
$ git status
=== literal
include::missing.asc[]
  indented
----
=== Next
https://git-scm.com/[Git^]
"""
    )
    first, second, *_ = parse_sections(root)
    assert first.text == (
        "Working tree\nRun git status.\n$ git status\n=== literal\ninclude::missing.asc[]\n  indented"
    )
    assert second == ParsedSection(2, "Next", None, "Git")


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (f"include::{CHAPTERS[0]}[]", "Circular include"),
        ("include::../outside.asc[]", "outside the corpus"),
        ("include::abc.asc[lines=1..3]", "Unsupported include"),
        ("== Git\n----\n$ git status", "Unclosed code listing"),
        ("No heading", "No headings"),
    ],
)
def test_malformed_source_is_rejected(root, content, error):
    (root / CHAPTERS[0]).write_text(content)
    with pytest.raises(ValueError, match=error):
        parse_sections(root)


@pytest.mark.skipif(not RAW_DIR.exists(), reason="Run document-search download first")
def test_pinned_progit_corpus():
    download_corpus(RAW_DIR, offline=True)
    sections = parse_sections()
    assert Counter(s.level for s in sections) == {1: 3, 2: 23, 3: 63, 4: 3}
    assert [s.title for s in sections if s.level == 1] == [
        "Введение",
        "Основы Git",
        "Ветвление в Git",
    ]
    anchors = [s.anchor for s in sections if s.anchor]
    assert len(set(anchors)) == len(anchors) == 44
    assert "r_basic_merging" in anchors
    assert "rpretty_format" not in anchors
    assert "rdivergent_history" not in anchors
    assert any("<<r_basic_merging>>" in s.text for s in sections)
    assert all(s.text and "include::" not in s.text for s in sections)
