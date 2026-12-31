"""Build a section hierarchy from headings in reading order."""

from collections.abc import Iterable
from dataclasses import dataclass

from ..models import Section
from .asciidoc_parser import ParsedSection


@dataclass
class SectionTree:
    """Parent links represent the tree. Cross-references are separate directed links."""

    sections: list[Section]
    anchor_ids: dict[str, str]


def _resolve_reference_ids(
    targets: tuple[str, ...], source_id: str, anchor_ids: dict[str, str]
) -> list[str]:
    """Keep distinct links to other headings in order of first mention."""
    resolved = {}
    for target in targets:
        chapter, _, anchor = target.rpartition("#")
        target_id = anchor_ids.get(anchor)
        if target_id is None or target_id == source_id:
            continue
        if chapter and anchor_ids.get(chapter) != target_id.partition(".")[0]:
            continue
        resolved[target_id] = None
    return list(resolved)


def build_section_tree(headings: Iterable[ParsedSection]) -> SectionTree:
    """Number siblings from one and reject headings with missing ancestors."""
    sections = []
    anchor_ids = {}
    pending_links = []
    path: list[int] = []

    for heading in headings:
        level = heading.level
        if not 1 <= level <= len(path) + 1:
            raise ValueError(f"Invalid heading level {level} for {heading.title!r}")

        # The stack holds the counters along the current path, e.g. [2, 4, 3].
        while len(path) > level:
            path.pop()
        if len(path) == level:
            path[-1] += 1
        else:
            path.append(1)

        section_id = ".".join(map(str, path))
        parent_id = section_id.rpartition(".")[0] or None
        sections.append(
            Section(
                section_id=section_id,
                parent_id=parent_id,
                title=heading.title,
                text=heading.text,
            )
        )

        if heading.anchor is not None:
            if heading.anchor in anchor_ids:
                raise ValueError(f"Duplicate heading anchor: {heading.anchor}")
            anchor_ids[heading.anchor] = section_id
        if heading.reference_targets:
            pending_links.append((sections[-1], heading.reference_targets))

    if not sections:
        raise ValueError("A section tree needs at least one heading")

    # Forward references need the complete anchor map.
    for section, targets in pending_links:
        section.reference_ids = _resolve_reference_ids(targets, section.section_id, anchor_ids)
    return SectionTree(sections, anchor_ids)
