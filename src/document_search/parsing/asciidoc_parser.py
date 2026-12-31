"""Read the AsciiDoc subset used in the first three chapters of Pro Git."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..corpus import RAW_DIR

CHAPTERS = (
    "ch01-getting-started.asc",
    "ch02-git-basics-chapter.asc",
    "ch03-git-branching.asc",
)
INCLUDE = re.compile(r"include::(.+\.asc)\[\]")
HEADING = re.compile(r"(={2,5})\s+(\S.*)")
ANCHOR = re.compile(r"\[\[([\w-]+)\]\]")
BLOCK_MARKUP = re.compile(
    r"={4,}|\|={3,}|\[(?:source(?:,.*)?|cols=.*|NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]"
)
INDEX_ENTRY = re.compile(r"\(\(\(.*?\)\)\)")
URL = re.compile(r"(https?://[^\s\[]+)\[([^\]]*?)\^?\]")
REFERENCE = re.compile(r"`[^`]*`|<<([\w-]+(?:#[\w-]+)?)(?:,[^<>]*)?>>")


@dataclass(frozen=True)
class ParsedSection:
    """A heading and its own content, before numbering and link resolution."""

    level: int
    title: str
    anchor: str | None
    text: str
    reference_targets: tuple[str, ...] = ()


def _lines(path: Path, root: Path, parents: tuple[Path, ...] = ()) -> Iterator[tuple[str, bool]]:
    """Expand local includes in place and flag literal lines from code listings."""
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Include outside the corpus: {path}")
    if path in parents:
        raise ValueError(f"Circular include: {path}")

    literal = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "----":
            literal = not literal
        elif literal:
            yield line, True
        elif match := INCLUDE.fullmatch(line):
            yield from _lines(path.parent / match[1], root, (*parents, path))
        elif line.startswith("include::"):
            raise ValueError(f"Unsupported include in {path}: {line}")
        else:
            yield line, False
    if literal:
        raise ValueError(f"Unclosed code listing in {path}")


def _clean_line(line: str) -> str:
    """Keep captions, link labels and technical terms. Leave <<references>> intact."""
    if line.startswith(".") and len(line) > 1 and line[1] not in " .":
        line = line[1:]
    line = INDEX_ENTRY.sub("", line)
    line = URL.sub(lambda match: match[2] or match[1], line)
    return line.replace("`", "").rstrip()


def parse_sections(root: Path = RAW_DIR) -> list[ParsedSection]:
    """Return sections in reading order, including headings with no body text."""
    root = root.resolve()
    sections = []
    for chapter in CHAPTERS:
        heading = None
        pending_anchor = None
        body: list[str] = []
        targets: list[str] = []

        for line, literal in _lines(root / chapter, root):
            if literal:
                body.append(line)
                continue
            if match := ANCHOR.fullmatch(line):
                pending_anchor = match[1]
                continue
            if match := HEADING.fullmatch(line):
                if heading is not None:
                    text = "\n".join(body).strip("\n")
                    sections.append(ParsedSection(*heading, text, tuple(targets)))
                heading = (len(match[1]) - 1, match[2].strip(), pending_anchor)
                body.clear()
                targets.clear()
            elif not line.startswith(("image::", "//")) and not BLOCK_MARKUP.fullmatch(line):
                # Inline code matches the first alternative without capturing a target.
                targets.extend(ref[1] for ref in REFERENCE.finditer(line) if ref[1])
                cleaned = _clean_line(line)
                if cleaned or (body and body[-1]):
                    body.append(cleaned)
            # Only an anchor directly above a heading belongs to that heading.
            pending_anchor = None

        if heading is None:
            raise ValueError(f"No headings in {chapter}")
        text = "\n".join(body).strip("\n")
        sections.append(ParsedSection(*heading, text, tuple(targets)))
    return sections
