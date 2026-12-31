"""Build the common input document for both retrieval methods."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..corpus import RAW_DIR, REVISION, download_corpus
from ..models import Document
from .asciidoc_parser import parse_sections
from .section_tree import build_section_tree

DOCUMENT_PATH = Path("data/processed/document.json")


def prepare_document(
    source_dir: Path = RAW_DIR, output: Path = DOCUMENT_PATH, *, offline: bool = True
) -> Document:
    """Verify sources, optionally fetch missing files and save a validated UTF-8 document."""
    if output.resolve().is_relative_to(source_dir.resolve()):
        raise ValueError("Choose an output path outside the source directory.")

    download_corpus(source_dir, offline=offline)
    tree = build_section_tree(parse_sections(source_dir))
    document = Document(
        source=f"https://github.com/progit/progit2-ru/tree/{REVISION}",
        sections=tree.sections,
    )

    # Replace the previous file only after the new JSON has been written in full.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "document.json"
        staged.write_text(document.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        staged.replace(output)
    return document
