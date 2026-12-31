"""Rebuild both indexes and evaluate them with a single CPU encoder."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from .chunking.fixed_chunker import fixed_chunks
from .chunking.section_chunker import section_chunks
from .evaluation.runner import EvaluationReport, evaluate_questions, load_questions
from .indexing.embedder import MODEL_NAME, E5Embedder
from .indexing.index import VectorIndex, load_indexes
from .parsing.prepare import prepare_document


def run_experiment(
    source_dir: Path,
    questions: Path,
    output_dir: Path,
    *,
    batch_size: int,
    offline: bool,
    progress: Callable[[str], None],
) -> EvaluationReport:
    """Keep previous outputs until both indexes have been built and evaluated."""
    document_path = Path("processed/document.json")
    flat_path = Path("indexes/baseline.npz")
    tree_path = Path("indexes/structural.npz")
    report_path = Path("processed") / f"results-{questions.stem}.json"
    outputs = (document_path, flat_path, tree_path, report_path)
    for path in outputs:
        target = output_dir / path
        if target.resolve() == questions.resolve() or target.resolve().is_relative_to(
            source_dir.resolve()
        ):
            raise ValueError(f"Experiment output conflicts with input: {target}")
        if target.is_dir():
            raise ValueError(f"Expected a file at {target}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        run = Path(temp)
        progress("Verifying Pro Git sources and preparing the section tree.")
        document = prepare_document(source_dir, run / document_path, offline=offline)
        dataset = load_questions(questions, document)
        progress(f"Prepared {len(document.sections)} sections. Loading {MODEL_NAME} on CPU.")
        encoder = E5Embedder(batch_size=batch_size, offline=offline)
        for path, chunker in ((flat_path, fixed_chunks), (tree_path, section_chunks)):
            chunks = chunker(document, encoder.model.tokenizer)
            progress(f"Encoding {len(chunks)} {path.stem} chunks.")
            VectorIndex.build(chunks, encoder).save(run / path)

        flat, tree = load_indexes(document, run / flat_path, run / tree_path)
        progress(f"Evaluating both methods on {len(dataset)} questions.")
        report = evaluate_questions(dataset, document, flat, tree, encoder)
        (run / report_path).write_text(
            report.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8"
        )
        for path in outputs:
            target = output_dir / path
            target.parent.mkdir(parents=True, exist_ok=True)
            (run / path).replace(target)

    progress(f"Saved results to {output_dir / report_path}.")
    return report
