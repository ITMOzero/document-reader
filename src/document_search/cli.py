"""Console interface for the document search experiment."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Literal

import typer
from pydantic import ValidationError

from .chunking.fixed_chunker import fixed_chunks
from .chunking.section_chunker import section_chunks
from .corpus import RAW_DIR, download_corpus
from .models import Document, SearchResult
from .parsing.prepare import DOCUMENT_PATH, prepare_document

if TYPE_CHECKING:
    from .evaluation.runner import EvaluationReport

app = typer.Typer(
    help="Search documents and compare two ranking methods.",
    no_args_is_help=True,
    add_completion=False,
)
BASELINE_INDEX = Path("data/indexes/baseline.npz")
STRUCTURAL_INDEX = Path("data/indexes/structural.npz")
DEV_QUESTIONS = Path("data/questions/dev.json")


@app.command()
def download(
    output_dir: Annotated[Path, typer.Option(file_okay=False, help="Source directory.")] = RAW_DIR,
    offline: Annotated[bool, typer.Option("--offline", help="Only check local files.")] = False,
) -> None:
    """Download and verify the AsciiDoc sources for Pro Git chapters 1–3."""
    try:
        count = download_corpus(output_dir, offline=offline)
    except (OSError, ValueError) as error:
        typer.echo(f"Corpus error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"Verified {count} AsciiDoc files in {output_dir}.")


@app.command()
def prepare(
    source_dir: Annotated[
        Path, typer.Option(file_okay=False, help="Local AsciiDoc files.")
    ] = RAW_DIR,
    output: Annotated[Path, typer.Option(dir_okay=False, help="JSON output file.")] = DOCUMENT_PATH,
) -> None:
    """Verify the local corpus and build the shared JSON document."""
    try:
        document = prepare_document(source_dir, output)
    except (OSError, ValueError) as error:
        typer.echo(f"Could not prepare document: {error}", err=True)
        raise typer.Exit(code=1) from error

    references = sum(len(section.reference_ids) for section in document.sections)
    typer.echo(
        f"Saved {len(document.sections)} sections and {references} cross-references to {output}."
    )


@app.command()
def validate(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Validate a JSON document before indexing."""
    try:
        document = Document.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        typer.echo(f"Failed to validate {path}: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Document is valid. Sections: {len(document.sections)}.")


def _check_query(value: str) -> str:
    if not value.strip():
        raise typer.BadParameter("Enter a non-empty search query.")
    return value.strip()


QueryText = Annotated[str, typer.Argument(callback=_check_query, help="Search query.")]
TopK = Annotated[int, typer.Option(min=1, help="Number of top sections per method.")]
Method = Literal["baseline", "structural"]


def _require_index(path: Path, method: Method) -> None:
    if not path.is_file():
        option = " --method structural" if method == "structural" else ""
        typer.echo(
            f"Index not found at {path}. Run 'document-search index{option}' first.", err=True
        )
        raise typer.Exit(code=1)


@app.command()
def index(
    method: Method = "baseline",
    document: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, readable=True, help="Prepared JSON document."),
    ] = DOCUMENT_PATH,
    output: Annotated[
        Path | None, typer.Option(dir_okay=False, help="Defaults to data/indexes/<method>.npz.")
    ] = None,
    batch_size: Annotated[int, typer.Option(min=1, help="Passages per CPU batch.")] = 16,
    offline: Annotated[
        bool, typer.Option("--offline", help="Use only cached model files.")
    ] = False,
) -> None:
    """Build a baseline or structure-aware vector index on CPU."""
    if method == "structural":
        chunker = section_chunks
        output = output or STRUCTURAL_INDEX
    else:
        chunker = fixed_chunks
        output = output or BASELINE_INDEX

    if output.resolve() == document.resolve():
        raise typer.BadParameter("Choose an output path different from the input document.")
    try:
        source = Document.model_validate_json(document.read_bytes())
        from .indexing.embedder import MODEL_NAME, E5Embedder
        from .indexing.index import VectorIndex

        typer.echo(f"Loading {MODEL_NAME} on CPU.")
        encoder = E5Embedder(batch_size=batch_size, offline=offline)
        chunks = chunker(source, encoder.model.tokenizer)
        typer.echo(f"Encoding {len(chunks)} chunks from {len(source.sections)} sections.")
        start = perf_counter()
        vectors = VectorIndex.build(chunks, encoder)
        elapsed = perf_counter() - start
        vectors.save(output)
    except ImportError as error:
        typer.echo(f"Install the CPU dependencies from requirements-cpu.txt. {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"Could not build {method} index: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Encoding time: {elapsed:.2f} s. Index shape: {vectors.embeddings.shape}.")
    typer.echo(f"Saved {method} index to {output}.")


@app.command()
def query(
    text: QueryText,
    method: Method = "baseline",
    top_k: TopK = 5,
    index_path: Annotated[
        Path | None,
        typer.Option("--index", dir_okay=False, help="Defaults to data/indexes/<method>.npz."),
    ] = None,
    document: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help="JSON with titles and parent links. Structural search defaults to data/processed/document.json.",
        ),
    ] = None,
    offline: Annotated[
        bool, typer.Option("--offline", help="Use only cached model files.")
    ] = False,
) -> None:
    """Rank unique sections using direct scores or tree aggregation."""
    if method == "structural":
        index_path = index_path or STRUCTURAL_INDEX
        document = document or DOCUMENT_PATH
    else:
        index_path = index_path or BASELINE_INDEX
    _require_index(index_path, method)

    try:
        from .indexing.embedder import E5Embedder
        from .indexing.index import VectorIndex
        from .retrieval.baseline import search_baseline
        from .retrieval.structural import search_structural

        vectors = VectorIndex.load(index_path)
        titles = {}
        if document is not None:
            source = Document.model_validate_json(document.read_bytes())
            titles = {s.section_id: s.title for s in source.sections}
            if any(chunk.section_id not in titles for chunk in vectors.chunks):
                raise ValueError("The document is missing indexed sections.")

        query_vector = E5Embedder(offline=offline).encode_query(text)
        if method == "structural":
            results = search_structural(vectors, query_vector, source, top_k=top_k)
        else:
            results = search_baseline(vectors, query_vector, top_k=top_k)
    except ImportError as error:
        typer.echo(f"Install the CPU dependencies from requirements-cpu.txt. {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"Could not search {method} index: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Rank\tScore\tSection" + ("\tTitle" if titles else ""))
    for rank, result in enumerate(results, 1):
        title = f"\t{titles[result.section_id]}" if titles else ""
        typer.echo(f"{rank}\t{result.score:.4f}\t{result.section_id}{title}")


def _print_comparison(
    document: Document,
    baseline: list[SearchResult],
    structural: list[SearchResult],
    direct: list[SearchResult] | None,
    top_k: int,
) -> None:
    """Show full ranks for the union of the two top-k lists."""
    titles = {s.section_id: s.title for s in document.sections}
    best_rank = {}
    for ranking in (baseline, structural):
        for rank, result in enumerate(ranking[:top_k], 1):
            sid = result.section_id
            best_rank[sid] = min(rank, best_rank.get(sid, rank))

    rankings = {"Baseline": baseline}
    if direct is not None:
        rankings["Direct"] = direct
    rankings["Structural"] = structural
    columns = {
        name: {r.section_id: f"#{i} {r.score:.4f}" for i, r in enumerate(results, 1)}
        for name, results in rankings.items()
    }
    width = max(9, max(map(len, best_rank)))
    header = "".join(f"{name:<15}" for name in columns)
    typer.echo(f"{'Section':<{width}}  {header}Title")
    for sid in sorted(best_rank, key=best_rank.__getitem__):
        cells = "".join(f"{column.get(sid, '-'):<15}" for column in columns.values())
        typer.echo(f"{sid:<{width}}  {cells}{titles[sid]}")


@app.command()
def compare(
    text: QueryText,
    top_k: TopK = 10,
    show_direct: Annotated[
        bool, typer.Option("--show-direct", help="Include ranks before tree aggregation.")
    ] = False,
    baseline_index: Annotated[Path, typer.Option(dir_okay=False)] = BASELINE_INDEX,
    structural_index: Annotated[Path, typer.Option(dir_okay=False)] = STRUCTURAL_INDEX,
    document: Annotated[Path, typer.Option(dir_okay=False)] = DOCUMENT_PATH,
    offline: Annotated[
        bool, typer.Option("--offline", help="Use only cached model files.")
    ] = False,
) -> None:
    """Show rank and score for each section in either method's top-k."""
    _require_index(baseline_index, "baseline")
    _require_index(structural_index, "structural")
    try:
        from .indexing.embedder import E5Embedder
        from .indexing.index import load_indexes
        from .retrieval.baseline import search_baseline
        from .retrieval.structural import search_structural

        source = Document.model_validate_json(document.read_bytes())
        flat, tree = load_indexes(source, baseline_index, structural_index)

        vector = E5Embedder(offline=offline).encode_query(text)
        count = len(source.sections)
        baseline = search_baseline(flat, vector, top_k=count)
        structural = search_structural(tree, vector, source, top_k=count)
        direct = search_baseline(tree, vector, top_k=count) if show_direct else None
    except ImportError as error:
        typer.echo(f"Install the CPU dependencies from requirements-cpu.txt. {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"Could not compare rankings: {error}", err=True)
        raise typer.Exit(code=1) from error

    _print_comparison(source, baseline, structural, direct, top_k)


@app.command()
def evaluate(
    questions: Annotated[
        Path, typer.Option(dir_okay=False, help="Labeled questions in JSON format.")
    ] = DEV_QUESTIONS,
    baseline_index: Annotated[Path, typer.Option(dir_okay=False)] = BASELINE_INDEX,
    structural_index: Annotated[Path, typer.Option(dir_okay=False)] = STRUCTURAL_INDEX,
    document: Annotated[Path, typer.Option(dir_okay=False)] = DOCUMENT_PATH,
    offline: Annotated[
        bool, typer.Option("--offline", help="Use only cached model files.")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print full metrics, labels and top-ten rankings as JSON."),
    ] = False,
) -> None:
    """Measure Hit@5, Recall@5 and MRR@10 overall and by question type."""
    _require_index(baseline_index, "baseline")
    _require_index(structural_index, "structural")
    try:
        from .evaluation.runner import evaluate_questions, load_questions
        from .indexing.embedder import E5Embedder
        from .indexing.index import load_indexes

        source = Document.model_validate_json(document.read_bytes())
        dataset = load_questions(questions, source)
        flat, tree = load_indexes(source, baseline_index, structural_index)
        report = evaluate_questions(dataset, source, flat, tree, E5Embedder(offline=offline))
    except ImportError as error:
        typer.echo(f"Install the CPU dependencies from requirements-cpu.txt. {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"Could not evaluate rankings: {error}", err=True)
        raise typer.Exit(code=1) from error

    _print_evaluation(questions, report, as_json)


def _print_evaluation(questions: Path, report: EvaluationReport, as_json: bool) -> None:
    if as_json:
        typer.echo(report.model_dump_json(indent=2, exclude_none=True))
        return

    counts = Counter(q.type for q in report.questions)
    typer.echo(f"Questions: {questions}")
    typer.echo(f"{'Group':<17}{'Method':<13}{'N':>4}{'Hit@5':>10}{'Recall@5':>11}{'MRR@10':>10}")
    for group, count in {"overall": len(report.questions), **counts}.items():
        for method, groups in report.metrics.items():
            row = groups[group]
            typer.echo(
                f"{group:<17}{method:<13}{count:>4}{row['Hit@5']:>10.4f}"
                f"{row['Recall@5']:>11.4f}{row['MRR@10']:>10.4f}"
            )


@app.command()
def experiment(
    questions: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, readable=True, help="Labeled questions.")
    ] = DEV_QUESTIONS,
    source_dir: Annotated[
        Path, typer.Option(file_okay=False, help="Cache for the Pro Git sources.")
    ] = RAW_DIR,
    output_dir: Annotated[
        Path, typer.Option(file_okay=False, help="Root for processed/ and indexes/.")
    ] = Path("data"),
    batch_size: Annotated[int, typer.Option(min=1, help="Passages per CPU batch.")] = 16,
    offline: Annotated[
        bool, typer.Option("--offline", help="Use only cached sources and model files.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the saved JSON report instead of the table.")
    ] = False,
) -> None:
    """Prepare Pro Git, rebuild both indexes and evaluate the selected questions."""
    try:
        from .experiment import run_experiment

        report = run_experiment(
            source_dir,
            questions,
            output_dir,
            batch_size=batch_size,
            offline=offline,
            progress=lambda message: typer.echo(message, err=True),
        )
    except ImportError as error:
        typer.echo(f"Install the CPU dependencies from requirements-cpu.txt. {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"Experiment failed: {error}", err=True)
        raise typer.Exit(code=1) from error
    _print_evaluation(questions, report, as_json)
