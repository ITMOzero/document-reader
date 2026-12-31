import json
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from document_search import corpus
from document_search.cli import BASELINE_INDEX, DEV_QUESTIONS, STRUCTURAL_INDEX, app
from document_search.parsing.asciidoc_parser import CHAPTERS
from document_search.parsing.prepare import DOCUMENT_PATH

np = pytest.importorskip("numpy")

from document_search.indexing.index import VectorIndex  # noqa: E402

runner = CliRunner()


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    remote = tmp_path / "remote"
    remote.mkdir()
    entries = []
    for name, title in zip(CHAPTERS, ["Git", "Tags", "Branches"], strict=True):
        data = f"== {title}\n".encode()
        (remote / name).write_bytes(data)
        entries.append(f"{sha256(data).hexdigest()}  {name}")
    manifest = tmp_path / "manifest"
    manifest.write_text("\n".join(entries))
    monkeypatch.setattr(corpus, "MANIFEST", manifest)
    monkeypatch.setattr(corpus, "BASE_URL", remote.as_uri())

    DEV_QUESTIONS.parent.mkdir(parents=True)
    DEV_QUESTIONS.write_text(
        json.dumps(
            [{"id": "q", "question": "Tags?", "type": "local", "relevant_section_ids": ["2"]}]
        )
    )
    module = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    encoder = module.SentenceTransformer.return_value
    encoder.tokenizer.return_value = {"offset_mapping": [[(0, 3)], [(0, 4)], [(0, 8)]]}
    encoder.encode.side_effect = [
        np.array([[1, 0]]),
        np.array([[0, 1], [1, 0], [-1, 0]]),
        np.array([[1, 0]]),
    ]
    return module.SentenceTransformer


def test_experiment_from_empty_cache_builds_both_indexes_with_one_model(model):
    result = runner.invoke(app, ["experiment", "--batch-size", "2"])
    assert result.exit_code == 0, result.output
    assert "MRR@10" in result.stdout
    assert DOCUMENT_PATH.is_file()
    assert len(VectorIndex.load(BASELINE_INDEX).chunks) == 1
    assert len(VectorIndex.load(STRUCTURAL_INDEX).chunks) == 3
    model.assert_called_once()
    assert not model.call_args.kwargs["local_files_only"]
    calls = model.return_value.encode.call_args_list
    assert [c.args[0] for c in calls] == [
        ["passage: Git\n\nTags\n\nBranches"],
        ["passage: Git", "passage: Tags", "passage: Branches"],
        ["query: Tags?"],
    ]
    assert all(c.kwargs["batch_size"] == 2 for c in calls)
    report = json.loads(Path("data/processed/results-dev.json").read_text())
    assert report["metrics"]["baseline"]["overall"]["Hit@5"] == 0
    assert report["metrics"]["structural"]["overall"]["Hit@5"] == 1


def test_offline_custom_run_keeps_json_stdout_clean(model, tmp_path):
    questions = DEV_QUESTIONS.rename("small.json")
    result = runner.invoke(
        app,
        [
            "experiment",
            "--offline",
            "--source-dir",
            "remote",
            "--questions",
            str(questions),
            "--output-dir",
            "run",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert model.call_args.kwargs["local_files_only"]
    assert result.stdout == (tmp_path / "run/processed/results-small.json").read_text()
    assert json.loads(result.stdout)["rankings"]["structural"]["q"] == ["2", "1", "3"]
    assert not BASELINE_INDEX.exists()


def test_offline_missing_sources_stop_before_model_loading(model):
    result = runner.invoke(app, ["experiment", "--offline"])
    assert result.exit_code == 1
    assert "Missing" in result.stderr
    model.assert_not_called()


def test_second_index_failure_preserves_previous_run(model):
    paths = [
        DOCUMENT_PATH,
        BASELINE_INDEX,
        STRUCTURAL_INDEX,
        Path("data/processed/results-dev.json"),
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous")
    model.return_value.encode.side_effect = [np.array([[1, 0]]), RuntimeError("CPU error")]
    result = runner.invoke(app, ["experiment"])
    assert result.exit_code == 1
    assert "CPU error" in result.stderr
    assert all(path.read_bytes() == b"previous" for path in paths)
