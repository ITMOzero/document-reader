import json

import pytest
from typer.testing import CliRunner

from document_search.cli import app

runner = CliRunner()


def test_validate_document(tmp_path):
    path = tmp_path / "git.json"
    sections = [
        {"section_id": "2", "title": "Основы Git"},
        {"section_id": "2.1", "title": "Создание репозитория", "parent_id": "2"},
    ]
    path.write_text(json.dumps({"source": "git.html", "sections": sections}))

    result = runner.invoke(app, ["validate", str(path)])

    assert result.exit_code == 0
    assert "Document is valid. Sections: 2." in result.stdout


@pytest.mark.parametrize("content", ["{", '{"source": "git.html", "sections": []}'])
def test_validate_reports_invalid_document(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_text(content)

    result = runner.invoke(app, ["validate", str(path)])

    assert result.exit_code == 1
    assert "Failed to validate" in result.stderr


def test_index_rejects_bad_document_before_loading_model(tmp_path):
    document = tmp_path / "invalid.json"
    document.write_text("{}")
    output = tmp_path / "existing.npz"
    output.write_bytes(b"old index")
    result = runner.invoke(app, ["index", "--document", str(document), "--output", str(output)])
    assert result.exit_code == 1
    assert "Could not build baseline index" in result.stderr
    assert output.read_bytes() == b"old index"


@pytest.mark.parametrize(
    "options",
    [["--batch-size", "0"], ["--output", "document.json"], ["--method", "unknown"]],
)
def test_invalid_index_arguments(tmp_path, monkeypatch, options):
    monkeypatch.chdir(tmp_path)
    document = tmp_path / "document.json"
    document.write_text("{}")
    result = runner.invoke(app, ["index", "--document", str(document), *options])
    assert result.exit_code == 2
    assert document.read_text() == "{}"


@pytest.mark.parametrize(
    "args",
    [
        ["query", "   "],
        ["query", "Git", "--method", "unknown"],
        ["query", "Git", "--top-k", "0"],
        ["compare", "   "],
        ["compare", "Git", "--top-k", "-1"],
    ],
)
def test_invalid_search_arguments(args):
    assert runner.invoke(app, args).exit_code == 2


def test_query_reports_missing_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["query", "Git", "--offline"])
    assert result.exit_code == 1
    assert "Run 'document-search index' first" in result.stderr


def test_structural_query_reports_missing_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["query", "Git", "--method", "structural"])
    assert result.exit_code == 1
    assert "document-search index --method structural" in result.stderr


@pytest.mark.parametrize("command", [["compare", "Git"], ["evaluate"]])
def test_comparison_requires_both_indexes(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, command)
    assert result.exit_code == 1
    assert "baseline.npz" in result.stderr
    result = runner.invoke(app, [*command, "--baseline-index", __file__])
    assert result.exit_code == 1
    assert "structural.npz" in result.stderr


@pytest.mark.parametrize("options", [["--batch-size", "0"], ["--questions", "absent.json"]])
def test_invalid_experiment_arguments(options):
    assert runner.invoke(app, ["experiment", *options]).exit_code == 2
