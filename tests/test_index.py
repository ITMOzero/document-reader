import os
import sys
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from document_search.cli import BASELINE_INDEX, STRUCTURAL_INDEX, app
from document_search.parsing.prepare import DOCUMENT_PATH

np = pytest.importorskip("numpy")

from document_search.indexing.embedder import MODEL_NAME, MODEL_REVISION, E5Embedder  # noqa: E402
from document_search.indexing.index import VectorIndex  # noqa: E402
from document_search.models import Chunk  # noqa: E402


@pytest.fixture
def chunks():
    return [
        Chunk(chunk_id="a", text="Теги", section_tokens={"2.6": 3, "2.7": 1}),
        Chunk(chunk_id="b", text="Ветки", section_tokens={"3": 2}),
    ]


def test_cpu_encoder_and_index_round_trip(monkeypatch, chunks, tmp_path):
    module = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    encode = module.SentenceTransformer.return_value.encode
    encode.side_effect = [np.array([[3, 4], [0, -2]]), np.array([[0, 5]])]
    encoder = E5Embedder(offline=True)
    index = VectorIndex.build(chunks, encoder)
    query = encoder.encode_query("ветка")

    module.SentenceTransformer.assert_called_once_with(
        MODEL_NAME, revision=MODEL_REVISION, device="cpu", local_files_only=True
    )
    assert encode.call_args_list[0].args[0] == ["passage: Теги", "passage: Ветки"]
    assert encode.call_args_list[1].args[0] == ["query: ветка"]
    assert all(call.kwargs["normalize_embeddings"] for call in encode.call_args_list)
    np.testing.assert_allclose(index.scores(query), [0.8, -1.0])

    path = tmp_path / "indexes/fixture.npz"
    index.save(path)
    loaded = VectorIndex.load(path)
    assert loaded.chunks == chunks
    np.testing.assert_allclose(loaded.scores(query), [0.8, -1.0])


@pytest.fixture
def index_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    DOCUMENT_PATH.parent.mkdir(parents=True)
    DOCUMENT_PATH.write_text(
        '{"source":"example","sections":[{"section_id":"1","title":"Git"},'
        '{"section_id":"2","title":"Ветки","text":"Теги"}]}',
        encoding="utf-8",
    )
    module = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    model = module.SentenceTransformer.return_value
    model.tokenizer.return_value = {"offset_mapping": [[(0, 3)], [(0, 5), (6, 10)]]}
    return module.SentenceTransformer


def test_index_command_builds_loadable_baseline(index_model):
    model = index_model.return_value
    model.encode.return_value = np.array([[3, 4]])

    result = CliRunner().invoke(app, ["index", "--batch-size", "2", "--offline"])

    assert result.exit_code == 0, result.output
    index_model.assert_called_once_with(
        MODEL_NAME, revision=MODEL_REVISION, device="cpu", local_files_only=True
    )
    assert model.encode.call_args.kwargs["batch_size"] == 2
    assert model.encode.call_args.args[0] == ["passage: Git\n\nВетки\nТеги"]
    loaded = VectorIndex.load(BASELINE_INDEX)
    assert loaded.chunks[0].section_tokens == {"1": 1, "2": 2}
    np.testing.assert_allclose(loaded.embeddings, [[0.6, 0.8]])


@pytest.mark.parametrize("custom_output", [False, True])
def test_structural_index_preserves_baseline_and_section_boundaries(index_model, custom_output):
    BASELINE_INDEX.parent.mkdir(parents=True)
    BASELINE_INDEX.write_bytes(b"existing baseline")
    model = index_model.return_value
    model.encode.return_value = np.array([[3, 4], [0, -2]])
    args = ["index", "--method", "structural", "--offline"]
    output = STRUCTURAL_INDEX
    if custom_output:
        output = STRUCTURAL_INDEX.with_name("custom.npz")
        args.extend(["--output", str(output)])

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    assert f"Saved structural index to {output}." in result.stdout
    index_model.assert_called_once_with(
        MODEL_NAME, revision=MODEL_REVISION, device="cpu", local_files_only=True
    )
    assert model.encode.call_args.args[0] == ["passage: Git", "passage: Ветки\nТеги"]
    loaded = VectorIndex.load(output)
    assert [c.section_tokens for c in loaded.chunks] == [{"1": 1}, {"2": 2}]
    np.testing.assert_allclose(loaded.embeddings, [[0.6, 0.8], [0.0, -1.0]])
    assert BASELINE_INDEX.read_bytes() == b"existing baseline"
    if custom_output:
        assert not STRUCTURAL_INDEX.exists()


def test_failed_save_preserves_previous_index(chunks, tmp_path, monkeypatch):
    index = VectorIndex(chunks, np.eye(2))
    path = tmp_path / "baseline.npz"
    index.save(path)
    previous = path.read_bytes()

    def fail_write(file, **kwargs):
        file.write_bytes(b"partial")
        raise OSError("Disk full")

    monkeypatch.setattr(np, "savez", fail_write)
    with pytest.raises(OSError, match="Disk full"):
        index.save(path)
    assert path.read_bytes() == previous


@pytest.mark.parametrize("query", [[1], [0, 0], [1, float("nan")]])
def test_invalid_query_vectors(chunks, query):
    with pytest.raises(ValueError):
        VectorIndex(chunks, np.eye(2)).scores(np.array(query))


def test_index_checks_row_count_and_norms(chunks):
    with pytest.raises(ValueError, match="one vector"):
        VectorIndex(chunks, np.eye(3))
    with pytest.raises(ValueError, match="non-zero"):
        VectorIndex(chunks, np.zeros((2, 2)))


@pytest.mark.skipif(os.getenv("RUN_E5") != "1", reason="Set RUN_E5=1 to load the real CPU model")
def test_e5_cpu(chunks):
    encoder = E5Embedder()
    index = VectorIndex.build(chunks, encoder)
    assert index.embeddings.shape == (2, 384)
    query = encoder.encode_query("Как создать ветку?")
    assert query.shape == (384,)
    assert np.isfinite(index.scores(query)).all()
