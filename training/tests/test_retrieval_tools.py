"""Offline tests for corpus ingestion, sparse indexing and retrieval evaluation."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy import sparse as sp

from scripts.preprocess import build_sparse_index as sparse
from scripts.preprocess import build_sparse_multigpu as multi
from src.preprocess.corpus import ingest
from src.retriever import retriever as retrieval
from src.retriever import run_eval, server
from src.retriever.client import RetrieverClient
from src.utils import load_config, server_manager


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_flat_search_omits_nprobe(monkeypatch):
    session = Mock()
    session.get.return_value.json.return_value = {"index_size": 3, "passages_count": 3}
    monkeypatch.setattr("requests.Session", lambda: session)
    client = RetrieverClient(max_retries=0)
    session.post.return_value.json.return_value = {"documents": []}
    client.retrieve("question", nprobe=None)
    payload = session.post.call_args.kwargs["json"]
    assert "nprobe" not in payload
    assert server.RetrieveRequest(**payload).query == "question"
    session.post.return_value.json.return_value = {"results": []}
    client.retrieve_batch(["question"], nprobe=None)
    payload = session.post.call_args.kwargs["json"]
    assert "nprobe" not in payload
    assert server.RetrieveBatchRequest(**payload).queries == ["question"]


def test_substring_recall_uses_gold_titles():
    docs = [{"title": "York Cathedral"}, {"title": "New York"}]
    scores = run_eval.compute_retrieval_metrics(docs, {"york"}, "title_substring")
    assert scores["recall"] == 1
    assert scores["num_matched_docs"] == 1
    assert scores["precision"] == 0.5
    assert run_eval.compute_retrieval_metrics(docs, {"york"})["recall"] == 0


def test_retrieval_failures_stop_evaluation():
    client = Mock()
    client.retrieve.side_effect = TimeoutError("timeout")
    rows = [{"question": "Q"}]
    with pytest.raises(RuntimeError, match="timeout"):
        run_eval.evaluate_direct(rows, client, 10, None, "title")
    with pytest.raises(RuntimeError, match="timeout"):
        run_eval.evaluate_decomposed(rows, [["subq"]], client, 10, None, "title")
    with pytest.raises(ValueError, match="one set"):
        run_eval.evaluate_decomposed(rows, [], client, 10, None, "title")


def test_server_launch_forwards_preset_and_device(monkeypatch, tmp_path):
    popen = Mock()
    monkeypatch.setattr(server_manager, "project_root", str(tmp_path))
    monkeypatch.setattr(server_manager.subprocess, "Popen", popen)
    monkeypatch.setattr(server_manager, "check_retriever_server_ready", lambda p: False)
    monkeypatch.setattr(server_manager, "wait_for_server", lambda *a, **k: True)
    config = load_config("retriever/eval_multihoprag")
    server_manager.ensure_servers_running(config)
    cmd = popen.call_args.args[0]
    assert cmd[cmd.index("--config") + 1] == "retriever/multihoprag"
    assert cmd[cmd.index("--device") + 1] == "cuda"


def test_wrong_running_corpus_rejected(monkeypatch, tmp_path):
    config = load_config("retriever/eval_multihoprag")
    config["output_dir"] = str(tmp_path)
    client = SimpleNamespace(health={"dataset_name": "vector"})
    monkeypatch.setattr(run_eval, "load_retriever_or_client", lambda **kw: client)
    with pytest.raises(RuntimeError, match="Expected corpus"):
        run_eval.run_comprehensive_evaluation(config)


def test_pregenerated_mode_requires_inputs_before_launch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "--config", "retriever/eval_pregenerated"])
    launch = Mock()
    monkeypatch.setattr(run_eval, "ensure_servers_running", launch)
    with pytest.raises(SystemExit) as exc:
        run_eval.main()
    assert exc.value.code == 2
    launch.assert_not_called()


def test_pregenerated_mode_joins_by_question(monkeypatch, tmp_path):
    data = tmp_path / "questions.jsonl"
    plans = tmp_path / "planner.jsonl"
    rows = [{"question": q, "gold_doc": [{"title": q}]} for q in ("a", "b")]
    write_rows(data, rows)
    write_rows(plans, [{"question": q, "subquestions": [q]} for q in ("b", "a")])
    planner = Mock()
    monkeypatch.setattr(run_eval, "run_planner_inference", planner)
    decision = dict(
        qualifiers_preservation=1, entity_boxing=1, disambiguation=1,
        decomposition_logic=1, overall_score=4, error=None,
    )
    judge = Mock(return_value=[decision] * len(rows))
    monkeypatch.setattr(run_eval, "run_judge_evaluation", judge)
    client = Mock()
    client.retrieve.side_effect = lambda q, **kw: [{"title": q}]
    monkeypatch.setattr(run_eval, "load_retriever_or_client", lambda **kw: client)
    config = load_config("retriever/eval_pregenerated")
    config.update(
        output_dir=str(tmp_path),
        datasets={"test": {"path": str(data), "retrieval_modes": ["decomposed"]}},
        planner_outputs=str(plans),
    )
    result = run_eval.run_comprehensive_evaluation(config)
    planner.assert_not_called()
    assert result["planner"]["test_pregenerated"]["avg_format_score"] is None
    judge.return_value = [decision]
    with pytest.raises(RuntimeError, match="one judgment per plan"):
        run_eval.run_comprehensive_evaluation(config)
    assert result["retrieval"]["test_pregenerated"]["avg_recall"] == 1
    with pytest.raises(ValueError, match="exactly once"):
        run_eval.load_planner_outputs(rows[:1], str(plans))


class FakeEncoder:
    def __init__(self):
        self.seen = []
        self.fail = False

    def encode(self, texts, **kwargs):
        if self.fail and self.seen:
            raise RuntimeError("interrupted")
        self.seen.extend(texts)
        ids = [int(text[-1]) for text in texts]
        return {
            "dense_vecs": np.eye(4, dtype=np.float32)[ids],
            "lexical_weights": [{str(i): 1.0} for i in ids],
        }


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [{"id": i, "title": f"T{i}", "text": f"Text {i}"} for i in range(3)]
    write_rows(path, rows)
    return path


def test_ingest_resume_restores_sparse_rows(monkeypatch, tmp_path, corpus):
    cfg = load_config("pipeline/ingestion_multihoprag")
    cfg["data"].update(input_file=corpus.name)
    cfg["encoder"]["device"] = "cpu"
    cfg["index"]["use_gpu"] = False
    cfg["output"]["checkpoint_interval"] = 2
    model = FakeEncoder()
    model.fail = True
    monkeypatch.setattr(ingest, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ingest, "load_config", lambda name: cfg)
    monkeypatch.setattr(ingest, "load_encoder", lambda *args: (model, "bgem3"))
    assert not ingest.ingest_passages("pipeline/ingestion_multihoprag")
    assert model.seen == ["T0. Text 0", "T1. Text 1"]
    model.fail = False
    assert ingest.ingest_passages("pipeline/ingestion_multihoprag")
    assert model.seen == ["T0. Text 0", "T1. Text 1", "T2. Text 2"]
    directory = tmp_path / cfg["output"]["output_dir"]
    assert not json.loads((directory / "index_config.json").read_text())["gpu_used_for_indexing"]
    monkeypatch.setattr(retrieval, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(retrieval.ThreeStageRetriever, "_init_encoder", lambda *a: None)
    monkeypatch.delenv("RETRIEVER_SKIP_SPARSE", raising=False)
    monkeypatch.setattr(server, "retriever", None)
    server.load_retriever_instance("cpu", config="retriever/multihoprag")
    info = asyncio.run(server.health())
    assert info["device"] == "cpu"
    assert info["dataset_name"] == "corpus/multihoprag"
    assert info["index_size"] == info["passages_count"] == 3
    matrix = server.retriever.sparse_matrix
    np.testing.assert_array_equal(matrix[:, :3].toarray(), np.eye(3))
    sp.save_npz(directory / "sparse_weights.npz", matrix[1:])
    with pytest.raises(ValueError, match="row counts"):
        retrieval.load_retriever("retriever/multihoprag")
    meta = directory / "passages_metadata.jsonl"
    meta.write_text("".join(reversed(meta.read_text().splitlines(keepends=True))))
    with pytest.raises(ValueError, match="document order"):
        retrieval.load_retriever("retriever/multihoprag")


def test_sparse_shard_resume_and_different_metadata(tmp_path, monkeypatch, corpus):
    directory = tmp_path / "shards"
    output = tmp_path / "index.npz"
    model = FakeEncoder()
    model.fail = True
    fake = SimpleNamespace(BGEM3FlagModel=lambda *args, **kwargs: model)
    monkeypatch.setitem(sys.modules, "FlagEmbedding", fake)
    with pytest.raises(RuntimeError, match="interrupted"):
        sparse.build_sparse_index_sharded(corpus, output, directory, shard_size=2)
    with pytest.raises(FileExistsError, match="resume"):
        sparse.shard_plan(corpus, directory, 2)
    with pytest.raises(ValueError, match="configuration"):
        sparse.shard_plan(corpus, directory, 3, resume=True)
    original = corpus.read_text()
    corpus.write_text("".join(reversed(original.splitlines(keepends=True))))
    with pytest.raises(ValueError, match="configuration"):
        sparse.shard_plan(corpus, directory, 2, resume=True)
    corpus.write_text(original)
    model.fail = False
    matrix = multi.build_sparse_index_multigpu(
        corpus, output, directory, devices=["cpu"], shard_size=2, resume=True
    )
    np.testing.assert_array_equal(matrix[:, :3].toarray(), np.eye(3))
    assert model.seen == ["T0. Text 0", "T1. Text 1", "T2. Text 2"]


def test_tsv_and_bad_jsonl(tmp_path):
    path = tmp_path / "corpus.tsv"
    path.write_text("id\ttitle\ttext\n1\tTitle\tBody\n")
    assert ingest.load_passages(path)[0]["text"] == "Body"
    path = tmp_path / "corpus.jsonl"
    write_rows(path, [{"title": "Title", "id": "1"}])
    with pytest.raises(ValueError, match="columns"):
        ingest.load_passages(path)


def test_preset_request_defaults_respect_client_overrides(monkeypatch):
    instance = Mock()
    instance.retrieve.return_value = []
    monkeypatch.setattr(retrieval, "ThreeStageRetriever", lambda **kwargs: instance)
    monkeypatch.setattr(server, "retriever", retrieval.load_retriever("retriever/multihoprag"))
    asyncio.run(server.retrieve(server.RetrieveRequest(query="q")))
    params = instance.retrieve.call_args.kwargs
    assert params["stage1_k"] == 50 and params["stage2_k"] == 20
    assert params["dynamic_sparse"] is False
    request = server.RetrieveBatchRequest(queries=["q"], stage1_k=75)
    asyncio.run(server.retrieve_batch(request))
    params = instance.retrieve.call_args.kwargs
    assert params["stage1_k"] == 75 and params["stage2_k"] == 20
    assert retrieval.load_retriever().request_defaults == {}


def test_malformed_judge_scores_abort_evaluation(monkeypatch):
    monkeypatch.setattr(run_eval, "JUDGE_CONFIG", {"port": 8000, "model": "test"})
    monkeypatch.setattr(run_eval, "check_server_ready", lambda port: True)
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"content": "{}"}}]}
    monkeypatch.setattr(run_eval.requests, "post", Mock(return_value=response))
    with pytest.raises(RuntimeError, match="Judge failed for row 0"):
        run_eval.run_judge_evaluation(
            [{"question": "Q", "subquestions": ["S"]}], retry_config={"max_retries": 0}
        )
