"""Compatibility and isolation checks for trace collection."""

import json
from urllib.parse import urlsplit

import pytest
import requests

from src.pipeline import collect_reflector_data_v35 as cli


SERVER = ["--use-retriever-server"]
LEGACY = """--num-samples 100 --retrieval-mode 3stage --stage1-k 100 --stage2-k 30
--top-k 10 --max-retrieval-expansion 4 --max-accumulated-docs 20
--executor-max-docs 20 --posthoc-max-expansion 4 --ref-max-chars 0
--parse-inspector-max-docs 20 --proof-inspector-max-docs 20
--use-retriever-server --enable-memory --memory-threshold 0.80""".split()


def test_collector_profiles():
    source = ["--data-path", "input.jsonl"]
    old = cli.parse_args(source + LEGACY)
    new = cli.parse_args(source + SERVER + ["--num-samples", "500"])
    assert old.num_samples == 100 and old.enable_memory and old.memory_threshold == 0.8
    assert (
        new.num_samples == 500
        and not new.enable_memory
        and new.memory_threshold is None
    )
    for flag in (
        "solver_max_docs",
        "max_accumulated_docs",
        "context_inspector_max_docs",
        "reasoning_inspector_max_docs",
    ):
        assert getattr(old, flag) == getattr(new, flag) == 20
    assert old.max_retrieval_expansion == new.max_retrieval_expansion == 4
    assert old.posthoc_max_expansion == new.posthoc_max_expansion == 4
    assert not old.ref_max_chars and not new.ref_max_chars


@pytest.mark.parametrize(
    "flags",
    [
        ["--num-samples", "0"],
        ["--memory-threshold", "0.8"],
        ["--enable-memory", "--memory-threshold", "1.1"],
        ["--top-k", "5"],
    ],
)
def test_invalid_flags(flags):
    with pytest.raises(SystemExit):
        cli.parse_args(["--data-path", "test.jsonl"] + SERVER + flags)


def test_short_input_fails_before_connecting(tmp_path):
    source = tmp_path / "data.jsonl"
    source.write_text('{"question":"Only one?"}\n')
    with pytest.raises(ValueError, match="found 1"):
        cli.main(["--data-path", str(source)] + LEGACY)


def test_v35_cold_start_threshold_and_labels(monkeypatch, tmp_path):
    source = tmp_path / "questions.jsonl"
    items = [
        {
            "question": f"Which country has port {i}?",
            "answer": "DoNotSend",
            "id": "DoNotSend",
            "paragraphs": [{"text": "DoNotSend"}],
        }
        for i in range(101)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in items))
    ports = set()

    def request(session, method, url, **kwargs):
        port = urlsplit(url).port
        ports.add(port)
        payload = kwargs.get("json", {})
        assert "DoNotSend" not in json.dumps(payload)
        if method.upper() == "GET":
            body = {"data": [{"id": "test"}]}
        elif url.endswith("/encode"):
            first = payload["texts"][0] == "Where is port A?"
            v = [1.0, 0.0] if first else [0.8, 0.6]
            body = {"dense_vecs": [v + [0.0] * 1022]}
        elif url.endswith("/retrieve"):
            assert (payload["stage1_k"], payload["stage2_k"], payload["top_k"]) == (
                100,
                30,
                10,
            )
            body = {
                "documents": [
                    {
                        "title": "Ports",
                        "text": "Ports A and B are in Italy.",
                        "score": 1.0,
                        "doc_id": 42,
                    }
                ]
            }
        else:
            assert "seed" not in payload
            if port == 32701:
                name = "A" if "port 0?" in payload["messages"][-1]["content"] else "B"
                response = f"<subquestions><subquestion>Where is port {name}?</subquestion></subquestions>"
            elif port == 32703:
                response = "<error_stage>none</error_stage>"
            else:
                response = "<answer>Italy</answer>"
            body = {"choices": [{"message": {"content": response}}]}
        r = requests.Response()
        r.status_code = 200
        r._content = json.dumps(body).encode()
        return r

    monkeypatch.setattr(requests.Session, "request", request)
    args = ["--data-path", str(source), "--output-dir", str(tmp_path / "logs")]
    enabled = SERVER + ["--num-samples", "2", "--enable-memory", "--memory-threshold"]
    for flags, total, hits in [
        (LEGACY, 100, 99),
        (enabled + ["0.80"], 2, 1),
        (enabled + ["0.85"], 2, 0),
        (SERVER + ["--num-samples", "2"], 2, 0),
    ]:
        dest = cli.main(args + flags)
        summary = json.loads((dest / "summary.json").read_text())
        assert summary["completed"] == total
        assert summary["stats"]["memory_hits"] == hits
        assert summary["stats"]["total_retrievals"] == total - hits
        rows = list(
            map(json.loads, (dest / "predictions.jsonl").read_text().splitlines())
        )
        assert rows == [
            {"question": item["question"], "answer": "Italy"} for item in items[:total]
        ]
        trace = json.loads((dest / "full_traces.jsonl").read_text().splitlines()[0])
        step = trace["subquestion_traces"][0]
        assert step["retrieval_traces"][0]["documents"][0]["doc_id"] == 42
        assert step["reflection_2_trace"]["user_prompt"].startswith(
            "Original Question: "
        )
        assert (
            "Subquestion: Where is port A?" in step["reflection_2_trace"]["user_prompt"]
        )
        assert all("DoNotSend" not in path.read_text() for path in dest.iterdir())
    assert ports == {32701, 32702, 32703, 32704}


@pytest.mark.parametrize("token", ["[Answer1]", "[ANSWER_1]", "[answer_1]"])
def test_trace_collector_checks_failed_bridges_and_preserves_short_answers(token):
    from src.pipeline import v35_collector as collector

    question = f"Where is {token}?"
    for missing in ("", "Not found in the documents"):
        assert collector.uses_rejected_answer(question, [missing])
    for value in ("No", "42", "UK"):
        assert not collector.uses_rejected_answer(question, [value])
        assert collector.replace_answer_placeholders(question, [value]) == f"Where is {value}?"
    assert not collector.uses_rejected_answer("Norway?", ["No"])
    assert collector.uses_rejected_answer("What is [Answer2]?", ["France"])


def test_expansion_numbers_match_inspector_records():
    from unittest.mock import Mock

    from src.pipeline import v35_collector as collector

    tester, retriever, writer = Mock(), Mock(), Mock()
    tester.plan.return_value = {"subquestions": ["Capital?"]}
    acceptable = dict(system_prompt="s", user_prompt="u", response="r",
                      error_stage="none", explanation="", has_error=False)
    tester.reflect_plan_retrieval.side_effect = [
        dict(acceptable, has_error=True, error_stage="retrieval"),
        acceptable,
    ]
    tester.rewrite_retrieval_query.return_value = {"rewritten": "Capital city?"}
    tester.reflect_execution.return_value = acceptable
    tester.execute.return_value = {"answer": "Rome", "response": "Rome"}
    retriever.retrieve.return_value = [{"title": "Italy", "text": "Rome is the capital."}]
    trace = collector.run_sample(
        tester, retriever, "Capital?", "q1", writer,
        top_k=10, stage1_k=100, stage2_k=30, use_sparse=True,
        use_reranker=True, nprobe=128, hybrid_alpha=0.65,
        max_retrieval_expansion=2, max_accumulated_docs=20, solver_max_docs=20,
        accumulate_recent_first=True, posthoc_retrieval=False, posthoc_max_expansion=0,
    )
    records = trace["subquestion_traces"][0]["retrieval_traces"]
    assert [r["iteration"] for r in records] == [1, 2]
    calls = writer.save_context_inspector.call_args_list
    assert [c.args[0]["metadata"]["iteration"] for c in calls] == [1, 2]
