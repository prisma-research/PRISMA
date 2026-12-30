"""Run the optimized pipeline against in-process HTTP fixtures."""

import json
import sys
from contextlib import closing
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import requests

import run
from run import SERVICES, Pipeline, endpoint
from score import score_files


URLS = {role: endpoint(role) for role in SERVICES}
LYON = "Which country contains Lyon?"
NICE = "Which country contains Nice?"
PARAPHRASE = "In which country is Lyon located?"
CAPITAL = "What is the capital of France?"


@pytest.fixture
def api(monkeypatch):
    """Two similar hops, a paraphrase, and an unrelated follow-up."""
    state = SimpleNamespace(plan=[LYON], queries=[], encoded=[], fail_on=None)
    vectors = {
        LYON: [1.0, 0.0, 0.0],
        NICE: [0.8, 0.6, 0.0],
        PARAPHRASE: [0.8, -0.6, 0.0],
        CAPITAL: [0.0, 0.0, 1.0],
    }
    doc = {
        "title": "France",
        "text": "Lyon and Nice are in France. Its capital is Paris.",
        "score": 1.0,
    }

    def request(session, method, url, **kwargs):
        role = SERVICES[urlsplit(url).port - 32701]
        if method.upper() == "GET":
            body = {"data": [{"id": role}]}
        elif url == URLS["retriever"] + "/encode":
            texts = kwargs["json"]["texts"]
            if state.fail_on == "encode" and NICE in texts:
                raise RuntimeError("encoding interrupted")
            state.encoded.extend(texts)
            body = {"dense_vecs": [vectors[q] + [0.0] * 1021 for q in texts]}
        elif url == URLS["retriever"] + "/retrieve":
            query = kwargs["json"]["query"]
            if state.fail_on == "retrieve" and query == NICE:
                raise RuntimeError("retrieval interrupted")
            state.queries.append(query)
            body = {"documents": [doc]}
        else:
            payload = kwargs["json"]
            if role == "planner":
                hops = "".join(f"<subquestion>{q}</subquestion>" for q in state.plan)
                content = f"<subquestions>{hops}</subquestions>"
            elif role == "inspector":
                content = "<error_stage>none</error_stage><explanation>OK</explanation>"
            else:
                assert role == "solver"
                review = payload["max_tokens"] == 256
                capital = CAPITAL in payload["messages"][-1]["content"]
                answer = "Paris" if review or capital else "France"
                content = f"<answer>{answer}</answer>"
            body = {"choices": [{"message": {"content": content}}]}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    return state


@pytest.mark.parametrize("plan", [[""], [" \n\t"], [LYON, "", "What is [Answer2]?"]])
@pytest.mark.parametrize("memory", [False, True])
def test_blank_hop_uses_empty_plan_and_next_question_runs(api, plan, memory):
    with closing(Pipeline(URLS, enable_memory=memory)) as pipe:
        api.plan = plan
        first = pipe.predict(CAPITAL)
        assert first["flags"] == ["empty_plan"]
        assert first["reviewed"] and first["steps"] == first["retrievals"] == 0
        assert api.encoded == api.queries == []

        api.plan = [LYON]
        assert pipe.predict(LYON)["answer"] == "France"
        assert api.queries == [LYON]


def test_memory_off_skips_encoder(api):
    with closing(Pipeline(URLS)) as pipeline:
        for question in (LYON, PARAPHRASE):
            api.plan = [question]
            row = pipeline.predict(question)
            assert row["memory_hits"] == row["memory_lookups"] == 0
            assert row["memory_stores"] == 0
    assert api.encoded == []
    assert api.queries == [LYON, PARAPHRASE]


def test_only_completed_questions_supply_hops_and_reviews_never_replace_them(api):
    with closing(Pipeline(URLS, enable_memory=True)) as pipeline:
        # These two hops are above the threshold but belong to the same question.
        api.plan = [LYON, NICE]
        first = pipeline.predict("What is the capital of the country of Lyon and Nice?")
        assert first["memory_threshold"] == 0.675
        assert first["memory_lookups"] == first["memory_stores"] == 2
        assert first["memory_hits"] == 0
        assert api.queries == [LYON, NICE]
        assert first["reviewed"] and first["initial"] == "France"
        assert first["answer"] == "Paris"

        api.plan = [PARAPHRASE]
        second = pipeline.predict(PARAPHRASE)
        assert second["memory_lookups"] == second["memory_hits"] == 1
        assert second["memory_stores"] == second["retrievals"] == 0
        assert second["answer"] == "France" and not second["reviewed"]
        assert second["model_calls"] == 1  # Planner only

        api.plan = [NICE, "What is the capital of [Answer1]?"]
        third = pipeline.predict("What is the capital of the country containing Nice?")
        assert third["memory_lookups"] == 2
        assert third["memory_hits"] == third["memory_stores"] == 1
        assert third["answer"] == "Paris"
        assert api.queries == [LYON, NICE, CAPITAL]
        assert CAPITAL in api.encoded

    with closing(Pipeline(URLS, enable_memory=True)) as fresh:
        api.plan = [LYON]
        cold = fresh.predict(LYON)
        assert cold["memory_hits"] == 0 and cold["retrievals"] == 1


def test_stricter_threshold_rejects_paraphrase(api):
    with closing(Pipeline(URLS, enable_memory=True, memory_threshold=0.85)) as pipe:
        pipe.predict(LYON)
        api.plan = [PARAPHRASE]
        row = pipe.predict(PARAPHRASE)
        assert row["memory_threshold"] == 0.85
        assert row["memory_hits"] == 0
        assert row["memory_stores"] == row["memory_lookups"] == 1
        assert api.queries == [LYON, PARAPHRASE]


@pytest.mark.parametrize("stage", ["retrieve", "encode"])
def test_interrupted_second_hop_does_not_publish_first_hop(api, stage):
    with closing(Pipeline(URLS, enable_memory=True)) as pipe:
        pipe.retriever.max_retries = 0
        api.plan = [LYON, NICE]
        api.fail_on = stage
        with pytest.raises(RuntimeError, match="interrupted"):
            pipe.predict("Which country contains both cities?")
        if stage == "encode":
            assert api.encoded == [LYON]
        api.fail_on = None
        api.plan = [PARAPHRASE]
        row = pipe.predict(PARAPHRASE)
        assert row["memory_hits"] == 0
        assert row["memory_stores"] == row["memory_lookups"] == 1
        assert api.queries[-1] == PARAPHRASE


@pytest.mark.parametrize(
    "flags, lookups, hits",
    [
        ([], 0, 0),
        (["--no-memory"], 0, 0),
        (["--enable-memory"], 2, 1),
        (["--enable-memory", "--memory-threshold", "1.0"], 2, 1),
    ],
)
def test_ordered_batch_cli(api, tmp_path, capsys, monkeypatch, flags, lookups, hits):
    source = tmp_path / "questions.jsonl"
    gold = tmp_path / "gold.jsonl"
    output = tmp_path / "predictions.jsonl"
    questions = [LYON, PARAPHRASE]
    source.write_text("".join(json.dumps({"question": q}) + "\n" for q in questions))
    gold.write_text(
        "".join(
            json.dumps({"question": q, "answers": ["France"]}) + "\n"
            for q in questions
        )
    )
    args = ["run.py", "--input", str(source), "--output", str(output), "--measure"]
    monkeypatch.setattr(sys, "argv", args + flags)
    run.main()
    batch = capsys.readouterr()
    assert not batch.out
    summary = json.loads(batch.err)
    rows = list(map(json.loads, output.read_text().splitlines()))
    assert [r["question"] for r in rows] == questions
    assert summary["questions"] == 2
    assert summary["memory_hits"] == hits
    assert summary["memory_lookups"] == lookups
    assert summary["memory_stores"] == lookups - hits
    assert summary["memory_hit_rate"] == (hits / lookups if lookups else None)
    assert summary["retrievals"] == len(api.queries) == 2 - hits
    assert summary["model_calls"] == sum(r["model_calls"] for r in rows)
    elapsed = [r["elapsed_s"] for r in rows]
    assert min(elapsed) >= 0 and summary["mean_elapsed_s"] == sum(elapsed) / 2
    assert score_files(gold, output)["correct"] == 2


@pytest.mark.parametrize(
    "flags",
    [
        ["--memory-threshold", "0.8"],
        ["--no-memory", "--enable-memory"],
        ["--enable-memory", "--memory-threshold", "nan"],
        ["--enable-memory", "--memory-threshold", "-0.1"],
        ["--enable-memory", "--memory-threshold", "1.1"],
    ],
)
def test_cli_validates_memory_before_connecting(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["run.py", "--question", LYON, *flags])
    monkeypatch.setattr(
        run, "Pipeline", lambda *a, **k: pytest.fail("initialized services")
    )
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
