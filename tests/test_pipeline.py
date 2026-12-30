"""Run the HTTP pipeline with a self-contained synthetic fixture."""

import json
import sys
from urllib.parse import urlsplit

import pytest
import requests

import run
from run import Pipeline, SERVICES, endpoint, read_questions


@pytest.mark.parametrize(
    "row",
    [
        {"question": "Which port?", "answers": ["Port A"]},
        {"question": "Which port?", "dataset": "demo"},
        {"question": "Which port?", "binary": False},
        {"question": "Which port?", "id": 7},
        {"question": "Which port?", "answer": "Port A"},
        {"question": "Which port?", "paragraphs": []},
        {"question": "Which port?", "question_type": "bridge"},
        {"question": "Which port?", "initial": "Port A"},
        {"question": " "},
        {"question": 17},
    ],
)
def test_question_only(tmp_path, row):
    file = tmp_path / "questions.jsonl"
    file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_questions(file))


@pytest.mark.parametrize(
    "data",
    [
        '{"question":"A","question":"B"}\n',
        '{"question":"A"}\n{"question":"A"}\n',
    ],
)
def test_duplicate_records_rejected(tmp_path, data):
    file = tmp_path / "questions.jsonl"
    file.write_text(data)
    with pytest.raises(ValueError, match="duplicate"):
        list(read_questions(file))


def test_late_label_rejected_before_any_requests(tmp_path, monkeypatch):
    source = tmp_path / "items.jsonl"
    source.write_text(
        '{"question":"First question?"}\n'
        '{"question":"Second question?","ground_truth":"hidden"}\n'
    )
    monkeypatch.setattr(sys, "argv", ["run.py", "--input", str(source)])
    monkeypatch.setattr(run, "Pipeline", lambda *a: pytest.fail("initialized clients"))
    with pytest.raises(ValueError, match="line 2"):
        run.main()


def test_end_to_end_mock(monkeypatch):
    """Compare a decision to a non-polar question with the same last hop."""
    stages = []
    question = "Are both ports in the same country?"
    urls = {role: endpoint(role) for role in SERVICES}

    def request(session, method, url, **kwargs):
        role = SERVICES[urlsplit(url).port - 32701]
        if method.upper() == "GET":
            body = {"data": [{"id": role}]}
        elif role == "retriever":
            assert kwargs["json"]["query"] == question
            body = {
                "documents": [
                    {"title": "Ports", "text": "Both ports are in Italy.", "score": 1.0}
                ]
            }
        else:
            payload = kwargs["json"]
            assert isinstance(payload["seed"], int)
            stages.append((role, payload["seed"]))
            if role == "planner":
                content = f"<subquestions><subquestion>{question}</subquestion></subquestions>"
            elif role == "inspector":
                content = "<error_stage>none</error_stage>"
            elif payload["max_tokens"] == 256:
                content = "<answer>Italy</answer>"
            else:
                content = "<answer>yes</answer>"
            body = {"choices": [{"message": {"content": content}}]}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    pipeline = Pipeline(urls)
    verdict = pipeline.predict(question)
    assert verdict["answer"] == "yes" and not verdict["reviewed"]
    assert "boolean_verdict" in verdict["flags"]
    assert verdict["model_calls"] == len(stages)
    original = stages.copy()
    other = pipeline.predict("Which country contains both ports?")
    assert other["reviewed"] and other["answer"] == "Italy"
    no_review = Pipeline(urls, final_review=False).predict(
        "Which country contains both ports?"
    )
    assert not no_review["reviewed"] and no_review["answer"] == "yes"
    assert no_review["initial"] == "yes"
    assert no_review["model_calls"] == other["model_calls"] - 1
    stages.clear()
    assert pipeline.predict(question) == verdict
    assert stages == original


@pytest.mark.parametrize("limit", [None, 3, 4])
def test_missing_evidence_exhausts_only_requested_repairs(limit, monkeypatch):
    """The initial retrieval is separate from each post-answer repair."""
    roles = {endpoint(role): role for role in SERVICES}
    urls = {role: endpoint(role) for role in SERVICES}
    monkeypatch.setattr(
        run.algorithm1.VLLMClient, "_get_model_name", lambda self: roles[self.base_url]
    )
    queries = []

    class Retriever:
        def __init__(self, url):
            assert url == urls["retriever"]

        def retrieve(self, query, **kwargs):
            queries.append(query)
            return [{"title": "Ports", "text": "Port A is in Italy.", "score": 1.0}]

    def generate(client, messages, *, stage="recover", **kwargs):
        if stage == "plan":
            return "<subquestions><subquestion>Where is port A?</subquestion></subquestions>"
        if stage == "reflect_plan_retrieval":
            return "<error_stage>none</error_stage>"
        if stage == "reflect_execution":
            return (
                "<error_stage>reasoning</error_stage>"
                "<explanation>The needed fact is missing.</explanation>"
            )
        if stage == "rewrite_retrieval_query":
            return "<query>Port A country</query>"
        return "<answer>Italy</answer>"

    monkeypatch.setattr(run, "RetrieverClient", Retriever)
    monkeypatch.setattr(run.algorithm1.VLLMClient, "generate", generate)
    kwargs = {} if limit is None else {"posthoc_max_expansion": limit}
    pipeline = Pipeline(urls, **kwargs)
    result = pipeline.predict("Where is port A?")
    expected = 4 if limit is None else limit
    assert queries == ["Where is port A?"] + ["Port A country"] * expected
    assert result["retrievals"] == expected + 1
    assert run.OPTIONS["posthoc_max_expansion"] == 4
    assert run.OPTIONS["max_retrieval_expansion"] == 4


def test_invalid_repair_limit_before_connecting(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--question", "Where?", "--posthoc-max-expansion", "5"]
    )
    monkeypatch.setattr(
        run, "Pipeline", lambda *a, **k: pytest.fail("initialized clients")
    )
    with pytest.raises(SystemExit):
        run.main()


def test_mutually_exclusive_final_review_flags(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--question", "Where?", "--final-review", "--no-final-review"],
    )
    monkeypatch.setattr(
        run, "Pipeline", lambda *a, **k: pytest.fail("initialized clients")
    )
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
