"""Offline checks for optional Inspector annotation and SFT data preparation."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from scripts.inspector import annotate_with_judge as annotate
from scripts.inspector import compute_trajectory_outcomes as compute
from scripts.inspector import convert_to_sft_format as convert
from scripts.inspector import filter_top_quality as filtering
from scripts.inspector import prepare_sft_data as prepare
from scripts.inspector import sft_released, verify_data_format
from scripts.inspector.grpo_released import reward
from src.inspector.judge import client as judge
from src.inspector.prompts import ContextInspectionPrompt, ReasoningInspectionPrompt

ROOT = Path(__file__).resolve().parents[1]


def inspection(sid, reasoning=False):
    prompt = (ReasoningInspectionPrompt if reasoning else ContextInspectionPrompt)(
        max_docs=1, max_chars_per_doc=7
    )
    content = prompt.get_user_prompt(
        original_question=f"Question {sid}",
        subquestion="What is the city?",
        documents=[
            {"title": "Shown", "text": "Florence and hidden text"},
            {"title": "Hidden", "text": "Other passage"},
        ],
        extracted_answer="Florence",
        solver_response="Florence [99]",
    )
    return {
        "id": sid,
        "type": "execution" if reasoning else "plan_retrieval",
        "metadata": {
            "trace_id": sid,
            "model_error_stage": "none",
            "ground_truths": ["Italy"],
            "documents_full": [{"title": "Secret"}],
        },
        "messages": [
            {"role": "system", "content": prompt.get_system_prompt()},
            {"role": "user", "content": content},
            {
                "role": "assistant",
                "content": "<error_stage>none</error_stage>"
                "<explanation>OK</explanation>",
            },
        ],
    }


def reply(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def valid_reply(sid):
    return reply(json.dumps({"quality": "good", "reason": sid}))


@pytest.fixture
def api(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(judge, "OpenAI", factory)
    monkeypatch.setattr(judge, "_judge_cache", {})
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    return factory


def evaluate(rows, role="context_inspector"):
    outcomes = {row["id"]: {"exact_match": True} for row in rows}
    return judge.call_inspection_judge_batch(rows, outcomes, role)


def test_reverse_completion_mixed_cache_and_changed_evidence(api, monkeypatch):
    create = api.return_value.chat.completions.create

    def respond(**request):
        user = request["messages"][1]["content"]
        return valid_reply(user.split("Question: Question ")[1].splitlines()[0])

    create.side_effect = respond
    rows = [inspection(k) for k in ["one", "two", "three"]]
    monkeypatch.setattr(judge, "as_completed", lambda pending: reversed(list(pending)))
    assert evaluate(rows[1:2])[0]["reason"] == "two"
    for _ in range(2):
        assert [j["reason"] for j in evaluate(rows)] == ["one", "two", "three"]
    assert create.call_count == 3
    rows[0]["messages"][1]["content"] += " Changed"
    evaluate(rows)
    assert create.call_count == 4


@pytest.mark.parametrize("reasoning", [False, True])
def test_only_visible_evidence_and_no_final_reference(api, reasoning):
    row = inspection("item", reasoning)
    role = "reasoning_inspector" if reasoning else "context_inspector"
    create = api.return_value.chat.completions.create
    create.return_value = valid_reply("item")
    evaluate([row], role)
    user = create.call_args.kwargs["messages"][1]["content"]
    assert "[1] Shown: Florenc" in user
    assert all(t not in user for t in ("hidden text", "Hidden", "Secret", "Italy"))
    assert ("Florence [99]" in user) is reasoning
    stage = "reasoning" if reasoning else "retrieval"
    decision = (
        f"<error_stage>{stage}</error_stage>"
        "<explanation>[issue] Fix: see [999]</explanation>"
    )
    row["messages"][-1]["content"] = decision
    assert evaluate([row], role)[0]["source"] == "citation_check"
    create.assert_called_once()
    assert reward.stage_reward_score(decision, stage, row["type"]) == 1.2


def test_exhausted_retries_do_not_become_bad_labels_or_cached_results(api):
    create = api.return_value.chat.completions.create
    create.side_effect = [
        RuntimeError("unavailable"),
        reply("malformed"),
        reply('{"quality":"bad"}'),
        valid_reply("ok"),
    ]
    with pytest.raises(RuntimeError, match="failed.*unresolved"):
        evaluate([inspection("unresolved")])
    assert judge.get_judge_stats()["cache_size"] == 0
    assert evaluate([inspection("unresolved")])[0]["reason"] == "ok"
    assert create.call_count == 4


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def test_measured_annotation_filter_prepare_and_load(tmp_path, monkeypatch, api):
    def run(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        module.main()

    create = api.return_value.chat.completions.create
    create.side_effect = [reply("invalid"), valid_reply("recovered")]
    assert evaluate([inspection("retry")])[0]["reason"] == "recovered"
    create.side_effect = None
    create.return_value = valid_reply("checked")
    filtered = []
    for phase in ("context_inspector", "reasoning_inspector"):
        rows = [inspection(phase + k, phase == "reasoning_inspector") for k in "12"]
        traces = [
            {"id": row["id"], "ground_truths": ["Italy"], "final_answer": answer}
            for row, answer in zip(rows, ["Italy", "France"])
        ]
        raw = write(tmp_path / phase, *rows)
        trace_file = write(tmp_path / "traces", *traces)
        outcomes = tmp_path / "outcomes"
        run(compute, "--inspections", raw, "--traces", trace_file, "--output", outcomes)
        annotations = tmp_path / "annotations"
        run(
            annotate,
            "--inspections",
            raw,
            "--outcomes",
            outcomes,
            "--judge-url",
            "http://example.invalid/v1",
            "--output",
            annotations,
        )
        assert api.call_args.kwargs["base_url"] == "http://example.invalid/v1"
        filtered.append(tmp_path / (phase + " filtered"))
        run(
            filtering,
            "--annotated",
            annotations,
            "--output",
            filtered[-1],
            "--require-em1",
        )
        assert json.loads(filtered[-1].read_text())["id"] == phase + "1"

    output = tmp_path / "ms swift.jsonl"
    subprocess.run(
        ["bash", ROOT / "scripts/inspector/prepare_sft.sh", *filtered, output],
        cwd=tmp_path,
        check=True,
    )
    assert len(list(sft_released.read_messages(output))) == 2
    run(verify_data_format, "--file", output)
    preset = yaml.safe_load((ROOT / "cfg/inspector/sft.yaml").read_text())
    assert preset["dataset"] in (ROOT / "scripts/inspector/prepare_sft.sh").read_text()


def test_estimate_cannot_qualify_as_measured_success():
    item = dict(inspection("one"), outcome_source="estimated_match")
    with pytest.raises(ValueError, match="measured"):
        prepare.measured_success(item)


def test_direct_conversion_requires_an_error_explanation(tmp_path, monkeypatch):
    record = {"prompt": "Check", "context": "Query", "error_stage": "retrieval"}
    with pytest.raises(ValueError, match="explanation"):
        convert.convert_sample(record)
    source = write(tmp_path / "teacher", dict(record, reason="Missing entity"))
    dest = tmp_path / "sft"
    monkeypatch.setattr(
        sys, "argv", ["convert", "--input", source, "--output", str(dest)]
    )
    convert.main()
    assert "Missing entity" in next(sft_released.read_messages(dest))[-1]["content"]
    assert verify_data_format.verify_sample({"messages": [{}, {}, {}]}, 1)


def test_full_pipeline_from_timestamped_collection(tmp_path):
    """Exercise the real shell entry points against a stub SDK and no server."""
    work = tmp_path / "training"
    tools = work / "scripts" / "inspector"
    shutil.copytree(ROOT / "scripts" / "inspector", tools)
    (work / "src").symlink_to(ROOT / "src", target_is_directory=True)
    (tools / "start_judge_server.sh").write_text("exit 9\n")
    (work / "openai.py").write_text(
        """from types import SimpleNamespace as NS

class OpenAI:
    def __init__(self, **options):
        assert options["base_url"] == "http://stub.invalid/v1"
        self.chat = NS(completions=self)
    def create(self, **options):
        msg = NS(content='{"quality":"good","reason":"Pass"}')
        return NS(choices=[NS(message=msg)])
    def close(self):
        pass
"""
    )
    run = tmp_path / "collection 01"
    run.mkdir()
    traces = []
    for phase in ("context_inspector", "reasoning_inspector"):
        row = inspection(phase, phase == "reasoning_inspector")
        write(run / f"{phase}_raw.jsonl", row)
        traces.append(
            {"id": phase, "final_answer": "Italy", "ground_truths": ["Italy"]}
        )
    write(run / "full_traces.jsonl", *traces)
    subprocess.run(
        ["bash", tools / "run_full_pipeline.sh", run],
        cwd=work,
        check=True,
        timeout=30,
        env=dict(
            os.environ,
            PYTHONPATH=str(work) + os.pathsep + os.getenv("PYTHONPATH", ""),
            LOCAL_JUDGE_URL="http://stub.invalid/v1",
        ),
    )
    dataset = yaml.safe_load((ROOT / "cfg/inspector/sft.yaml").read_text())["dataset"]
    assert len(list(sft_released.read_messages(work / dataset))) == 2


def test_missing_visible_evidence_is_an_input_error(api):
    row = inspection("missing")
    row["messages"][1]["content"] = "No prompt record"
    with pytest.raises(ValueError, match="document block"):
        evaluate([row])
    api.assert_not_called()


def test_failed_and_mismatched_traces_are_not_outcomes(tmp_path):
    row = inspection("1")
    row["metadata"]["original_question"] = "First?"
    raw = write(tmp_path / "inspections", row)
    trace = {
        "question": "Second?",
        "id": "1",
        "ground_truths": ["Italy"],
        "final_answer": "Italy",
    }
    for record, error in [
        (trace, "disagree on question"),
        (dict(trace, error="server down"), "Failed trace"),
    ]:
        path = write(tmp_path / "trace", record)
        with pytest.raises(ValueError, match=error):
            compute.compute_outcomes_from_traces(path, raw)
