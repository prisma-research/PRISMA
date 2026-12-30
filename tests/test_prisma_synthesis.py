"""Focused tests of the optional final synthesis step."""

import copy
from unittest.mock import Mock

import pytest

from src.pipeline.prisma_synthesis import context, recover, risk


def hop(answer, text="Paris is in France"):
    return {
        "current_subquestion": "Which city?",
        "answer_selection": {"final_answer": answer, "choice": "original"},
        "execution_trace": {"user_prompt": f"<documents>{text}</documents>"},
        "retrieval_traces": [{"documents": [{"title": "France", "text": text}]}],
    }


def test_supported_original_bypasses_solver():
    client = Mock()
    out = recover("Which city?", [hop("Paris")], client)
    assert not out["called"] and out["answer"] == "Paris"
    client.assert_not_called()


def test_repeated_bridge_is_reviewed_without_cache_edits():
    hops = [hop("Paris"), hop("Paris")]
    old = copy.deepcopy(hops)
    client = Mock(return_value="<reasoning>Evidence</reasoning><answer>France</answer>")
    out = recover("Which country?", hops, client)
    assert hops == old and out["answer"] == "France"
    assert "repeated" in out["flags"] and client.call_count == 1
    assert "Which country?" in client.call_args.args[0][1]["content"]


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "<answer>unknown</answer>",
        "<answer>Unable to determine</answer>",
        "<answer>Unclear from the passages</answer>",
        "<answer>Cannot answer from the documents</answer>",
        "<answer>Can't verify</answer>",
        "<answer>I don't know</answer>",
        "<answer>The passages do not mention the founder</answer>",
        "<answer>None of the passages provide this</answer>",
        "<answer>Not explicitly stated</answer>",
        "<answer>There is no information available</answer>",
        "<answer>Insufficient context</answer>",
        "<answer>A</answer><answer>B</answer>",
    ],
)
def test_bad_response_keeps_original(reply):
    out = recover("Where?", [hop("Berlin")], Mock(return_value=reply))
    assert out["called"] and out["answer"] == "Berlin"


@pytest.mark.parametrize(
    "valid_answer",
    [
        "The Unknown Soldier",
        "No Country for Old Men",
        "Notorious",
        "It is not possible for foreigners to go to/from Myanmar by sea or river.",
    ],
)
def test_valid_answers_are_not_treated_as_abstentions(valid_answer):
    out = recover(
        "Which work?",
        [hop("Not found in documents")],
        Mock(return_value=f"<answer>{valid_answer}</answer>"),
    )
    assert out["called"] and out["answer"] == valid_answer


def test_cache_hit_without_passages_is_not_missing_evidence():
    row = hop("Paris")
    row["execution_trace"] = None
    row["answer_selection"]["choice"] = "memory_cache"
    assert not recover("Where?", [row], Mock())["called"]


def test_empty_plan_and_real_retry():
    assert (
        recover("Where?", [], Mock(return_value="<answer>Paris</answer>"))["answer"]
        == "Paris"
    )
    row = hop("Madrid")
    row["answer_selection"]["choice"] = "B"
    row["retry_trace"] = {"user_prompt": "<documents>Madrid is in Spain</documents>"}
    assert "no_span" not in risk([row])


def test_interleaving_keeps_expanded_passages_and_deduplicates():
    row = hop("Paris")
    row["retrieval_traces"].extend(
        [
            {"documents": [{"title": "River", "text": "Seine"}]},
            row["retrieval_traces"][0],
        ]
    )
    assert context("Which city?", [row])["passages"] == [
        "France: Paris is in France",
        "River: Seine",
    ]


@pytest.mark.parametrize(
    "question,answer",
    [
        ("Are the two ports in the same country?", "Yes"),
        ("Did both ships depart on Monday?", " no. "),
        ("  WERE both authors born before 1930?", "YES!"),
        ("Has the park ever been closed?", "No"),
    ],
)
def test_no_literal_evidence_required_for_verdict(question, answer):
    rows = [hop(answer), hop(answer)]
    rows[-1]["subquestion_rewrite_trace"] = {"query": "revised query"}
    rows[-1]["doc_selection"] = {"strategy": "earliest"}
    before = copy.deepcopy(rows)
    generate = Mock(side_effect=AssertionError("unexpected final review"))
    result = recover(question, rows, generate)
    assert result["answer"] == answer and not result["called"]
    assert "boolean_verdict" in result["flags"]
    assert "no_span" not in result["flags"]
    assert {"repeated", "rewritten", "exhausted"} <= set(result["flags"])
    assert rows == before
    generate.assert_not_called()


@pytest.mark.parametrize(
    "question,initial",
    [
        ("Which city is the capital?", "Yes"),
        ("Was the capital London or Paris?", "No"),
        ("Is this the capital?", "No information"),
        ("Are both cities in France?", "unknown"),
        ("Are both cities in France?", "Yes and no"),
        ("Is this a town?", ""),
    ],
)
def test_recovery_remains_available(question, initial):
    client = Mock(return_value="<answer>Paris</answer>")
    result = recover(question, [hop(initial, "Other evidence")], client)
    assert result["called"] and result["answer"] == "Paris"
    assert "boolean_verdict" not in result["flags"]
    client.assert_called_once()
