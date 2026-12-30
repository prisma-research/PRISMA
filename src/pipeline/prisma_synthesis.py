"""Selective final-answer review over retrieved hop passages (read-only Memory)."""

from __future__ import annotations

import re
import string
from collections.abc import Callable
from itertools import zip_longest

_ABSTAIN = re.compile(
    r"^(?:not (?:found|available|specified|provided|mentioned|given|stated|enough|"
    r"clear|explicitly\s+(?:stated|mentioned|provided|given|specified))|"
    r"unknown|unclear|unable to|"
    r"insufficient(?:\s+(?:information|evidence|data|context|details))?|"
    r"(?:cannot|can't|could not|couldn't)\s+(?:be\s+)?"
    r"(?:determined?|answer(?:ed)?|find|found|verify|verified|tell|confirm(?:ed)?|"
    r"identify|identified|establish(?:ed)?)|"
    r"no (?:answer|information|evidence|mention|data|record|"
    r"specific\s+(?:answer|information|name|date))|"
    r"none (?:found|provided|mentioned|specified|available|given|"
    r"of the (?:passages?|documents?))|"
    r"unanswerable|n/a|"
    r"i (?:do not|don't|cannot|can't) (?:know|determine|find|answer|tell)|"
    r"(?:the )?(?:provided |given )?"
    r"(?:passages?|documents?|context|text|evidence|sources?) "
    r"(?:do|does) not (?:mention|provide|specify|state|contain|include|give|indicate)|"
    r"there is no (?:information|evidence|mention|answer|data)|"
    r"it is (?:not clear|unclear|unknown|not known|not specified|not mentioned|"
    r"not stated|not provided|not given|not found|not determined|"
    r"impossible to (?:determine|know|tell|answer)))\b",
    re.I,
)


def missing(answer: str) -> bool:
    """Recognize missing answers without rejecting short dates or names."""
    return not answer.strip() or bool(_ABSTAIN.match(answer.strip()))


def _hop_evidence(hop: dict) -> list[str]:
    batches = [b["documents"] for b in hop.get("retrieval_traces", [])]
    repairs = hop.get("posthoc_retrieval_trace") or {}
    batches.extend(b["new_docs"] for b in repairs.get("attempts", []))
    # Ranks within a query are comparable, reranker magnitudes across rewrites
    # need not be. Interleave the original search and each subsequent attempt.
    unique = {}
    for ranks in zip_longest(*batches):
        for doc in ranks:
            if not doc:
                continue
            title = doc.get("title", "").strip()
            body = doc.get("text", doc.get("contents", "")).strip()
            if body:
                unique.setdefault(f"{title}: {body}"[:850], None)
    return list(unique)


def context(question: str, hops: list[dict]) -> dict:
    """Expose only model predictions and already retrieved passages to decoding."""
    groups = [_hop_evidence(h) for h in hops]
    passages = {}
    # Reserve slots for each bridge and give the last hop twice the weight.
    last = groups[-1] if groups else []
    for rank in range(20):
        for seq in groups[:-1]:
            if rank < min(4, len(seq)):
                passages.setdefault(seq[rank], None)
        for text in last[2 * rank : 2 * rank + 2]:
            passages.setdefault(text, None)
        if len(passages) >= 16:
            break
    steps = [
        (
            h.get("current_subquestion") or h.get("original_subquestion") or "",
            h["answer_selection"].get("final_answer") or "",
        )
        for h in hops
    ]
    return {"question": question, "steps": steps, "passages": list(passages)[:16]}


def messages(item: dict, mode: str) -> list[dict]:
    """Construct the joint evidence consolidation prompt over retrieved hop passages."""
    if mode not in ("chain", "fresh"):
        raise ValueError(mode)
    system = (
        "Answer a multi-hop Wikipedia question. Identify the bridge entities, "
        "check which person, place or event is being asked about and resolve "
        "the final relation. Passages and suggested answers may be misleading. "
        "Prioritize evidence that satisfies the entire question. "
        "Give the most likely specific answer even if a passage is incomplete. "
        "Use <reasoning>brief evidence in at most 60 words</reasoning> then "
        "<answer>short answer</answer>. In the answer give only a single name, "
        "number, date or short phrase. Use the exact name in the passage. "
        "For a year question give the year alone. No explanation in the answer."
    )
    chain = ""
    if mode == "chain":
        hints = [
            f"{i}. {q} => {a if not missing(a) else '[unresolved]'}"
            for i, (q, a) in enumerate(item["steps"], 1)
        ]
        chain = "Tentative steps (verify against the passages)\n" + "\n".join(hints)
    docs = "\n".join(f"[{i}] {d}" for i, d in enumerate(item["passages"], 1))
    question = item["question"]
    user = (
        f"Question: {question}\n{chain}\nWikipedia passages\n{docs}\n"
        f"Answer the original question: {question}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract(text: str) -> str:
    """Reject incomplete or ambiguous responses instead of treating them as spans."""
    found = re.findall(r"<answer>(.*?)</answer>", text, re.I | re.S)
    return found[0].strip() if len(found) == 1 else ""


# Match the offline scorer, including spaces for punctuation and article removal.
_PUNCTUATION = str.maketrans({c: " " for c in string.punctuation + "´"})
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_REFUSAL = re.compile(
    r"not found|cannot |unknown|no information|not specified|unable|"
    r"not mention|not provided|unclear|insufficient",
    re.IGNORECASE,
)
_DOCUMENTS = re.compile(r"<documents>(.*?)</documents>", re.DOTALL)
_YES_NO = re.compile(r"(?:yes|no)[.!?]?", re.I)
_AUXILIARY = re.compile(
    r"^\s*(?:am|is|are|was|were|do|does|did|has|have|had|can|could|may|"
    r"might|must|should|shall|will|would)\b",
    re.I,
)
_ALTERNATIVE = re.compile(r"\bor\b", re.I)

# Risk flag sets controlling when selective final-answer review triggers.
SPAN_ONLY = frozenset({"empty_plan", "refusal", "no_span"})
CORE = SPAN_ONLY | {"repeated", "rewritten", "exhausted"}
WIDE = CORE | {"long_answer", "yes_no", "prior_refusal", "single_step"}


def normalize(text: str) -> str:
    """Normalize an answer for comparison."""
    cleaned = (text or "").lower().translate(_PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", cleaned).split())


def _refused(answer: str) -> bool:
    return not answer.strip() or bool(_REFUSAL.search(answer))


def _documents(hop: dict) -> str:
    """Find the context of the chosen answer, excluding feedback and questions."""
    choice = (hop.get("answer_selection") or {}).get("choice")
    if choice == "B" and hop.get("retry_trace"):
        call = hop["retry_trace"]
    else:
        attempts = (hop.get("posthoc_retrieval_trace") or {}).get("attempts") or []
        call = (attempts[-1] if attempts else hop).get("execution_trace") or {}
    match = _DOCUMENTS.search(call.get("user_prompt") or "")
    return match.group(1) if match else ""


def is_verdict(question: str, answer: str) -> bool:
    """Recognize a short Boolean decision on a direct English yes/no question.

    Keep explicit alternatives such as 'Was it ... or ...?' reviewable.
    A stray 'Yes' to 'Which city ...?' also needs normal span recovery.
    """
    return bool(
        _YES_NO.fullmatch(answer.strip())
        and _AUXILIARY.match(question)
        and not _ALTERNATIVE.search(question)
    )


def risk(hops: list[dict], question: str = "") -> list[str]:
    """Return deterministic warning labels for the final answer in an evidence chain.

    No external data or fields from the top-level evaluation record are needed.
    Cached answers have no local document context, so they get a separate flag.
    """
    if not hops:
        return ["empty_plan"]
    last = hops[-1]
    answers = [
        (hop.get("answer_selection") or {}).get("final_answer") or "" for hop in hops
    ]
    answer = answers[-1].strip()
    normalized = normalize(answer)
    reasons = []
    verdict = is_verdict(question, answer)
    if verdict:
        reasons.append("boolean_verdict")
    if _refused(answer):
        reasons.append("refusal")
    if (last.get("answer_selection") or {}).get("choice") == "memory_cache":
        reasons.append("cached")
    elif not verdict and (
        not normalized or f" {normalized} " not in f" {normalize(_documents(last))} "
    ):
        reasons.append("no_span")
    if normalized and any(normalize(a) == normalized for a in answers[:-1]):
        reasons.append("repeated")
    if last.get("subquestion_rewrite_trace"):
        reasons.append("rewritten")
    if (last.get("doc_selection") or {}).get("strategy") == "earliest":
        reasons.append("exhausted")
    if len(answer.split()) >= 8:
        reasons.append("long_answer")
    if normalized in {"yes", "no"}:
        reasons.append("yes_no")
    if any(_refused(a) for a in answers[:-1]):
        reasons.append("prior_refusal")
    if len(hops) == 1:
        reasons.append("single_step")
    return reasons


def recover(
    question: str,
    hops: list[dict],
    generate: Callable[..., str],
) -> dict:
    """Use the Solver client once if a completed chain needs review.

    Invoke after the final hop and before scoring. Only the selected hop
    answers are eligible for Memory. This review never updates them.
    """
    initial = (hops[-1]["answer_selection"].get("final_answer") or "") if hops else ""
    flags = risk(hops, question)
    # The optional extractor asks for a passage span. A comparison can imply
    # a verdict without containing that word, even after a retrieval retry.
    called = "boolean_verdict" not in flags and bool(CORE.intersection(flags))
    result = dict(initial=initial, answer=initial, flags=flags, called=called)
    if called:
        chat = messages(context(question, hops), "chain")
        response = generate(chat, temperature=0.0, top_p=1.0, max_tokens=256)
        candidate = extract(response)
        result["response"] = response
        if not missing(candidate):
            result["answer"] = candidate
    return result
