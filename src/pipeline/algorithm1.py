"""Question-only execution of PRISMA with HTTP model and retrieval services."""

from __future__ import annotations

from datetime import datetime
import re
import string
import time
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Protocol

import requests

from src.executor.extracts import extract_answer
from src.planner.extracts import extract_reasoning, extract_subquestions
from src.preprocess.prompts.executor import ExecutorPrompt as SolverPrompt
from src.preprocess.prompts.planner import PlannerPrompt
from src.reflector.prompts.execution_reflection_v23 import ExecutionReflectionV23Prompt
from src.reflector.prompts.plan_retrieval_reflection_v23 import (
    PlanRetrievalReflectionV23Prompt,
)
from src.retriever.client import RetrieverClient


class MemoryCache(Protocol):
    """Optional external cache interface. Standard inference runs without it."""

    def lookup(self, question: str) -> Optional[dict]: ...

    def store(self, question: str, answer: str, step: int) -> None: ...


class VLLMClient:
    """OpenAI-compatible client for vLLM servers."""

    def __init__(self, base_url: str, model_name: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.seed_for: Optional[Callable[[str], int]] = None
        if model_name is None:
            self.model_name = self._get_model_name()
        else:
            self.model_name = model_name

    def _get_model_name(self) -> str:
        try:
            resp = self.session.get(f"{self.base_url}/v1/models", timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("data"):
                    return data["data"][0]["id"]
        except Exception:
            pass
        return "default"

    def check_health(self) -> bool:
        try:
            resp = self.session.get(f"{self.base_url}/v1/models", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        messages: List[Dict],
        *,
        stage: str = "recover",
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

        if self.seed_for is not None:
            payload["seed"] = self.seed_for(stage)

        last_error: Optional[Exception] = None
        delay = retry_delay
        for attempt in range(max_retries):
            try:
                resp = self.session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=180,
                )
                resp.raise_for_status()
                result = resp.json()
                return result["choices"][0]["message"]["content"].strip()
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    delay *= 2
        raise last_error  # type: ignore[misc]


# ==========================================
# Answer normalization
# ==========================================


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def handle_punc(text: str) -> str:
        exclude = set(string.punctuation + "".join(["'", "'", "´", "`"]))
        return "".join(ch if ch not in exclude else " " for ch in text)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(handle_punc(lower(s or "")))).strip()


# General answer heuristics
# ==========================================


REJECTION_KEYWORDS = [
    "cannot be determined",
    "not specified",
    "not provided",
    "no information",
    "cannot determine",
    "unable to determine",
    "not mentioned",
    "not clear",
    "unclear",
    "insufficient",
    "does not provide",
    "does not mention",
    "does not specify",
    "not available",
    "not stated",
    "cannot find",
    "not found",
    "not found in the documents",
    "not in the documents",
    "not in the provided documents",
    "not supported",
    "no evidence",
    "no clear evidence",
    "cannot answer",
    "cannot be answered",
    "no relevant",
    "unknown",
    "n/a",
]


def is_rejection(answer: str) -> bool:
    if not answer:
        return True
    a = answer.lower().strip()
    if len(a) < 3:
        return True
    return any(k in a for k in REJECTION_KEYWORDS)


def is_specific_entity(answer: str) -> bool:
    if not answer or is_rejection(answer):
        return False
    answer_clean = answer.strip()
    if answer_clean.lower() in {"none", "unknown", "n/a", "null", "na", "nil"}:
        return False
    words = answer_clean.split()
    if any(w[:1].isupper() for w in words if w):
        return True
    if any(c.isdigit() for c in answer_clean):
        return True
    if len(answer_clean) > 20:
        return True
    return False


def answer_supported(answer: str, documents: List[Dict]) -> bool:
    if not answer or is_rejection(answer):
        return False
    a = normalize_answer(answer)
    if not a:
        return False
    for d in documents or []:
        title = normalize_answer(d.get("title", "") or "")
        text = normalize_answer(
            d.get("text", d.get("contents", d.get("paragraph_text", ""))) or ""
        )
        if a in title or a in text:
            return True
    return False


QUESTION_STOPWORDS = {
    "what",
    "which",
    "who",
    "when",
    "where",
    "how",
    "name",
    "names",
    "list",
    "identify",
    "give",
    "provide",
    "is",
    "are",
    "was",
    "were",
    "the",
    "a",
    "an",
    "of",
    "for",
    "in",
    "on",
    "at",
    "and",
    "or",
}

CAP_ENTITY_RE = re.compile(
    r"(?:[A-Z][A-Za-z0-9&'.-]*)(?:\s+(?:[A-Z][A-Za-z0-9&'.-]*))*"
)

MULTI_ANSWER_HINTS = [
    "list",
    "names of",
    "name all",
    "what are",
    "which are",
    "who are",
    "give the names",
    "provide the names",
    "identify the",
    "both",
    "each of",
    "respectively",
    "either",
    "all of",
]

MONTH_NAMES = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}

NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
}

DATE_HINTS = ["when", "year", "date"]
NUMBER_HINTS = [
    "how many",
    "number of",
    "count",
    "population",
    "age",
    "total",
    "percentage",
    "percent",
    "ratio",
    "score",
    "amount",
]


def extract_key_terms(question: str) -> List[str]:
    terms: List[str] = []
    seen = set()
    for match in CAP_ENTITY_RE.finditer(question or ""):
        term = match.group(0).strip()
        term_l = term.lower()
        if term_l in QUESTION_STOPWORDS or len(term) < 2:
            continue
        if term not in seen:
            seen.add(term)
            terms.append(term)
    for token in re.findall(r"\b[\w-]*\d[\w-]*\b", question or ""):
        if token not in seen:
            seen.add(token)
            terms.append(token)
    return terms


def docs_mention_key_terms(question: str, documents: List[Dict]) -> bool:
    terms = extract_key_terms(question)
    if not terms:
        return False
    norm_terms = [normalize_answer(t) for t in terms if normalize_answer(t)]
    if not norm_terms:
        return False
    for d in documents or []:
        title = normalize_answer(d.get("title", "") or "")
        text = normalize_answer(
            d.get("text", d.get("contents", d.get("paragraph_text", ""))) or ""
        )
        if any(t in title or t in text for t in norm_terms):
            return True
    return False


def answer_supported_with_binding(
    answer: str, question: str, documents: List[Dict]
) -> bool:
    if not answer or is_rejection(answer):
        return False
    a = normalize_answer(answer)
    if not a:
        return False
    terms = extract_key_terms(question)
    if not terms:
        return answer_supported(answer, documents)
    norm_terms = [normalize_answer(t) for t in terms if normalize_answer(t)]
    if not norm_terms:
        return answer_supported(answer, documents)
    for d in documents or []:
        title = normalize_answer(d.get("title", "") or "")
        text = normalize_answer(
            d.get("text", d.get("contents", d.get("paragraph_text", ""))) or ""
        )
        if a in title or a in text:
            if any(t in title or t in text for t in norm_terms):
                return True
    return False


def answer_binding_mismatch(answer: str, question: str, documents: List[Dict]) -> bool:
    if not answer_supported(answer, documents):
        return False
    terms = extract_key_terms(question)
    if not terms:
        return False
    return not answer_supported_with_binding(answer, question, documents)


def expects_multiple_answers(question: str) -> bool:
    q = (question or "").lower()
    return any(h in q for h in MULTI_ANSWER_HINTS)


def answer_looks_like_list(answer: str) -> bool:
    if not answer:
        return False
    a = answer.strip()
    a_l = a.lower()
    if " and " in a_l or " or " in a_l:
        return True
    if ";" in a or "\n" in a:
        return True
    if " / " in a or " | " in a:
        return True
    if a.count(",") >= 2:
        return True
    return False


def expects_date(question: str) -> bool:
    q = (question or "").lower()
    return any(h in q for h in DATE_HINTS)


def answer_has_date(answer: str) -> bool:
    if not answer:
        return False
    a = answer.lower()
    if any(m in a for m in MONTH_NAMES):
        return True
    if re.search(r"\b\d{3,4}\b", a):
        return True
    if re.search(r"\b(?:bc|bce|ad|ce)\b", a):
        return True
    return False


def expects_number(question: str) -> bool:
    q = (question or "").lower()
    return any(h in q for h in NUMBER_HINTS)


def answer_has_number(answer: str) -> bool:
    if not answer:
        return False
    a = answer.lower()
    if re.search(r"\d", a):
        return True
    tokens = re.findall(r"\b[a-z]+\b", a)
    return any(t in NUMBER_WORDS for t in tokens)


MISSING_EVIDENCE_HINTS = [
    "not in the documents",
    "not found in the documents",
    "not present in the documents",
    "not supported by the documents",
    "documents do not mention",
    "documents don't mention",
    "no document mentions",
    "no evidence",
    "missing retrieval evidence",
    "the needed fact is missing",
    "the required fact is missing",
]


def looks_like_missing_evidence(explanation: str) -> bool:
    e = (explanation or "").lower()
    return any(h in e for h in MISSING_EVIDENCE_HINTS)


def detect_execution_guard(
    question: str, answer: str, documents: List[Dict]
) -> Optional[Dict]:
    if not documents:
        return None
    if is_rejection(answer):
        if docs_mention_key_terms(question, documents):
            return {
                "error_stage": "reasoning",
                "explanation": "Answer refuses, but the documents mention the key entity/constraint. Retry with explicit evidence.",
                "reason": "refusal_with_entity",
            }
        return None
    if expects_date(question) and not answer_has_date(answer):
        return {
            "error_stage": "reasoning",
            "explanation": "Answer type mismatch: the question expects a date/year.",
            "reason": "type_date",
        }
    if expects_number(question) and not answer_has_number(answer):
        return {
            "error_stage": "reasoning",
            "explanation": "Answer type mismatch: the question expects a number.",
            "reason": "type_number",
        }
    if answer_binding_mismatch(answer, question, documents):
        return {
            "error_stage": "reasoning",
            "explanation": "Answer appears in the documents but is not linked to the asked entity/constraint.",
            "reason": "binding_mismatch",
        }
    if not answer_supported(answer, documents) and is_specific_entity(answer):
        return {
            "error_stage": "reasoning",
            "explanation": "Answer is not explicitly supported by the documents.",
            "reason": "unsupported",
        }
    if answer_looks_like_list(answer) and not expects_multiple_answers(question):
        return {
            "error_stage": "extraction",
            "explanation": "Answer lists multiple items; return a single minimal answer.",
            "reason": "list_extraction",
        }
    return None


def _answer_quality_score_for_extraction(answer: str) -> float:
    """
    Heuristic score for extraction-quality (higher is better).
    Used only for choosing between two candidates after an extraction error.
    """
    if not answer:
        return -1e9
    ans = answer.strip()
    ans_l = ans.lower()
    score = 0.0
    if is_rejection(ans):
        score -= 5.0
    if is_specific_entity(ans):
        score += 1.5
    # prefer concise
    score -= min(len(ans), 200) / 60.0
    # penalize list-y / multi-entity / commentary answers (hurts EM)
    if " and " in ans_l or ";" in ans or "|" in ans:
        score -= 0.8
    if ans.count(",") >= 2:
        score -= 0.6
    if "\n" in ans:
        score -= 0.6
    return score


def compare_answers(
    original: str,
    new: str,
    question: str,
    documents: List[Dict],
    error_type: str,
    error_explanation: str,
) -> str:
    """
    Conservative selection:
    - Only replace a rejection with a supported non-rejection.
    - Never replace a specific supported answer with a rejection.
    - Prefer the answer that is explicitly supported by docs when only one is.
    - Prefer answers supported WITH the correct entity binding.
    - For extraction errors, prefer the more minimal / cleaner answer.
    - For reasoning errors, prefer a supported non-rejection when available.
    """
    orig_is_rejection = is_rejection(original)
    new_is_rejection = is_rejection(new)
    orig_is_specific = is_specific_entity(original)

    orig_bound = answer_supported_with_binding(original, question, documents)
    new_bound = answer_supported_with_binding(new, question, documents)

    orig_sup = answer_supported(original, documents)
    new_sup = answer_supported(new, documents)

    if orig_is_rejection:
        if new_is_rejection:
            return "A"
        return "B" if new_sup else "A"

    if new_is_rejection:
        if orig_sup or orig_is_specific:
            return "A"
        if looks_like_missing_evidence(error_explanation) and not orig_sup:
            return "B"
        return "A"

    # Truncation guard: a retry that is just a TRUNCATED substring of a
    # supported original is almost always information loss (e.g.
    # 'Sir Robert Peel, 1st Baronet' -> 'Sir Robert Peel'). Shorter spans match docs
    # more easily and get falsely judged "more bound". Keep the fuller original —
    # except for extraction errors, where minimizing IS the goal.
    if error_type != "extraction" and not new_is_rejection:
        _no = re.sub(r"[^a-z0-9 ]", "", (original or "").lower()).strip()
        _nn = re.sub(r"[^a-z0-9 ]", "", (new or "").lower()).strip()
        if (
            _nn
            and _no
            and _nn in _no
            and len(_nn) < len(_no)
            and (orig_sup or orig_bound)
        ):
            return "A"

    if orig_bound and not new_bound:
        return "A"
    if new_bound and not orig_bound:
        return "B"

    if orig_sup and not new_sup:
        return "A"
    if new_sup and not orig_sup:
        return "B"

    if error_type == "reasoning" and (new_bound or new_sup) and not new_is_rejection:
        return "B"

    if error_type == "extraction":
        return (
            "B"
            if _answer_quality_score_for_extraction(new)
            > _answer_quality_score_for_extraction(original)
            else "A"
        )

    if looks_like_missing_evidence(error_explanation) and not new_sup and orig_sup:
        return "A"

    # Default: be conservative for reasoning errors (do no harm)
    return "A"


# ==========================================
# Reflection extractors
# ==========================================


def extract_plan_retrieval_reflection(response: str) -> Dict:
    error_stage_match = re.search(
        r"<error_stage>\s*(.*?)\s*</error_stage>", response, re.DOTALL
    )
    explanation_match = re.search(
        r"<explanation>\s*(.*?)\s*</explanation>", response, re.DOTALL
    )
    error_stage = (
        error_stage_match.group(1).strip().lower() if error_stage_match else "none"
    )
    explanation = explanation_match.group(1).strip() if explanation_match else ""
    if error_stage not in ["none", "subquestion", "retrieval"]:
        error_stage = "none"
    return {
        "error_stage": error_stage,
        "explanation": explanation,
        "has_error": error_stage != "none",
    }


def extract_execution_reflection(response: str) -> Dict:
    error_stage_match = re.search(
        r"<error_stage>\s*(.*?)\s*</error_stage>", response, re.DOTALL
    )
    explanation_match = re.search(
        r"<explanation>\s*(.*?)\s*</explanation>", response, re.DOTALL
    )
    error_stage = (
        error_stage_match.group(1).strip().lower() if error_stage_match else "none"
    )
    explanation = explanation_match.group(1).strip() if explanation_match else ""
    if error_stage not in ["none", "reasoning", "extraction"]:
        error_stage = "none"
    return {
        "error_stage": error_stage,
        "explanation": explanation,
        "has_error": error_stage != "none",
    }


def extract_rewritten_query(response: str) -> str:
    match = re.search(r"<query>\s*(.*?)\s*</query>", response, re.DOTALL)
    return match.group(1).strip() if match else ""


def extract_rewritten_subquestion(response: str) -> str:
    match = re.search(r"<subquestion>\s*(.*?)\s*</subquestion>", response, re.DOTALL)
    return match.group(1).strip() if match else ""


# ==========================================
# Helpers
# ==========================================


def _anti_hallucination_prefix(doc_count: int) -> str:
    return f"""IMPORTANT: You have access to EXACTLY {doc_count} documents, numbered [1] through [{doc_count}].
Do NOT reference any document number outside this range.
If the information is not in these documents, say it is not found in the documents rather than making up facts.

"""


def _doc_key(doc: Dict) -> str:
    if doc.get("doc_id") is not None:
        return f"doc_id:{doc.get('doc_id')}"
    title = (doc.get("title") or "").strip()
    text = (
        doc.get("text", doc.get("contents", doc.get("paragraph_text", ""))) or ""
    ).strip()
    return f"title:{title}__{text[:80]}"


def _dedupe_docs(docs: List[Dict], max_docs: Optional[int]) -> List[Dict]:
    unique = []
    seen = set()
    for d in docs:
        k = _doc_key(d)
        if k in seen:
            continue
        seen.add(k)
        unique.append(d)
        if max_docs and len(unique) >= max_docs:
            break
    return unique


def select_newest_docs(
    batches: List[List[Dict]], max_docs: Optional[int]
) -> List[Dict]:
    combined = []
    for batch in reversed(batches):
        combined.extend(batch)
    return _dedupe_docs(combined, max_docs)


def select_earliest_docs(
    batches: List[List[Dict]], max_docs: Optional[int]
) -> List[Dict]:
    if not batches:
        return []
    return _dedupe_docs(batches[0], max_docs)


def replace_answer_placeholders(text: str, answers: List[str]) -> str:
    result = text
    for i, answer in enumerate(answers):
        for placeholder in [
            f"[ANSWER_{i + 1}]",
            f"[Answer{i + 1}]",
            f"[answer_{i + 1}]",
        ]:
            result = result.replace(placeholder, answer)
    return result


_PLACEHOLDER_RE = re.compile(r"\[ANSWER_(\d+)\]", re.IGNORECASE)


def find_placeholder_indices(text: str) -> List[int]:
    return [int(m.group(1)) for m in _PLACEHOLDER_RE.finditer(text or "")]


def uses_rejected_answer(text: str, answers: List[str]) -> bool:
    lowered = (text or "").lower()
    for idx in find_placeholder_indices(text):
        if 0 < idx <= len(answers) and is_rejection(answers[idx - 1]):
            return True
    for ans in answers:
        if is_rejection(ans) and ans and ans.lower() in lowered:
            return True
    return False


# ==========================================
# vLLM client
# ==========================================


class VLLMReflectionTesterV23:
    def __init__(
        self,
        planner_url: str,
        executor_url: str,
        reflection_url: str,
        *,
        context_inspector_max_docs: int,
        reasoning_inspector_max_docs: int,
        ref_max_chars: int,
    ):
        self.meter = SimpleNamespace(step=0)
        self.planner_client = VLLMClient(planner_url)
        self.executor_client = VLLMClient(executor_url)
        self.reflection_client = VLLMClient(reflection_url)

        self.planner_prompt = PlannerPrompt()
        self.solver_prompt = SolverPrompt()
        self.plan_retrieval_reflection_prompt = PlanRetrievalReflectionV23Prompt(
            max_docs=context_inspector_max_docs, max_chars_per_doc=ref_max_chars
        )
        self.execution_reflection_prompt = ExecutionReflectionV23Prompt(
            max_docs=reasoning_inspector_max_docs, max_chars_per_doc=ref_max_chars
        )

    def check_health(self) -> Dict[str, bool]:
        return {
            "planner": self.planner_client.check_health(),
            "executor": self.executor_client.check_health(),
            "reflection": self.reflection_client.check_health(),
        }

    def plan(self, question: str) -> Dict:
        system_prompt = self.planner_prompt.get_system_prompt()
        user_prompt = self.planner_prompt.get_user_prompt(question=question)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.planner_client.generate(
            messages, stage="plan", max_tokens=1024, temperature=0.0, top_p=1.0
        )
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "reasoning": extract_reasoning(response),
            "subquestions": extract_subquestions(response),
        }

    def execute(self, question: str, documents: List[Dict]) -> Dict:
        system_prompt = self.solver_prompt.get_system_prompt()
        base_user_prompt = self.solver_prompt.get_user_prompt(
            question=question, documents=documents
        )
        user_prompt = _anti_hallucination_prefix(len(documents)) + base_user_prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.executor_client.generate(
            messages, stage="execute", max_tokens=512, temperature=0.7, top_p=0.9
        )
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "answer": extract_answer(response),
        }

    def execute_with_error_feedback(
        self,
        question: str,
        documents: List[Dict],
        error_type: str,
        error_explanation: str,
        previous_response: str,
    ) -> Dict:
        system_prompt = self.solver_prompt.get_system_prompt()
        base_user_prompt = self.solver_prompt.get_user_prompt(
            question=question, documents=documents
        )
        error_feedback = f"""
=== REFLECTION FEEDBACK ===
Your previous answer has been reviewed and found to have an issue.

Error Type: {error_type.upper()}
Error Explanation: {error_explanation}

Your Previous Response:
{previous_response}

=== INSTRUCTION ===
Please carefully re-read the documents and the question.
Address the issue mentioned above and provide a CORRECTED answer.
Constraints:
- Use ONLY the provided documents.
- Cite only valid document numbers within [1..{len(documents)}] in <sources>.
- Output in the required XML format and keep <answer> minimal.
- Only answer "Not found in the documents" if the documents are empty OR none mention the key entity or requested attribute.
- Ensure the answer is explicitly linked to the correct entity/constraint in the question.
- If multiple candidates appear, pick the one that matches the question constraints.
- Do NOT list multiple items unless the question explicitly asks for multiple answers.
- Otherwise provide the best supported minimal answer without guessing.
"""
        user_prompt = (
            _anti_hallucination_prefix(len(documents))
            + f"{base_user_prompt}\n{error_feedback}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.executor_client.generate(
            messages,
            stage="execute_with_error_feedback",
            max_tokens=512,
            temperature=0.7,
            top_p=0.9,
        )
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "answer": extract_answer(response),
            "error_type": error_type,
            "error_explanation": error_explanation,
        }

    def reflect_plan_retrieval(
        self,
        original_question: str,
        subquestion: str,
        documents: List[Dict],
        subquestion_index: int,
        previous_answers: List[str],
    ) -> Dict:
        system_prompt = self.plan_retrieval_reflection_prompt.get_system_prompt()
        user_prompt = self.plan_retrieval_reflection_prompt.get_user_prompt(
            original_question=original_question,
            subquestion=subquestion,
            subquestion_index=subquestion_index,
            documents=documents,
            previous_answers=previous_answers,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.reflection_client.generate(
            messages,
            stage="reflect_plan_retrieval",
            max_tokens=512,
            temperature=0.0,
            top_p=1.0,
        )
        result = extract_plan_retrieval_reflection(response)
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            **result,
        }

    def reflect_execution(
        self,
        original_question: str,
        subquestion: str,
        documents: List[Dict],
        solver_response: str,
        extracted_answer: str,
    ) -> Dict:
        system_prompt = self.execution_reflection_prompt.get_system_prompt()
        user_prompt = self.execution_reflection_prompt.get_user_prompt(
            original_question=original_question,
            subquestion=subquestion,
            documents=documents,
            executor_response=solver_response,
            extracted_answer=extracted_answer,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.reflection_client.generate(
            messages,
            stage="reflect_execution",
            max_tokens=512,
            temperature=0.0,
            top_p=1.0,
        )
        result = extract_execution_reflection(response)
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            **result,
        }

    def rewrite_subquestion(
        self,
        original_question: str,
        subquestion: str,
        reflection_explanation: str,
        previous_answers: List[str],
    ) -> Dict:
        system_prompt = """You are a question rewriting assistant. Your task is to rewrite a subquestion to make it clearer and more answerable.

Given the original question, the problematic subquestion, and feedback about what's wrong, generate a better subquestion.

Output format:
<subquestion>[Your rewritten subquestion here]</subquestion>

Rules:
1. Fix any ambiguity or errors in the original subquestion
2. Make sure the subquestion is self-contained and clear
3. Preserve the original intent and the answer type (when/where/who/how many)
4. If the subquestion references previous answers, keep those references
5. Do not introduce new entities or facts not implied by the original question
6. If the problem is only missing evidence, keep the subquestion unchanged
7. Output ONLY the rewritten subquestion in the XML tags"""
        prev_ans_str = ""
        if previous_answers:
            prev_ans_str = "\nPrevious Answers:\n" + "\n".join(
                [f"[ANSWER_{i + 1}] = {ans}" for i, ans in enumerate(previous_answers)]
            )
        user_prompt = f"""Original Question: {original_question}

Problematic Subquestion: {subquestion}
{prev_ans_str}
Problem: {reflection_explanation}

Please rewrite the subquestion to fix the issue."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.reflection_client.generate(
            messages,
            stage="rewrite_subquestion",
            max_tokens=256,
            temperature=0.0,
            top_p=1.0,
        )
        rewritten = extract_rewritten_subquestion(response)
        if not rewritten or len(rewritten) < 5:
            rewritten = subquestion
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "rewritten": rewritten,
        }

    def rewrite_retrieval_query(
        self, original_question: str, subquestion: str, reflection_explanation: str
    ) -> Dict:
        system_prompt = """You are a query rewriting assistant. Your task is to rewrite a search query to get better retrieval results.

Given the original question, the current subquestion, and the feedback about why retrieval failed, generate a better search query.

Output format:
<query>[Your rewritten query here]</query>

Rules:
1. Make the query more specific or use alternative keywords
2. Include the key entities and the requested attribute from the question
3. Do not introduce new entities or guess answers
4. If the current subquestion is already a good query, keep it unchanged
5. Keep the query concise but informative
6. Output ONLY the rewritten query in the XML tags"""
        user_prompt = f"""Original Question: {original_question}

Current Subquestion: {subquestion}

Retrieval Problem: {reflection_explanation}

Please rewrite the search query to get better results."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.reflection_client.generate(
            messages,
            stage="rewrite_retrieval_query",
            max_tokens=256,
            temperature=0.0,
            top_p=1.0,
        )
        rewritten = extract_rewritten_query(response)
        if not rewritten or len(rewritten) < 5:
            rewritten = subquestion
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "rewritten": rewritten,
        }


# ==========================================
# Record the complete execution trace
# ==========================================


def run_with_full_trace_v23(
    tester: VLLMReflectionTesterV23,
    retriever: RetrieverClient,
    question: str,
    sample_id: str,
    *,
    top_k: int,
    stage1_k: int,
    stage2_k: int,
    use_sparse: bool,
    use_reranker: bool,
    nprobe: int,
    hybrid_alpha: float,
    max_retrieval_expansion: int,
    max_accumulated_docs: int,
    solver_max_docs: int,
    accumulate_recent_first: bool,
    posthoc_retrieval: bool,
    posthoc_max_expansion: int,
    memory_cache: Optional["MemoryCache"] = None,  # PRISMA Memory
    no_planner: bool = False,
    no_context_inspector: bool = False,
    no_inspector: bool = False,
    no_reasoning_inspector: bool = False,
) -> Dict:
    trace = {
        "id": sample_id,
        "question": question,
        "timestamp": datetime.now().isoformat(),
        "retrieval_config": {
            "top_k": top_k,
            "stage1_k": stage1_k,
            "stage2_k": stage2_k,
            "use_sparse": use_sparse,
            "use_reranker": use_reranker,
            "hybrid_alpha": hybrid_alpha,
            "dynamic_sparse": True,
            "nprobe": nprobe,
            "max_retrieval_expansion": max_retrieval_expansion,
            "max_accumulated_docs": max_accumulated_docs,
            "solver_max_docs": solver_max_docs,
            "accumulate_recent_first": accumulate_recent_first,
            "posthoc_retrieval": posthoc_retrieval,
            "posthoc_max_expansion": posthoc_max_expansion,
        },
        "plan_trace": None,
        "subquestion_traces": [],
        "stats": {
            "plan_retrieval_errors": 0,
            "subquestion_rewrites": 0,
            "retrieval_expansions": 0,
            "execution_errors": 0,
            "solver_retries": 0,
            "execution_guard_triggers": 0,
            "posthoc_retrieval_repairs": 0,
            "missing_evidence_accepts": 0,
            "cascade_blocked": 0,
            "cascade_rewrite_used": 0,
            "answer_kept_original": 0,
            "answer_switched_to_new": 0,
            "total_retrievals": 0,
            "sparse_reranking_used": 0,
            "memory_hits": 0,
        },
        "final_answer": "",
    }

    def do_retrieve(q: str) -> List[Dict]:
        docs = retriever.retrieve(
            q,
            top_k=top_k,
            nprobe=nprobe,
            stage1_k=stage1_k,
            stage2_k=stage2_k,
            hybrid_alpha=hybrid_alpha,
            use_sparse=use_sparse,
            use_reranker=use_reranker,
            dynamic_sparse=True,
        )
        trace["stats"]["total_retrievals"] += 1
        trace["stats"]["sparse_reranking_used"] += 1
        return docs

    try:
        if no_planner:
            plan_result = {
                "subquestions": [question],
                "response": "(no-planner ablation)",
                "reasoning": "",
            }
        else:
            plan_result = tester.plan(question)
        trace["plan_trace"] = plan_result
        subquestions = plan_result.get("subquestions") or []
        # Dropping a blank hop would shift later [AnswerN] references.
        if not subquestions or any(not q.strip() for q in subquestions):
            trace["final_answer"] = ""
            return trace

        answers: List[str] = []
        for i, subq in enumerate(subquestions):
            tester.meter.step = i + 1
            original_subq = subq
            subq_trace = {
                "step": i + 1,
                "original_subquestion": original_subq,
                "subquestion_filled": None,
                "current_subquestion": None,
                "cascade_guard": {"triggered": False, "reason": None, "action": None},
                "cascade_rewrite_trace": None,
                "retrieval_traces": [],
                "reflection_1_traces": [],
                "subquestion_rewrite_trace": None,
                "query_rewrite_traces": [],
                "execution_trace": None,
                "reflection_2_trace": None,
                "execution_guard": None,
                "posthoc_retrieval_trace": None,
                "retry_trace": None,
                "answer_selection": {
                    "original_answer": None,
                    "retry_answer": None,
                    "final_answer": None,
                    "choice": None,
                    "choice_reason": None,
                },
            }

            if uses_rejected_answer(original_subq, answers):
                subq_trace["cascade_guard"]["triggered"] = True
                subq_trace["cascade_guard"]["reason"] = "rejected_placeholder"
                rw = tester.rewrite_subquestion(
                    question,
                    original_subq,
                    "A previous answer was not found in the documents. Rewrite the subquestion to avoid using that answer if possible.",
                    answers,
                )
                subq_trace["cascade_rewrite_trace"] = rw
                if rw["rewritten"] and not uses_rejected_answer(
                    rw["rewritten"], answers
                ):
                    subq = rw["rewritten"]
                    subq_trace["cascade_guard"]["action"] = "rewrite_used"
                    trace["stats"]["cascade_rewrite_used"] += 1
                else:
                    subq_trace["cascade_guard"]["action"] = "blocked"
                    trace["stats"]["cascade_blocked"] += 1
                    final_answer = "Not found in the documents"
                    subq_trace["answer_selection"]["final_answer"] = final_answer
                    subq_trace["answer_selection"]["choice"] = "cascade_blocked"
                    subq_trace["answer_selection"]["choice_reason"] = (
                        "rejected_placeholder"
                    )
                    answers.append(final_answer)
                    trace["subquestion_traces"].append(subq_trace)
                    break

            current_subq = replace_answer_placeholders(subq, answers)
            subq_trace["subquestion_filled"] = current_subq
            subq_trace["current_subquestion"] = current_subq

            # PRISMA Memory: check cache for similar subquestion
            if memory_cache is not None:
                cache_hit = memory_cache.lookup(current_subq)
                if cache_hit:
                    trace["stats"]["memory_hits"] += 1
                    final_answer = cache_hit["answer"]
                    subq_trace["memory_hit"] = {
                        "matched_question": cache_hit["matched_question"],
                        "similarity": cache_hit["similarity"],
                        "original_step": cache_hit["original_step"],
                    }
                    subq_trace["answer_selection"]["original_answer"] = (
                        final_answer  # Same as final (no ReasoningInspector)
                    )
                    subq_trace["answer_selection"]["final_answer"] = final_answer
                    subq_trace["answer_selection"]["choice"] = "memory_cache"
                    subq_trace["answer_selection"]["choice_reason"] = (
                        f"cache_hit (sim={cache_hit['similarity']:.3f})"
                    )
                    answers.append(final_answer)
                    trace["subquestion_traces"].append(subq_trace)
                    continue

            docs = do_retrieve(current_subq)
            subq_trace["retrieval_traces"].append(
                {"iteration": 1, "query": current_subq, "documents": docs}
            )
            retrieval_batches = [docs]

            if no_context_inspector or no_inspector:
                pr_ref = {
                    "has_error": False,
                    "error_stage": "none",
                    "explanation": "(context-inspector disabled)",
                    "response": "",
                }
            else:
                pr_ref = tester.reflect_plan_retrieval(
                    question, current_subq, docs, i, answers
                )
            subq_trace["reflection_1_traces"].append(pr_ref)

            if pr_ref["has_error"] and pr_ref["error_stage"] == "subquestion":
                trace["stats"]["plan_retrieval_errors"] += 1
                trace["stats"]["subquestion_rewrites"] += 1
                rw = tester.rewrite_subquestion(
                    question, current_subq, pr_ref["explanation"], answers
                )
                subq_trace["subquestion_rewrite_trace"] = rw
                if rw["rewritten"] != current_subq:
                    current_subq = rw["rewritten"]
                    subq_trace["current_subquestion"] = current_subq
                    docs = do_retrieve(current_subq)
                    subq_trace["retrieval_traces"].append(
                        {
                            "iteration": 2,
                            "query": current_subq,
                            "reason": "after_subquestion_rewrite",
                            "documents": docs,
                        }
                    )
                    retrieval_batches = [docs]
                    pr_ref = tester.reflect_plan_retrieval(
                        question, current_subq, docs, i, answers
                    )
                    subq_trace["reflection_1_traces"].append(
                        {**pr_ref, "reason": "after_subquestion_rewrite"}
                    )

            retrieval_exhausted = False
            if pr_ref.get("has_error") and pr_ref.get("error_stage") == "retrieval":
                trace["stats"]["plan_retrieval_errors"] += 1
                accumulated_docs = list(docs)
                seen = {_doc_key(d) for d in accumulated_docs}
                retrieval_iteration = 1
                while retrieval_iteration < max_retrieval_expansion:
                    trace["stats"]["retrieval_expansions"] += 1
                    retrieval_iteration += 1
                    rwq = tester.rewrite_retrieval_query(
                        question, current_subq, pr_ref["explanation"]
                    )
                    subq_trace["query_rewrite_traces"].append(rwq)
                    q2 = rwq["rewritten"]
                    new_docs = do_retrieve(q2)
                    unique_new = []
                    for d in new_docs:
                        k = _doc_key(d)
                        if k not in seen:
                            seen.add(k)
                            unique_new.append(d)
                    retrieval_batches.append(new_docs)
                    accumulated_docs = (
                        (unique_new + accumulated_docs)
                        if accumulate_recent_first
                        else (accumulated_docs + unique_new)
                    )
                    if (
                        max_accumulated_docs
                        and len(accumulated_docs) > max_accumulated_docs
                    ):
                        accumulated_docs = accumulated_docs[:max_accumulated_docs]
                    docs = accumulated_docs
                    subq_trace["retrieval_traces"].append(
                        {
                            "iteration": retrieval_iteration + 1,
                            "query": q2,
                            "reason": f"cumulative_retrieval_round_{retrieval_iteration}",
                            "documents": new_docs,
                            "total_accumulated_docs": len(accumulated_docs),
                        }
                    )
                    pr_ref = tester.reflect_plan_retrieval(
                        question, current_subq, docs, i, answers
                    )
                    subq_trace["reflection_1_traces"].append(pr_ref)
                    if not pr_ref["has_error"] or pr_ref["error_stage"] != "retrieval":
                        break
                if pr_ref.get("has_error") and pr_ref.get("error_stage") == "retrieval":
                    retrieval_exhausted = True

            if retrieval_exhausted:
                docs = select_earliest_docs(retrieval_batches, solver_max_docs)
                selection = {
                    "strategy": "earliest",
                    "reason": "retrieval_still_error_after_max",
                }
            else:
                docs = select_newest_docs(retrieval_batches, solver_max_docs)
                selection = {"strategy": "newest", "reason": "retrieval_ok"}
            subq_trace["doc_selection"] = {
                **selection,
                "max_docs": solver_max_docs,
                "total_batches": len(retrieval_batches),
                "final_doc_count": len(docs),
            }

            exec_res = tester.execute(current_subq, docs)
            subq_trace["execution_trace"] = exec_res
            original_answer = exec_res["answer"]
            subq_trace["answer_selection"]["original_answer"] = original_answer

            if no_inspector or no_reasoning_inspector:
                ex_ref = {
                    "has_error": False,
                    "error_stage": "none",
                    "explanation": "(inspector disabled)",
                    "response": "",
                }
            else:
                ex_ref = tester.reflect_execution(
                    question, current_subq, docs, exec_res["response"], original_answer
                )
            subq_trace["reflection_2_trace"] = ex_ref

            if (
                not ex_ref["has_error"]
                and not no_inspector
                and not no_reasoning_inspector
            ):
                guard = detect_execution_guard(current_subq, original_answer, docs)
                if guard:
                    subq_trace["execution_guard"] = guard
                    trace["stats"]["execution_guard_triggers"] += 1
                    ex_ref = {
                        "error_stage": guard["error_stage"],
                        "explanation": guard["explanation"],
                        "has_error": True,
                        "guard_reason": guard["reason"],
                    }

            missing_evidence = (
                ex_ref["has_error"]
                and ex_ref["error_stage"] == "reasoning"
                and looks_like_missing_evidence(ex_ref.get("explanation", ""))
            )
            docs_empty = not docs

            # Optional posthoc retrieval repair (skip when no docs)
            if (
                posthoc_retrieval
                and not docs_empty
                and ex_ref["has_error"]
                and ex_ref["error_stage"] == "reasoning"
                and missing_evidence
                and posthoc_max_expansion > 0
            ):
                repair_rounds = 0
                accumulated_docs = list(docs)
                seen = {_doc_key(d) for d in accumulated_docs}
                posthoc_batches = [docs]
                attempts = []
                while repair_rounds < posthoc_max_expansion:
                    repair_rounds += 1
                    trace["stats"]["posthoc_retrieval_repairs"] += 1
                    rwq = tester.rewrite_retrieval_query(
                        question, current_subq, ex_ref.get("explanation", "")
                    )
                    q2 = rwq["rewritten"]
                    new_docs = do_retrieve(q2)
                    unique_new = []
                    for d in new_docs:
                        k = _doc_key(d)
                        if k not in seen:
                            seen.add(k)
                            unique_new.append(d)
                    posthoc_batches.append(unique_new)
                    accumulated_docs = (
                        (unique_new + accumulated_docs)
                        if accumulate_recent_first
                        else (accumulated_docs + unique_new)
                    )
                    if (
                        max_accumulated_docs
                        and len(accumulated_docs) > max_accumulated_docs
                    ):
                        accumulated_docs = accumulated_docs[:max_accumulated_docs]
                    docs_for_exec = select_newest_docs(posthoc_batches, solver_max_docs)

                    repaired_exec = tester.execute(current_subq, docs_for_exec)
                    repaired_ans = repaired_exec["answer"]
                    repaired_ref = tester.reflect_execution(
                        question,
                        current_subq,
                        docs_for_exec,
                        repaired_exec["response"],
                        repaired_ans,
                    )
                    attempts.append(
                        {
                            "round": repair_rounds,
                            "query": q2,
                            "rewriter": rwq,
                            "new_docs": unique_new,
                            "docs_used": len(docs_for_exec),
                            "execution_trace": repaired_exec,
                            "reflection_2_trace": repaired_ref,
                        }
                    )

                    exec_res = repaired_exec
                    original_answer = repaired_ans
                    ex_ref = repaired_ref
                    missing_evidence = (
                        ex_ref["has_error"]
                        and ex_ref["error_stage"] == "reasoning"
                        and looks_like_missing_evidence(ex_ref.get("explanation", ""))
                    )
                    if not missing_evidence:
                        break

                docs = docs_for_exec
                docs_empty = not docs
                subq_trace["posthoc_retrieval_trace"] = {
                    "rounds": repair_rounds,
                    "attempts": attempts,
                    "docs_after_repair": len(docs),
                }

            final_answer = original_answer
            choice = "original"
            choice_reason = "no_error_detected"

            if ex_ref["has_error"]:
                trace["stats"]["execution_errors"] += 1
                trace["stats"]["solver_retries"] += 1
                retry_res = tester.execute_with_error_feedback(
                    current_subq,
                    docs,
                    ex_ref["error_stage"],
                    ex_ref["explanation"],
                    exec_res["response"],
                )
                subq_trace["retry_trace"] = retry_res
                new_answer = retry_res["answer"]
                subq_trace["answer_selection"]["retry_answer"] = new_answer
                choice = compare_answers(
                    original_answer,
                    new_answer,
                    current_subq,
                    docs,
                    ex_ref["error_stage"],
                    ex_ref["explanation"],
                )
                if choice == "B":
                    final_answer = new_answer
                    choice_reason = "retry_selected"
                    trace["stats"]["answer_switched_to_new"] += 1
                else:
                    final_answer = original_answer
                    choice_reason = "keep_original"
                    trace["stats"]["answer_kept_original"] += 1

            subq_trace["answer_selection"]["final_answer"] = final_answer
            subq_trace["answer_selection"]["choice"] = choice
            subq_trace["answer_selection"]["choice_reason"] = choice_reason

            answers.append(final_answer)
            # PRISMA Memory: store new subquestion-answer pair
            if memory_cache is not None:
                memory_cache.store(current_subq, final_answer, i)
            trace["subquestion_traces"].append(subq_trace)

        if trace["subquestion_traces"]:
            last_st = trace["subquestion_traces"][-1]
            original_answer = last_st.get("answer_selection", {}).get(
                "original_answer", ""
            )
            trace["original_answer"] = original_answer
        else:
            trace["original_answer"] = ""

        trace["final_answer"] = answers[-1] if answers else ""
        return trace
    except Exception as e:
        trace["error"] = str(e)
        import traceback

        trace["traceback"] = traceback.format_exc()
        return trace
