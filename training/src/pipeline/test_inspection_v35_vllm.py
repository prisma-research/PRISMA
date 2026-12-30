#!/usr/bin/env python3
"""Evaluate final-hop answer selection using the training services.

Example:
  python src/pipeline/test_inspection_v35_vllm.py --use-retriever-server --num-samples 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

# vLLM: keep retriever on a single visible GPU
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
import sys

sys.path.insert(0, project_root)

from src.planner.placeholders import has_failed_bridge, replace_answer_placeholders
from src import qa_scoring  # noqa: E402
from src.solver.extracts import extract_answer  # noqa: E402
from src.planner.extracts import extract_reasoning, extract_subquestions  # noqa: E402
from src.preprocess.prompts.solver_prisma import SolverPrompt  # noqa: E402
from src.preprocess.prompts.planner import PlannerPrompt  # noqa: E402
from src.inspector.prompts.reasoning_inspection import ReasoningInspectionPrompt  # noqa: E402
from src.inspector.prompts.context_inspection import ContextInspectionPrompt  # noqa: E402
from src.retriever import load_retriever_or_client  # noqa: E402
from src.retriever.retriever import ThreeStageRetriever  # noqa: E402
from src.utils import DATA_DIR, load_config  # noqa: E402

# Preserve existing imports of the scoring helpers.
exact_match_score = qa_scoring.exact_match_score
f1_score = qa_scoring.f1_score
normalize_answer = qa_scoring.normalize_answer


# ==========================================
# vLLM Client
# ==========================================


class VLLMClient:
    """OpenAI-compatible client for vLLM servers."""

    def __init__(self, base_url: Optional[str], model_name: Optional[str] = None):
        if base_url is None:
            self.base_url = None
            self.session = None
            self.model_name = "unavailable"
        else:
            self.base_url = base_url.rstrip("/")
            self.session = requests.Session()
            if model_name is None:
                self.model_name = self._get_model_name()
            else:
                self.model_name = model_name

    def _get_model_name(self) -> str:
        names = self.list_models()
        if not names:
            raise RuntimeError(f"No model advertised by {self.base_url}/v1/models")
        return names[0]

    def check_health(self) -> bool:
        return self.model_name in self.list_models()

    def list_models(self) -> List[str]:
        """List available models from the vLLM server."""
        if self.base_url is None:
            return []
        try:
            resp = self.session.get(f"{self.base_url}/v1/models", timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                return [model["id"] for model in data.get("data", [])]
        except Exception:
            pass
        return []

    def generate(
        self,
        messages: List[Dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> str:
        if self.base_url is None:
            raise RuntimeError("Cannot generate with unavailable client (base_url is None)")

        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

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
    if not a:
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
        text = normalize_answer(d.get("text", d.get("contents", d.get("paragraph_text", ""))) or "")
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

CAP_ENTITY_RE = re.compile(r"(?:[A-Z][A-Za-z0-9&'.-]*)(?:\s+(?:[A-Z][A-Za-z0-9&'.-]*))*")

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
NUMBER_HINTS = ["how many", "number of", "count", "population", "age", "total", "percentage", "percent", "ratio", "score", "amount"]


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
        text = normalize_answer(d.get("text", d.get("contents", d.get("paragraph_text", ""))) or "")
        if any(t in title or t in text for t in norm_terms):
            return True
    return False


def answer_supported_with_binding(answer: str, question: str, documents: List[Dict]) -> bool:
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
        text = normalize_answer(d.get("text", d.get("contents", d.get("paragraph_text", ""))) or "")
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


def detect_execution_guard(question: str, answer: str, documents: List[Dict]) -> Optional[Dict]:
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
        return "B" if _answer_quality_score_for_extraction(new) > _answer_quality_score_for_extraction(original) else "A"

    if looks_like_missing_evidence(error_explanation) and not new_sup and orig_sup:
        return "A"

    # Default: be conservative for reasoning errors (do no harm)
    return "A"


# ==========================================
# Inspection extractors
# ==========================================


def extract_context_inspection(response: str) -> Dict:
    error_stage_match = re.search(r"<error_stage>\s*(.*?)\s*</error_stage>", response, re.DOTALL)
    explanation_match = re.search(r"<explanation>\s*(.*?)\s*</explanation>", response, re.DOTALL)
    error_stage = error_stage_match.group(1).strip().lower() if error_stage_match else "none"
    explanation = explanation_match.group(1).strip() if explanation_match else ""
    if error_stage not in ["none", "subquestion", "retrieval"]:
        error_stage = "none"
    return {"error_stage": error_stage, "explanation": explanation, "has_error": error_stage != "none"}


def extract_reasoning_inspection(response: str) -> Dict:
    error_stage_match = re.search(r"<error_stage>\s*(.*?)\s*</error_stage>", response, re.DOTALL)
    explanation_match = re.search(r"<explanation>\s*(.*?)\s*</explanation>", response, re.DOTALL)
    error_stage = error_stage_match.group(1).strip().lower() if error_stage_match else "none"
    explanation = explanation_match.group(1).strip() if explanation_match else ""
    if error_stage not in ["none", "reasoning", "extraction"]:
        error_stage = "none"
    return {"error_stage": error_stage, "explanation": explanation, "has_error": error_stage != "none"}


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
    text = (doc.get("text", doc.get("contents", doc.get("paragraph_text", ""))) or "").strip()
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


def select_newest_docs(batches: List[List[Dict]], max_docs: Optional[int]) -> List[Dict]:
    combined = []
    for batch in reversed(batches):
        combined.extend(batch)
    return _dedupe_docs(combined, max_docs)


def select_earliest_docs(batches: List[List[Dict]], max_docs: Optional[int]) -> List[Dict]:
    if not batches:
        return []
    return _dedupe_docs(batches[0], max_docs)


def uses_rejected_answer(text: str, answers: List[str]) -> bool:
    return has_failed_bridge(text, answers, REJECTION_KEYWORDS)


# ==========================================
# vLLM client
# ==========================================


class VLLMInspectionTesterV23:
    def __init__(
        self,
        planner_url: Optional[str],
        solver_url: str,
        inspection_url: Optional[str],
        *,
        context_inspector_max_docs: int,
        reasoning_inspector_max_docs: int,
        ref_max_chars: int,
        planner_model: Optional[str] = None,
        solver_model: Optional[str] = None,
        inspector_model: Optional[str] = None,
    ):
        # Create clients (may be None for ablation studies)
        self.planner_client = VLLMClient(planner_url, model_name=planner_model) if planner_url else None
        self.solver_client = VLLMClient(solver_url, model_name=solver_model)
        self.inspection_client = VLLMClient(inspection_url, model_name=inspector_model) if inspection_url else None

        # Initialize prompts (only if clients are available)
        self.planner_prompt = PlannerPrompt() if self.planner_client else None
        self.solver_prompt = SolverPrompt()
        self.context_inspection_prompt = ContextInspectionPrompt(
            max_docs=context_inspector_max_docs, max_chars_per_doc=ref_max_chars
        ) if self.inspection_client else None
        self.reasoning_inspection_prompt = ReasoningInspectionPrompt(
            max_docs=reasoning_inspector_max_docs, max_chars_per_doc=ref_max_chars
        ) if self.inspection_client else None

    def model_names(self) -> Dict[str, str]:
        return {
            "planner": self.planner_client.model_name if self.planner_client else None,
            "solver": self.solver_client.model_name,
            "inspector": self.inspection_client.model_name if self.inspection_client else None,
        }

    def check_health(self) -> Dict[str, bool]:
        health = {}
        if self.planner_client:
            health["planner"] = self.planner_client.check_health()
        if self.solver_client:
            health["solver"] = self.solver_client.check_health()
        if self.inspection_client:
            health["inspection"] = self.inspection_client.check_health()
        return health

    def plan(self, question: str) -> Dict:
        if not self.planner_client:
            raise RuntimeError("Planner client not available (planner_url was None)")
        system_prompt = self.planner_prompt.get_system_prompt()
        user_prompt = self.planner_prompt.get_user_prompt(question=question)
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = self.planner_client.generate(messages, max_tokens=1024, temperature=0.0, top_p=1.0)
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "reasoning": extract_reasoning(response),
            "subquestions": extract_subquestions(response),
        }

    def execute(self, question: str, documents: List[Dict]) -> Dict:
        system_prompt = self.solver_prompt.get_system_prompt()
        base_user_prompt = self.solver_prompt.get_user_prompt(question=question, documents=documents)
        user_prompt = _anti_hallucination_prefix(len(documents)) + base_user_prompt
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = self.solver_client.generate(messages, max_tokens=512, temperature=0.7, top_p=0.9)
        return {"system_prompt": system_prompt, "user_prompt": user_prompt, "response": response, "answer": extract_answer(response)}

    def execute_with_error_feedback(self, question: str, documents: List[Dict], error_type: str, error_explanation: str, previous_response: str) -> Dict:
        system_prompt = self.solver_prompt.get_system_prompt()
        base_user_prompt = self.solver_prompt.get_user_prompt(question=question, documents=documents)
        error_feedback = f"""
=== INSPECTION FEEDBACK ===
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
        user_prompt = _anti_hallucination_prefix(len(documents)) + f"{base_user_prompt}\n{error_feedback}"
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = self.solver_client.generate(messages, max_tokens=512, temperature=0.7, top_p=0.9)
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "answer": extract_answer(response),
            "error_type": error_type,
            "error_explanation": error_explanation,
        }

    def reflect_plan_retrieval(self, original_question: str, subquestion: str, documents: List[Dict], subquestion_index: int, previous_answers: List[str]) -> Dict:
        if not self.inspection_client:
            raise RuntimeError("Inspection client not available (inspection_url was None)")
        system_prompt = self.context_inspection_prompt.get_system_prompt()
        user_prompt = self.context_inspection_prompt.get_user_prompt(
            original_question=original_question,
            subquestion=subquestion,
            subquestion_index=subquestion_index,
            documents=documents,
            previous_answers=previous_answers,
        )
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = self.inspection_client.generate(messages, max_tokens=512, temperature=0.0, top_p=1.0)
        result = extract_context_inspection(response)
        return {"system_prompt": system_prompt, "user_prompt": user_prompt, "response": response, **result}

    def reflect_execution(self, original_question: str, subquestion: str, documents: List[Dict], solver_response: str, extracted_answer: str) -> Dict:
        if not self.inspection_client:
            raise RuntimeError("Inspection client not available (inspection_url was None)")
        system_prompt = self.reasoning_inspection_prompt.get_system_prompt()
        user_prompt = self.reasoning_inspection_prompt.get_user_prompt(
            original_question=original_question,
            subquestion=subquestion,
            documents=documents,
            solver_response=solver_response,
            extracted_answer=extracted_answer,
        )
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response = self.inspection_client.generate(messages, max_tokens=512, temperature=0.0, top_p=1.0)
        result = extract_reasoning_inspection(response)
        return {"system_prompt": system_prompt, "user_prompt": user_prompt, "response": response, **result}

    def rewrite_subquestion(self, original_question: str, subquestion: str, inspection_explanation: str, previous_answers: List[str]) -> Dict:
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
            prev_ans_str = "\nPrevious Answers:\n" + "\n".join([f"[ANSWER_{i+1}] = {ans}" for i, ans in enumerate(previous_answers)])
        user_prompt = f"""Original Question: {original_question}

Problematic Subquestion: {subquestion}
{prev_ans_str}
Problem: {inspection_explanation}

Please rewrite the subquestion to fix the issue."""
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        if not self.inspection_client:
            raise RuntimeError("Inspection client not available (inspection_url was None)")
        response = self.inspection_client.generate(messages, max_tokens=256, temperature=0.0, top_p=1.0)
        rewritten = extract_rewritten_subquestion(response)
        if not rewritten or len(rewritten) < 5:
            rewritten = subquestion
        return {"system_prompt": system_prompt, "user_prompt": user_prompt, "response": response, "rewritten": rewritten}

    def rewrite_retrieval_query(self, original_question: str, subquestion: str, inspection_explanation: str) -> Dict:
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

Retrieval Problem: {inspection_explanation}

Please rewrite the search query to get better results."""
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        if not self.inspection_client:
            raise RuntimeError("Inspection client not available (inspection_url was None)")
        response = self.inspection_client.generate(messages, max_tokens=256, temperature=0.0, top_p=1.0)
        rewritten = extract_rewritten_query(response)
        if not rewritten or len(rewritten) < 5:
            rewritten = subquestion
        return {"system_prompt": system_prompt, "user_prompt": user_prompt, "response": response, "rewritten": rewritten}


# ==========================================
# Record the complete execution trace
# ==========================================


def run_with_full_trace_v23(
    tester: VLLMInspectionTesterV23,
    retriever: ThreeStageRetriever,
    question: str,
    ground_truths: List[str],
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
) -> Dict:
    ground_truths = qa_scoring.reference_answers({"answers": ground_truths})
    trace = {
        "id": sample_id,
        "question": question,
        "ground_truths": ground_truths,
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
        },
        "final_answer": "",
        "em_score": 0.0,
        "f1_score": 0.0,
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
        plan_result = tester.plan(question)
        trace["plan_trace"] = plan_result
        subquestions = plan_result.get("subquestions") or []
        if not subquestions:
            trace["final_answer"] = ""
            qa_scoring.score_trace(trace)
            return trace

        answers: List[str] = []
        for i, subq in enumerate(subquestions):
            original_subq = subq
            subq_trace = {
                "step": i + 1,
                "original_subquestion": original_subq,
                "subquestion_filled": None,
                "current_subquestion": None,
                "cascade_guard": {"triggered": False, "reason": None, "action": None},
                "cascade_rewrite_trace": None,
                "retrieval_traces": [],
                "inspection_1_traces": [],
                "subquestion_rewrite_trace": None,
                "query_rewrite_traces": [],
                "execution_trace": None,
                "inspection_2_trace": None,
                "execution_guard": None,
                "posthoc_retrieval_trace": None,
                "retry_trace": None,
                "answer_selection": {"original_answer": None, "retry_answer": None, "final_answer": None, "choice": None, "choice_reason": None},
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
                if rw["rewritten"] and not uses_rejected_answer(rw["rewritten"], answers):
                    subq = rw["rewritten"]
                    subq_trace["cascade_guard"]["action"] = "rewrite_used"
                    trace["stats"]["cascade_rewrite_used"] += 1
                else:
                    subq_trace["cascade_guard"]["action"] = "blocked"
                    trace["stats"]["cascade_blocked"] += 1
                    final_answer = "Not found in the documents"
                    subq_trace["answer_selection"]["final_answer"] = final_answer
                    subq_trace["answer_selection"]["choice"] = "cascade_blocked"
                    subq_trace["answer_selection"]["choice_reason"] = "rejected_placeholder"
                    answers.append(final_answer)
                    trace["subquestion_traces"].append(subq_trace)
                    break

            current_subq = replace_answer_placeholders(subq, answers)
            subq_trace["subquestion_filled"] = current_subq
            subq_trace["current_subquestion"] = current_subq

            docs = do_retrieve(current_subq)
            subq_trace["retrieval_traces"].append({"iteration": 1, "query": current_subq, "documents": docs})
            retrieval_batches = [docs]

            pr_ref = tester.reflect_plan_retrieval(question, current_subq, docs, i, answers)
            subq_trace["inspection_1_traces"].append(pr_ref)

            if pr_ref["has_error"] and pr_ref["error_stage"] == "subquestion":
                trace["stats"]["plan_retrieval_errors"] += 1
                trace["stats"]["subquestion_rewrites"] += 1
                rw = tester.rewrite_subquestion(question, current_subq, pr_ref["explanation"], answers)
                subq_trace["subquestion_rewrite_trace"] = rw
                if rw["rewritten"] != current_subq:
                    current_subq = rw["rewritten"]
                    subq_trace["current_subquestion"] = current_subq
                    docs = do_retrieve(current_subq)
                    subq_trace["retrieval_traces"].append({"iteration": 2, "query": current_subq, "reason": "after_subquestion_rewrite", "documents": docs})
                    retrieval_batches = [docs]
                    pr_ref = tester.reflect_plan_retrieval(question, current_subq, docs, i, answers)
                    subq_trace["inspection_1_traces"].append({**pr_ref, "reason": "after_subquestion_rewrite"})

            retrieval_exhausted = False
            if pr_ref.get("has_error") and pr_ref.get("error_stage") == "retrieval":
                trace["stats"]["plan_retrieval_errors"] += 1
                accumulated_docs = list(docs)
                seen = {_doc_key(d) for d in accumulated_docs}
                retrieval_iteration = 1
                while retrieval_iteration < max_retrieval_expansion:
                    trace["stats"]["retrieval_expansions"] += 1
                    retrieval_iteration += 1
                    rwq = tester.rewrite_retrieval_query(question, current_subq, pr_ref["explanation"])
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
                    accumulated_docs = (unique_new + accumulated_docs) if accumulate_recent_first else (accumulated_docs + unique_new)
                    if max_accumulated_docs and len(accumulated_docs) > max_accumulated_docs:
                        accumulated_docs = accumulated_docs[:max_accumulated_docs]
                    docs = accumulated_docs
                    subq_trace["retrieval_traces"].append({"iteration": len(subq_trace["retrieval_traces"]) + 1, "query": q2, "reason": f"cumulative_retrieval_round_{retrieval_iteration}", "documents": new_docs, "total_accumulated_docs": len(accumulated_docs)})
                    pr_ref = tester.reflect_plan_retrieval(question, current_subq, docs, i, answers)
                    subq_trace["inspection_1_traces"].append(pr_ref)
                    if not pr_ref["has_error"] or pr_ref["error_stage"] != "retrieval":
                        break
                if pr_ref.get("has_error") and pr_ref.get("error_stage") == "retrieval":
                    retrieval_exhausted = True

            if retrieval_exhausted:
                docs = select_earliest_docs(retrieval_batches, solver_max_docs)
                selection = {"strategy": "earliest", "reason": "retrieval_still_error_after_max"}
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

            ex_ref = tester.reflect_execution(question, current_subq, docs, exec_res["response"], original_answer)
            subq_trace["inspection_2_trace"] = ex_ref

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
                    rwq = tester.rewrite_retrieval_query(question, current_subq, ex_ref.get("explanation", ""))
                    q2 = rwq["rewritten"]
                    new_docs = do_retrieve(q2)
                    unique_new = []
                    for d in new_docs:
                        k = _doc_key(d)
                        if k not in seen:
                            seen.add(k)
                            unique_new.append(d)
                    posthoc_batches.append(unique_new)
                    accumulated_docs = (unique_new + accumulated_docs) if accumulate_recent_first else (accumulated_docs + unique_new)
                    if max_accumulated_docs and len(accumulated_docs) > max_accumulated_docs:
                        accumulated_docs = accumulated_docs[:max_accumulated_docs]
                    docs_for_exec = select_newest_docs(posthoc_batches, solver_max_docs)

                    repaired_exec = tester.execute(current_subq, docs_for_exec)
                    repaired_ans = repaired_exec["answer"]
                    repaired_ref = tester.reflect_execution(question, current_subq, docs_for_exec, repaired_exec["response"], repaired_ans)
                    attempts.append(
                        {
                            "round": repair_rounds,
                            "query": q2,
                            "rewriter": rwq,
                            "new_docs": unique_new,
                            "docs_used": len(docs_for_exec),
                            "execution_trace": repaired_exec,
                            "inspection_2_trace": repaired_ref,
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

            if not ex_ref["has_error"]:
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

            final_answer = original_answer
            choice = "original"
            choice_reason = "no_error_detected"

            if ex_ref["has_error"]:
                trace["stats"]["execution_errors"] += 1
                trace["stats"]["solver_retries"] += 1
                retry_res = tester.execute_with_error_feedback(current_subq, docs, ex_ref["error_stage"], ex_ref["explanation"], exec_res["response"])
                subq_trace["retry_trace"] = retry_res
                new_answer = retry_res["answer"]
                subq_trace["answer_selection"]["retry_answer"] = new_answer
                choice = compare_answers(original_answer, new_answer, current_subq, docs, ex_ref["error_stage"], ex_ref["explanation"])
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
            trace["subquestion_traces"].append(subq_trace)

        if trace["subquestion_traces"]:
            selection = trace["subquestion_traces"][-1]["answer_selection"]
            trace["original_answer"] = selection.get("original_answer") or ""
        trace["final_answer"] = answers[-1] if answers else ""
        qa_scoring.score_trace(trace)
        return trace
    except Exception as e:
        trace["error"] = str(e)
        import traceback

        trace["traceback"] = traceback.format_exc()
        return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Inspector decisions with vLLM")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--retrieval-mode", type=str, default="hybrid", choices=["3stage", "hybrid"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--stage1-k", type=int, default=100)
    parser.add_argument("--stage2-k", type=int, default=30)
    parser.add_argument("--nprobe", type=int, default=128)
    parser.add_argument("--hybrid-alpha", type=float, default=0.65)
    parser.add_argument("--max-retrieval-expansion", type=int, default=3)
    parser.add_argument("--max-accumulated-docs", type=int, default=25)
    parser.add_argument("--solver-max-docs", type=int, default=20)
    parser.add_argument("--accumulation-order", type=str, default="recent_first", choices=["recent_first", "append_end"])
    parser.add_argument(
        "--context-inspector-max-docs",
        "--context_inspector-max-docs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--reasoning-inspector-max-docs",
        "--reasoning_inspector-max-docs",
        type=int,
        default=25,
    )
    parser.add_argument("--ref-max-chars", type=int, default=900)
    parser.add_argument("--no-posthoc-retrieval", action="store_true")
    parser.add_argument("--posthoc-max-expansion", type=int, default=1)

    parser.add_argument("--planner-url", type=str, default="http://localhost:8001")
    parser.add_argument("--solver-url", type=str, default="http://localhost:8002")
    parser.add_argument("--inspection-url", type=str, default="http://localhost:8003")
    parser.add_argument("--use-retriever-server", action="store_true", help="Use retriever server instead of local index")
    parser.add_argument("--retriever-url", type=str, default="http://localhost:8010")

    parser.add_argument("--data-path", type=str, default="data/data_conversation/pipeline/musique_test.jsonl")
    parser.add_argument("--output-dir", type=str, default="data/output/inspection_test_v35_vllm")

    # Model configuration (for tracking in results)
    parser.add_argument("--planner-model", type=str, default=None, help="Planner model/checkpoint name")
    parser.add_argument("--solver-model", type=str, default=None, help="Solver model/checkpoint name")
    parser.add_argument("--inspector-model", type=str, default=None, help="Inspector model name")

    args = parser.parse_args()
    try:
        path = Path(project_root) / args.data_path
        samples = qa_scoring.load_labeled_samples(path, args.num_samples)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    tester = VLLMInspectionTesterV23(
        args.planner_url,
        args.solver_url,
        args.inspection_url,
        context_inspector_max_docs=args.context_inspector_max_docs,
        reasoning_inspector_max_docs=args.reasoning_inspector_max_docs,
        ref_max_chars=args.ref_max_chars,
        planner_model=args.planner_model,
        solver_model=args.solver_model,
        inspector_model=args.inspector_model,
    )
    health = tester.check_health()
    if not all(health.values()):
        raise SystemExit(f"vLLM servers not healthy: {health}")

    # retrieval mode mapping
    use_sparse = True
    if args.retrieval_mode == "3stage":
        use_reranker = True
        stage1_k = args.stage1_k
        stage2_k = args.stage2_k
    else:
        use_reranker = False
        stage1_k = args.stage1_k
        stage2_k = args.top_k

    accumulate_recent_first = args.accumulation_order == "recent_first"
    posthoc_retrieval = not args.no_posthoc_retrieval

    # Init retriever
    if args.use_retriever_server:
        retriever = load_retriever_or_client(use_server=True, server_url=args.retriever_url)
        print(f"[Retriever] Using server at {args.retriever_url}")
    else:
        config = load_config("retriever/config")
        base_dir = Path(DATA_DIR) / config.get("dataset_name", "vector")
        index_path = str(base_dir / config.get("index_file", "faiss_index.bin"))
        metadata_path = str(base_dir / config.get("metadata_file", "passages_metadata.jsonl"))
        config_path = str(base_dir / config.get("config_file", "index_config.json"))
        sparse_path = str(base_dir / config.get("sparse_file", "sparse_weights.npz"))
        if not Path(sparse_path).exists():
            sparse_path = None
            print("[GPU0] Sparse matrix not found, using dynamic sparse")
        else:
            print(f"[GPU0] Found precomputed sparse matrix: {sparse_path}")

        retriever_device = str(config.get("device") or "cuda:0")
        if retriever_device == "cuda":
            retriever_device = "cuda:0"
        reranker_model = (
            config.get("reranker_model")
            or (config.get("retrieval_params", {}) or {}).get("reranker_model")
            or "BAAI/bge-reranker-v2-m3"
        )
        retriever = ThreeStageRetriever(
            index_path=index_path,
            metadata_path=metadata_path,
            config_path=config_path,
            sparse_path=sparse_path,
            encoder_model=config.get("encoder_model"),
            reranker_model=reranker_model,
            device=retriever_device,
        )
        print(f"[GPU0] ThreeStageRetriever loaded (encoder_type={retriever.encoder_type})")
        print(f"[GPU0] Sparse matrix precomputed: {retriever.sparse_matrix is not None}")

    # Output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = Path(project_root) / args.output_dir / timestamp
    out_dir.mkdir(parents=True, exist_ok=False)

    traces: List[Dict] = []
    for sample in tqdm(samples, desc="Evaluating"):
        traces.append(
            run_with_full_trace_v23(
                tester,
                retriever,
                sample["question"],
                sample["answers"],
                sample["id"],
                top_k=args.top_k,
                stage1_k=stage1_k,
                stage2_k=stage2_k,
                use_sparse=use_sparse,
                use_reranker=use_reranker,
                nprobe=args.nprobe,
                hybrid_alpha=args.hybrid_alpha,
                max_retrieval_expansion=args.max_retrieval_expansion,
                max_accumulated_docs=args.max_accumulated_docs,
                solver_max_docs=args.solver_max_docs,
                accumulate_recent_first=accumulate_recent_first,
                posthoc_retrieval=posthoc_retrieval,
                posthoc_max_expansion=args.posthoc_max_expansion,
            )
        )

    with (out_dir / "full_traces.json").open("x", encoding="utf-8") as stream:
        json.dump(traces, stream, ensure_ascii=False, indent=2)

    qa_scoring.require_complete(traces, out_dir)
    # Compare the initial and selected answers on the final hop.
    em_before = [t["original_em_score"] for t in traces]
    f1_before = [t["original_f1_score"] for t in traces]
    em_after = [t["em_score"] for t in traces]
    f1_after = [t["f1_score"] for t in traces]

    total_stats = {}
    for t in traces:
        for k, v in t.get("stats", {}).items():
            total_stats[k] = total_stats.get(k, 0) + v

    improved = sum(1 for i in range(len(traces)) if em_after[i] > em_before[i])
    regressed = sum(1 for i in range(len(traces)) if em_after[i] < em_before[i])
    unchanged = len(traces) - improved - regressed
    results = {
        "config": {
            "num_samples": len(traces),
            "models": tester.model_names(),
            "retrieval_mode": args.retrieval_mode,
            "top_k": args.top_k,
            "stage1_k": stage1_k,
            "stage2_k": stage2_k,
            "use_sparse": use_sparse,
            "use_reranker": use_reranker,
            "hybrid_alpha": args.hybrid_alpha,
            "nprobe": args.nprobe,
            "max_retrieval_expansion": args.max_retrieval_expansion,
            "max_accumulated_docs": args.max_accumulated_docs,
            "solver_max_docs": args.solver_max_docs,
            "accumulation_order": args.accumulation_order,
            "posthoc_retrieval": posthoc_retrieval,
            "posthoc_max_expansion": args.posthoc_max_expansion,
            "data_path": args.data_path,
            "planner_url": args.planner_url,
            "solver_url": args.solver_url,
            "inspection_url": args.inspection_url,
            "use_retriever_server": args.use_retriever_server,
            "retriever_url": args.retriever_url,
        },
        "metrics": {
            "initial_final_hop": {
                "em": sum(em_before) / len(em_before) if em_before else 0.0,
                "f1": sum(f1_before) / len(f1_before) if f1_before else 0.0,
            },
            "after_inspection": {
                "em": sum(em_after) / len(em_after) if em_after else 0.0,
                "f1": sum(f1_after) / len(f1_after) if f1_after else 0.0,
            },
            "final_hop_changes": {
                "improved": improved,
                "regressed": regressed,
                "unchanged": unchanged,
            },
        },
        "stats": total_stats,
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    before = results["metrics"]["initial_final_hop"]
    after = results["metrics"]["after_inspection"]
    impact = results["metrics"]["final_hop_changes"]
    em_delta = (after["em"] - before["em"]) * 100
    f1_delta = (after["f1"] - before["f1"]) * 100

    print(f"\nSaved: {out_dir}")
    print(f"\n{'='*60}")
    print(f"Inspection results (n={len(traces)})")
    print(f"{'='*60}")
    print(f"Initial final hop answer:   EM={before['em']*100:.1f}%  F1={before['f1']*100:.2f}%")
    print(f"Selected final hop answer:  EM={after['em']*100:.1f}%  F1={after['f1']*100:.2f}%")
    print(f"{'='*60}")
    print(f"Delta:        EM={em_delta:+.1f}%  F1={f1_delta:+.2f}%")
    print(f"Impact:       {impact['improved']} improved, {impact['regressed']} regressed, {impact['unchanged']} unchanged")
    print(f"{'='*60}")
    print(f"Stats: {total_stats}")


if __name__ == "__main__":
    main()
