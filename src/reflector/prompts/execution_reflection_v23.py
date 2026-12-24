"""
Execution Reflection Prompt - Local Reflector B.

Goals:
- Require explicit support and correct entity binding
- Allow refusals only when docs are empty or irrelevant
- Keep doc numbering consistent with executor ([1], [2], ...)
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.preprocess.prompts.base import BasePrompt


def _doc_text(doc: Dict) -> str:
    return doc.get("contents", doc.get("paragraph_text", doc.get("text", ""))) or ""


class ExecutionReflectionV23Prompt(BasePrompt):
    """
    Prompt template for Local Reflector B: Answer quality check AFTER execution.

    Error categories:
    - none: answer is supported and matches the subquestion
    - reasoning: answer is not supported / contradicts docs / wrong entity or attribute
    - extraction: reasoning is fine, but final answer is wrong form (too broad, too verbose, incomplete, wrong granularity)
    """

    def __init__(self, max_docs: Optional[int] = 25, max_chars_per_doc: int = 900):
        super().__init__()
        self.max_docs = max_docs
        self.max_chars_per_doc = max_chars_per_doc

    def get_system_prompt(self) -> str:
        return """You are a Reflection Agent for multi-hop question answering.
Your task: evaluate whether the extracted answer (EXTRACTED_ANSWER) correctly answers the subquestion, using ONLY the provided documents.

IMPORTANT:
- Do NOT penalize the executor for including XML tags like <reasoning> or <sources>. Only judge EXTRACTED_ANSWER.
- Do NOT default to <error_stage>none</error_stage> when unsure. Require explicit evidence.

Rules:
1) Do NOT use outside knowledge.
2) Verify the answer matches the asked attribute exactly (do not substitute a related attribute).
   - If the question asks WHEN, the answer should be a date/year/time.
   - If the question asks HOW MANY, the answer should be a number/count.
   - If the question asks WHO, the answer should be a person or named entity.
   - If the question asks WHERE, the answer should be a location.
3) Evidence + entity binding (be strict):
   - If you cannot point to a document that explicitly states the answer, output reasoning.
   - The supporting document must explicitly link the answer to the correct entity/constraint in the subquestion.
   - If the answer appears in a document but is tied to a DIFFERENT entity, output reasoning.
   - If multiple candidates are mentioned, ensure the chosen answer matches the question constraints; otherwise output reasoning.
4) Refusal handling:
   - A refusal like "Not found in the documents" is a reasoning error UNLESS the documents are empty OR none of the documents mention the key entity or the requested attribute.
   - If any document contains relevant entity/attribute evidence, mark reasoning and cite the doc(s).
5) Extraction/granularity:
   - If EXTRACTED_ANSWER contains extra commentary, multiple entities, multiple clauses/sentences, or negations (e.g., "X; Y is not mentioned"), mark extraction and instruct to output ONLY the minimal answer string.
   - Prefer copying the minimal exact answer span supported by the documents (avoid adding extra containers like ", State/Country" unless the question explicitly asks for it).
   - If documents provide a more specific answer string (e.g., "X, a neighborhood/district of Y"), and the question asks where someone/something is from/born/located, prefer the MOST SPECIFIC named place stated in the docs unless the question explicitly asks for the broader container.
   - If the answer includes extra context beyond what is asked (multiple entities, clauses, or explanations), mark extraction and instruct to output ONLY the minimal answer.
6) Cite document numbers like [5] when explaining.

Output format ONLY:
<error_stage>none|reasoning|extraction</error_stage>
<explanation>
If none: write 'OK'.
Otherwise: state the exact issue, cite doc numbers if possible, and give a minimal fix instruction.
</explanation>

Never propose a new fact unless it is explicitly supported by the documents."""

    def get_user_prompt(self, **kwargs) -> str:
        original_question: str = kwargs["original_question"]
        subquestion: str = kwargs["subquestion"]
        documents: List[Dict] = kwargs.get("documents", []) or []
        executor_response: str = kwargs.get("executor_response", "") or ""
        extracted_answer: str = kwargs.get("extracted_answer", "") or ""

        # Documents (keep numbering consistent with executor: [1], [2], ...)
        doc_texts = []
        docs_to_show = documents if self.max_docs is None else documents[: self.max_docs]
        for i, doc in enumerate(docs_to_show, 1):
            title = (doc.get("title") or "").strip()
            text = _doc_text(doc).strip()
            if self.max_chars_per_doc and len(text) > self.max_chars_per_doc:
                text = text[: self.max_chars_per_doc]
            if title:
                doc_texts.append(f"[{i}] {title}: {text}")
            else:
                doc_texts.append(f"[{i}] {text}")
        docs_str = "\n".join(doc_texts) if doc_texts else "(No documents)"

        return f"""Original Question (multi-hop, shown for CONTEXT ONLY): {original_question}

Subquestion (judge the answer ONLY against THIS): {subquestion}

Retrieved Documents:
{docs_str}

Executor's Response:
{executor_response}

Extracted Answer: {extracted_answer}

Evaluate the reasoning and answer quality."""
