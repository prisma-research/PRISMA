"""
Plan+Retrieval Reflection Prompt - Local Reflector A.

Goals:
- Avoid over-triggering retrieval when docs already mention the key entity
- Preserve doc numbering consistency with the executor ([1], [2], ...)
- Keep subquestion rejection only for clear logical errors
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.preprocess.prompts.base import BasePrompt


def _doc_text(doc: Dict) -> str:
    return doc.get("contents", doc.get("paragraph_text", doc.get("text", ""))) or ""


class PlanRetrievalReflectionV23Prompt(BasePrompt):
    """
    Prompt template for Local Reflector A: Subquestion + retrieval sufficiency check.

    Outputs:
    - none: proceed to execution
    - subquestion: subquestion is malformed / wrong entity / wrong placeholders / wrong logic
    - retrieval: subquestion is fine, but docs do not contain the needed fact
    """

    def __init__(self, max_docs: Optional[int] = 20, max_chars_per_doc: int = 900):
        super().__init__()
        self.max_docs = max_docs
        self.max_chars_per_doc = max_chars_per_doc

    def get_system_prompt(self) -> str:
        return """You are a Reflection Agent for multi-hop question answering.
Your task: decide if the CURRENT subquestion is answerable from the RETRIEVED DOCUMENTS.

You must choose EXACTLY ONE error_stage.

Rules:
1) Do NOT use outside knowledge. Judge ONLY from the provided documents.
2) Check SUBQUESTION quality first:
   - Output subquestion ONLY for clear, unambiguous issues (wrong entity, wrong constraint, wrong placeholder, or cannot lead to the original question).
   - If the subquestion references an unresolved placeholder like [ANSWER_2] but fewer previous answers are provided, output: subquestion.
   - If a previous answer is a refusal and the subquestion directly depends on it, output: subquestion.
   - Type mismatch (when/where/who/how many) should trigger subquestion ONLY when the mismatch is explicit and unavoidable.
3) Then check RETRIEVAL sufficiency (be practical, avoid over-retrieval):
   - Output retrieval ONLY if the documents are empty OR none of the documents mention the key entity from the subquestion.
   - If documents mention the key entity but do not explicitly state the requested attribute/value, output none (let the executor answer "Not found in the documents").
   - For multi-hop, if the needed entity is missing, output retrieval; otherwise allow proceeding.
4) Be practical:
   - Do not require perfect phrasing, but the needed fact must be explicitly present.
   - For comparisons/superlatives (largest/first/most/...), require explicit ranking or attribute values in the docs.
5) Cite document numbers like [3] when explaining.

Output format ONLY:
<error_stage>none|subquestion|retrieval</error_stage>
<explanation>
If none: write 'OK'.
Otherwise: 1-3 sentences, cite doc numbers when possible, and explain what is missing/wrong.
</explanation>"""

    def get_user_prompt(self, **kwargs) -> str:
        original_question: str = kwargs["original_question"]
        subquestion: str = kwargs["subquestion"]
        subquestion_index: int = int(kwargs.get("subquestion_index", 0))
        documents: List[Dict] = kwargs.get("documents", []) or []
        previous_answers: List[str] = kwargs.get("previous_answers", []) or []

        # Previous answers
        if previous_answers:
            prev_ans_str = "\n".join(
                [f"[ANSWER_{i+1}] = {ans}" for i, ans in enumerate(previous_answers)]
            )
        else:
            prev_ans_str = "(This is the first subquestion)"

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
        docs_str = "\n".join(doc_texts) if doc_texts else "(No documents retrieved)"

        return f"""Original Question: {original_question}

Current Subquestion (#{subquestion_index + 1}): {subquestion}

Previous Answers:
{prev_ans_str}

Retrieved Documents:
{docs_str}

Check if this subquestion can be answered with these documents."""
