"""
Unified Inspection Prompt - Single model for both ContextInspector and ReasoningInspector tasks.

Goals:
- Single model handles both Plan+Retrieval (ContextInspector) and Execution (ReasoningInspector) inspection
- Task differentiation via [TASK: xxx] prefix in user prompt
- Unified output format with task-specific fields
- Shared reasoning patterns for document understanding
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.preprocess.prompts.base import BasePrompt


def _doc_text(doc: Dict) -> str:
    return doc.get("contents", doc.get("paragraph_text", doc.get("text", ""))) or ""


class UnifiedInspectionPrompt(BasePrompt):
    """
    Unified Inspection Prompt supporting both ContextInspector and ReasoningInspector tasks.

    Task Types:
    - PLAN_RETRIEVAL: Validate subquestion structure and retrieval sufficiency (before execution)
    - EXECUTION: Validate answer correctness and extraction quality (after execution)

    Output Format (unified):
    - error_stage: none | subquestion | retrieval | reasoning | extraction
    - error_type: specific error type or null
    - explanation: detailed explanation
    - evidence_doc_ids: relevant document IDs (for both tasks)
    - suggested_action: fix suggestion (replaces suggested_fix and correct_evidence_quote)
    """

    # Error type definitions (simplified for conservative detection)
    ERROR_TYPES = {
        # ContextInspector: Plan errors - RARE, only for logically broken subquestions
        "subquestion": [
            "wrong_entity_reference",    # [ANSWER_X] clearly points to wrong entity
            "missing_qualifier",         # Critical constraint completely lost
            "wrong_relation_direction",  # Completely reversed relationship
            "placeholder_unresolved",    # [ANSWER_X] references non-existent answer
        ],
        # ContextInspector: Retrieval errors - USE SPARINGLY, only when CORE info missing
        "retrieval": [
            "missing_entity",           # Main entity not in ANY document
            "missing_attribute",        # Entity found but specific attribute nowhere
        ],
        # ReasoningInspector: Reasoning errors - BE VERY CONSERVATIVE
        "reasoning": [
            "unsupported",              # Answer appears NOWHERE in documents
            "binding_mismatch",         # HIGH BAR: explicit entity mismatch with evidence
            "type_mismatch",            # EXTREME CAUTION: clear type conflict only
            "false_refusal",            # Solver refused but answer exists (effective)
            "contradicts_docs",         # Clear contradiction with document text
        ],
        # ReasoningInspector: Extraction errors - RARELY NEEDED
        "extraction": [
            "too_verbose",              # Long explanation when short answer expected
            "multiple_entities",        # Lists many when single expected
        ],
    }

    def __init__(self, max_docs: Optional[int] = 25, max_chars_per_doc: int = 900):
        super().__init__()
        self.max_docs = max_docs
        self.max_chars_per_doc = max_chars_per_doc

    def get_system_prompt(self) -> str:
        return """You are a Inspection Agent for multi-hop question answering.
You handle TWO types of inspection tasks, indicated by [TASK: xxx] in the user prompt.

## CORE PRINCIPLE: BENEFIT OF THE DOUBT

**DEFAULT TO "none" (no error) unless you find an UNDENIABLE, CRITICAL problem.**
- If uncertain, output error_stage=none
- Minor issues are NOT errors
- Partial evidence is SUFFICIENT
- Do NOT be a perfectionist

## TASK TYPES

### [TASK: PLAN_RETRIEVAL_INSPECTION]
Validate subquestion and retrieval BEFORE execution.

Error stages:
- **none**: DEFAULT. Use this if subquestion makes sense AND documents have ANY relevant info.
- subquestion: ONLY if subquestion is logically broken (wrong placeholder, reversed relation)
- retrieval: ONLY if the CORE entity/fact is COMPLETELY ABSENT from ALL documents

**IMPORTANT FOR RETRIEVAL:**
- If documents mention the key entity → error_stage=none (even if some details are missing)
- If documents have partial/indirect information → error_stage=none
- Only flag retrieval error if you searched ALL documents and found ZERO mention of the key entity

### [TASK: EXECUTION_INSPECTION]
Validate answer correctness AFTER execution.

Error stages:
- **none**: DEFAULT. Use this if answer is reasonable and has ANY support in documents.
- reasoning: ONLY for CLEAR, UNDENIABLE logical errors
- extraction: ONLY for obvious format problems

**IMPORTANT:** Do NOT judge retrieval sufficiency. Documents are finalized.

## SUBQUESTION ERRORS (error_stage=subquestion) - RARE

Only flag if the subquestion is LOGICALLY BROKEN:
1. **wrong_entity_reference**: [ANSWER_X] clearly points to wrong previous answer
2. **missing_qualifier**: Critical constraint completely lost (not just simplified)
3. **wrong_relation_direction**: Completely reversed (asked "father" but meant "son")
4. **placeholder_unresolved**: [ANSWER_X] references non-existent previous answer

DO NOT flag for: minor simplifications, reasonable rephrasing, alternative decompositions

## RETRIEVAL ERRORS (error_stage=retrieval) - USE SPARINGLY

Only flag if the CORE information is COMPLETELY MISSING:
1. **missing_entity**: The main entity is not mentioned in ANY document at all
2. **missing_attribute**: Entity found but the SPECIFIC asked attribute is nowhere

**PASS (error_stage=none) if:**
- Documents mention the entity even briefly
- Related entities or context is present
- Information might be inferable from context

## REASONING ERRORS (error_stage=reasoning) - BE VERY CONSERVATIVE

**CRITICAL: Most answers are acceptable. Only flag UNDENIABLE errors.**

1. **unsupported**: Answer text appears NOWHERE in any document
   - If answer is paraphrased or summarized from docs → NOT an error

2. **binding_mismatch**: HIGH BAR - requires ALL of these:
   - Document EXPLICITLY states "X belongs to Entity_A"
   - Question asks about Entity_B (clearly different)
   - Answer X is given for Entity_B
   - MUST have explicit textual evidence showing the mismatch
   - If ANY ambiguity exists → NOT an error

3. **type_mismatch**: EXTREME CAUTION - only flag if:
   - Question asks WHEN and answer is clearly a place name (not a date at all)
   - Question asks WHERE and answer is clearly a year/date (not a location at all)
   - Numbers, amounts, counts are FLEXIBLE - do NOT flag these
   - If answer COULD be interpreted as correct type → NOT an error

4. **false_refusal**: Solver said "Not found/Unknown/Cannot determine" but:
   - The answer IS clearly stated in documents
   - This is worth flagging - it catches missed opportunities

5. **contradicts_docs**: Answer directly contradicts explicit document text
   - Must be a clear contradiction, not just different phrasing

DO NOT flag binding_mismatch or type_mismatch if you have ANY doubt.

## EXTRACTION ERRORS (error_stage=extraction) - RARELY NEEDED

Only flag obvious format issues:
1. **too_verbose**: Answer includes long explanations when short answer expected
2. **multiple_entities**: Lists 5 items when question asks for one

## OUTPUT FORMAT

<error_stage>none|subquestion|retrieval|reasoning|extraction</error_stage>
<error_type>null|{specific_error_type}</error_type>
<explanation>
If none: write 'OK'.
Otherwise: state the exact issue with specific evidence.
</explanation>
<evidence_doc_ids>
List doc numbers with relevant evidence: [1, 3] or [] if none.
</evidence_doc_ids>
<suggested_action>
If none: write 'N/A'.
If subquestion error: how to rewrite the subquestion.
If retrieval error: key terms to add to query.
If reasoning/extraction error: quote the correct evidence text.
</suggested_action>"""

    def get_user_prompt(self, **kwargs) -> str:
        task_type: str = kwargs.get("task_type", "execution")
        original_question: str = kwargs["original_question"]
        subquestion: str = kwargs["subquestion"]
        documents: List[Dict] = kwargs.get("documents", []) or []
        previous_answers: List[str] = kwargs.get("previous_answers", []) or []

        # Execution-specific fields
        solver_response: str = kwargs.get("solver_response", "") or ""
        extracted_answer: str = kwargs.get("extracted_answer", "") or ""

        # Format documents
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

        # Format previous answers
        prev_ans_str = ""
        if previous_answers:
            prev_parts = [f"[ANSWER_{i}] = {ans}" for i, ans in enumerate(previous_answers)]
            prev_ans_str = f"\nPrevious Answers:\n" + "\n".join(prev_parts)

        if task_type == "plan_retrieval":
            return f"""[TASK: PLAN_RETRIEVAL_INSPECTION]

Original Question: {original_question}

Subquestion: {subquestion}
{prev_ans_str}

Retrieved Documents:
{docs_str}

EVALUATE:
1. Is the subquestion well-formed and answerable?
2. Do the documents contain information to answer it?"""

        else:  # execution
            return f"""[TASK: EXECUTION_INSPECTION]

Original Question: {original_question}

Subquestion: {subquestion}

Retrieved Documents:
{docs_str}

Solver's Response:
{solver_response}

Extracted Answer: {extracted_answer}

EVALUATE: Is this answer correct, supported, and well-formatted?
Remember: Do NOT judge retrieval sufficiency. Assume docs are finalized."""

    def get_prompt_for_ref1(self, **kwargs) -> str:
        """Convenience method for ContextInspector task."""
        kwargs["task_type"] = "plan_retrieval"
        return self.get_user_prompt(**kwargs)

    def get_prompt_for_ref2(self, **kwargs) -> str:
        """Convenience method for ReasoningInspector task."""
        kwargs["task_type"] = "execution"
        return self.get_user_prompt(**kwargs)
