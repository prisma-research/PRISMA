"""
ReasoningInspector Feedback Generator.

Provides structured feedback for solver retry with:
1. Structured error information
2. Document highlighting
3. Few-shot correction examples
"""

from __future__ import annotations

from typing import Dict, List, Optional


class Ref2SolverFeedback:
    """Generate enhanced feedback for solver retry."""

    # Few-shot examples for common error types
    FEWSHOT_EXAMPLES = {
        "unsupported": """
CORRECTION EXAMPLE:
- Error: Answer "New York" is not found in any document
- What to do: Re-read documents carefully. Find the EXACT text that answers the question.
- If no answer found: Say "Not found in the documents"
""",
        "binding_mismatch": """
CORRECTION EXAMPLE:
- Error: "Paris" appears in [3] but is tied to France, not the asked entity Germany
- What to do: Find the answer that is EXPLICITLY linked to the correct entity (Germany)
- Check: Does document say "[Entity asked about] ... [answer]" in the same context?
""",
        "type_mismatch": """
CORRECTION EXAMPLE:
- Error: Question asks WHEN but answer "Paris" is a location
- What to do: Look for date/year/time information, not location
- Check: Does your answer match the question type (when/where/who/how many)?
""",
        "wrong_role": """
CORRECTION EXAMPLE:
- Error: Document mentions X as "author of the book" but question asks for "screenwriter of the film"
- What to do: Find the person with the CORRECT role (screenwriter, not author)
- Check: Is the role/medium exactly what the question asks for?
""",
        "false_refusal": """
CORRECTION EXAMPLE:
- Error: You said "Not found" but [2] explicitly states the answer
- What to do: Re-read document [2] carefully. The answer IS there.
- Quote from [2]: "[relevant quote]"
""",
    }

    def generate_feedback(
        self,
        subquestion: str,
        documents: List[Dict],
        original_answer: str,
        error_type: str,
        explanation: str,
        evidence_doc_ids: List[int],
        correct_evidence_quote: str,
    ) -> str:
        """Generate structured feedback for solver retry.

        Args:
            subquestion: The subquestion being answered
            documents: Retrieved documents
            original_answer: The solver's original answer
            error_type: Type of error detected
            explanation: Human-readable explanation
            evidence_doc_ids: Document IDs with relevant evidence
            correct_evidence_quote: Quote from docs with correct information

        Returns:
            Structured feedback string for solver retry
        """
        feedback_parts = []

        # 1. Structured error info
        feedback_parts.append("=== INSPECTION FEEDBACK ===")
        feedback_parts.append(f"ERROR TYPE: {error_type.upper()}")
        feedback_parts.append(f"ISSUE: {explanation}")
        feedback_parts.append(f"YOUR ANSWER: {original_answer}")
        feedback_parts.append("")

        # 2. Document highlighting
        if evidence_doc_ids and correct_evidence_quote and correct_evidence_quote != "N/A":
            feedback_parts.append("=== RELEVANT EVIDENCE ===")
            feedback_parts.append(f"Look at document(s): {evidence_doc_ids}")
            feedback_parts.append(f"Key quote: \"{correct_evidence_quote}\"")
            feedback_parts.append("")

        # 3. Few-shot correction example
        example = self.FEWSHOT_EXAMPLES.get(error_type)
        if example:
            feedback_parts.append("=== HOW TO FIX ===")
            feedback_parts.append(example.strip())
            feedback_parts.append("")

        # 4. Retry instructions
        feedback_parts.append("=== INSTRUCTIONS ===")
        feedback_parts.append("1. Re-read ALL documents carefully")
        feedback_parts.append("2. Find text that EXPLICITLY answers the question")
        feedback_parts.append("3. Verify the answer is tied to the CORRECT entity")
        feedback_parts.append("4. Output ONLY the minimal answer in <answer> tags")
        feedback_parts.append(f"5. Cite valid document numbers [1..{len(documents)}] in <sources>")

        return "\n".join(feedback_parts)

    def generate_minimal_feedback(
        self,
        error_type: str,
        explanation: str,
    ) -> str:
        """Generate minimal feedback when full context not available."""
        return f"""=== INSPECTION FEEDBACK ===
ERROR TYPE: {error_type.upper()}
ISSUE: {explanation}

Please re-read the documents carefully and provide a corrected answer.
Output ONLY the minimal answer string without extra commentary."""
