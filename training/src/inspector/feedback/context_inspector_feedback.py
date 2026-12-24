"""
ContextInspector Feedback Generators.

Provides feedback generation for:
1. Subquestion rewriting (when error_stage=subquestion)
2. Query expansion (when error_stage=retrieval)
"""

from __future__ import annotations

from typing import Dict, List, Optional


class Ref1SubquestionFeedback:
    """Generate feedback for subquestion rewriting."""

    # Few-shot examples for common error types
    REWRITE_EXAMPLES = {
        "wrong_entity": """
Example:
- Original: "Who directed the film starring the actor from X?"
- Problematic: "Who is the actor from X?" (wrong - asks for actor, not director)
- Fixed: "Who directed the film that stars [ANSWER_1]?" (after getting actor)
""",
        "wrong_relation": """
Example:
- Original: "When did the author of X die?"
- Problematic: "When was the author of X born?" (wrong relation)
- Fixed: "When did [ANSWER_1], the author of X, die?"
""",
        "ambiguous": """
Example:
- Original: "What country is the director of Avatar from?"
- Problematic: "Who directed Avatar?" (ambiguous - multiple films named Avatar)
- Fixed: "Who directed the 2009 film Avatar?"
""",
        "wrong_constraint": """
Example:
- Original: "Who was the FIRST president of X?"
- Problematic: "Who was a president of X?" (missing "first" constraint)
- Fixed: "Who was the first president of X?"
""",
        "depends_on_refusal": """
Example:
- Previous answer: "Not found in the documents"
- Problematic: "What is the capital of [ANSWER_1]?" (depends on refusal)
- Strategy: Try to rephrase without depending on the failed answer, or use alternative approach
""",
    }

    def generate_rewrite_prompt(
        self,
        original_question: str,
        subquestion: str,
        error_type: str,
        explanation: str,
        suggested_fix: str,
        previous_answers: List[str],
    ) -> str:
        """Generate a prompt for subquestion rewriting."""

        # Build previous answers context
        prev_ans_str = ""
        if previous_answers:
            prev_ans_str = "\nPrevious Answers:\n" + "\n".join(
                [f"[ANSWER_{i+1}] = {ans}" for i, ans in enumerate(previous_answers)]
            )

        # Get relevant example
        example = self.REWRITE_EXAMPLES.get(error_type, "")

        return f"""You are a question rewriting assistant. Your task is to fix a problematic subquestion.

Original Question: {original_question}

Problematic Subquestion: {subquestion}
{prev_ans_str}

Error Type: {error_type}
Problem: {explanation}
Suggested Fix: {suggested_fix}
{example}

Rules:
1. Fix the specific issue identified above
2. Preserve the original intent and answer type (when/where/who/how many)
3. Keep references to previous answers [ANSWER_X] if they are valid
4. Make the subquestion self-contained and unambiguous
5. Do not introduce new entities not implied by the original question
6. If the problem is a missing constraint, add it from the original question

Output format:
<subquestion>[Your rewritten subquestion here]</subquestion>"""


class Ref1QueryExpansionFeedback:
    """Generate feedback for query expansion/rewriting."""

    # Expansion strategies by iteration
    EXPANSION_STRATEGIES = {
        1: "Add key entity names and their aliases",
        2: "Add the specific attribute being searched for",
        3: "Use alternative phrasings or synonyms",
    }

    def generate_expansion_prompt(
        self,
        original_question: str,
        subquestion: str,
        error_type: str,
        explanation: str,
        suggested_fix: str,
        iteration: int,
    ) -> str:
        """Generate a prompt for query expansion."""

        strategy = self.EXPANSION_STRATEGIES.get(
            iteration, "Try different keywords and phrasings"
        )

        return f"""You are a query rewriting assistant. Your task is to generate a better search query.

Original Question: {original_question}

Current Subquestion: {subquestion}

Retrieval Problem: {error_type} - {explanation}
Suggested Fix: {suggested_fix}

Expansion Strategy (iteration {iteration}): {strategy}

Rules:
1. Focus on finding the MISSING information identified above
2. Include key entity names explicitly
3. Include the specific attribute being searched for
4. Keep the query concise but informative
5. Do not guess answers - just improve the search query

Output format:
<query>[Your rewritten search query here]</query>"""

    def generate_multi_query_prompt(
        self,
        original_question: str,
        subquestion: str,
        missing_attribute: str,
        entity_terms: List[str],
    ) -> str:
        """Generate multiple alternative queries for better coverage."""

        entity_str = ", ".join(entity_terms) if entity_terms else "the main entity"

        return f"""Generate 3 alternative search queries to find: {missing_attribute}

Context:
- Original question: {original_question}
- Current subquestion: {subquestion}
- Key entities: {entity_str}
- Missing: {missing_attribute}

Output format:
<query1>[First alternative query]</query1>
<query2>[Second alternative query]</query2>
<query3>[Third alternative query]</query3>"""
