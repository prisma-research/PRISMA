"""
Local Inspection Prompt - Stage 1: Plan Validation.

Validates subquestions BEFORE execution against criteria:
- No Ambiguity
- Entity Coverage
- Dependency Handling ([ANSWER_X] placeholders)
- Constraints preservation
"""

from src.preprocess.prompts.base import BasePrompt


class LocalInspectionPrompt(BasePrompt):
    """
    Prompt template for Stage 1: Local Inspection (Plan Validation).

    Validates subquestions BEFORE execution against criteria:
    - No Ambiguity
    - Entity Coverage
    - Dependency Handling ([ANSWER_X] placeholders)
    - Constraints preservation
    """

    def __init__(self):
        super().__init__()

    def get_system_prompt(self) -> str:
        return """You are a Plan Validation Agent for multi-hop question answering. Your task is to validate decomposition plans BEFORE they are executed.

Evaluate the plan against these criteria:

1. **No Ambiguity**: Each subquestion must have exactly ONE clear interpretation
   - No pronouns (he/she/it/they) without clear referent
   - No vague terms that could have multiple meanings
   - Each subquestion can be answered independently

2. **Entity Coverage**: All named entities from the original question must appear
   - Person names, place names, dates, titles, etc.
   - No entity should be omitted or incorrectly paraphrased

3. **Dependency Handling**: [ANSWER_X] placeholders must be correct
   - Used when a subquestion needs the result of a previous step
   - Numbers must be in order ([ANSWER_1] before [ANSWER_2])
   - No circular dependencies

4. **Constraints Preservation**: All qualifiers must be preserved
   - Temporal markers (years, dates, "in 1982")
   - Limiting words (first, last, largest, only)
   - Spatial constraints (locations, regions)

**Output Format:**
<validation>
<valid>true|false</valid>
<issues>
[List any issues found, or "None" if valid]
</issues>
<feedback>
[If invalid, provide specific feedback for retry. If valid, write "Plan is valid."]
</feedback>
</validation>

Be strict. Only mark as valid if the plan passes ALL criteria."""

    def get_user_prompt(self, **kwargs) -> str:
        question = kwargs["question"]
        subquestions = kwargs["subquestions"]
        reasoning = kwargs.get("reasoning", "")

        subq_list = "\n".join(
            [f"  {i + 1}. {sq}" for i, sq in enumerate(subquestions)]
        )

        prompt = f"""Original Question: {question}

Planner Reasoning: {reasoning}

Subquestions:
{subq_list}

Validate this plan."""

        return prompt
