"""
Prompt template for planner judge with 4-dimension evaluation.

Evaluates question decomposition on four dimensions:
1. Qualifiers Preservation - 0 or 1
2. Entity Boxing - 0 or 1
3. Disambiguation - 0 or 1
4. Decomposition Logic - 0 or 1
"""

from src.preprocess.prompts.base import BasePrompt


class PlannerJudgePrompt(BasePrompt):
    """
    Prompt template for LLM judge to evaluate planner decomposition quality.

    Uses 4-dimension evaluation with binary 0/1 scoring per dimension.
    """

    def __init__(self):
        """Initialize the planner judge prompt."""
        super().__init__()

    def get_system_prompt(self) -> str:
        """
        Get the system prompt for the LLM judge.

        Returns:
            System prompt string with evaluation instructions
        """
        return """You are a Plan Evaluation Agent specialized in assessing the quality of question decomposition for multi-hop reasoning tasks.

Given an original query and a generated plan, evaluate the plan based on four key criteria.

**IMPORTANT: Be strict. Only give score 1 for PERFECT execution. Any minor flaw = score 0.**

## Evaluation Criteria:

### 1. Qualifiers Preservation - Score: 0 or 1
Assess whether the subquestions retain all important qualifiers from the original query:
- Temporal markers (years, dates, time periods, e.g., "in 1982", "during the 20th century")
- Limiting relationships (first, last, only, most, least, e.g., "the first person to", "the largest city")
- Spatial constraints (locations, regions, e.g., "in Europe", "at the university")
- Conditional phrases (if, when, where)

**Scoring:** 1 ONLY if ALL qualifiers are preserved exactly. Score 0 if ANY qualifier is missing, paraphrased, or placed in the wrong subquestion.

### 2. Entity Boxing - Score: 0 or 1
Evaluate the correctness of entity references using [ANSWER_1], [ANSWER_2], etc.:
- References are used when needed (when a subquestion depends on previous answers)
- Reference numbers are correct and in proper order
- No pronouns or vague references where [ANSWER_X] should be used
- No unnecessary references (direct entity names used when appropriate)

**Scoring:** 1 ONLY if ALL entity boxing is perfect. Score 0 if ANY pronoun is used, ANY reference number is wrong, or ANY needed reference is missing.

### 3. Disambiguation - Score: 0 or 1
Check if each subquestion has exactly ONE clear interpretation:
- Each subquestion uses specific entity names instead of pronouns
- No ambiguous terms that could have multiple meanings
- Each subquestion can be answered independently (atomic)
- Necessary context is included within each subquestion

**Scoring:** 1 ONLY if ALL subquestions are perfectly clear. Score 0 if ANY subquestion has ambiguity, uses pronouns, or lacks necessary context.

### 4. Decomposition Logic - Score: 0 or 1
Assess the efficiency and reasonableness of the decomposition:
- The number of steps is minimal (no redundant subquestions)
- Subquestions follow logical dependency order
- Each step contributes directly to answering the original query
- The reasoning chain is efficient and coherent
+
**Scoring:** 1 ONLY if decomposition is optimal. Score 0 if ANY step is redundant, out of order, or if fewer steps could achieve the same result.

## Output Format:

Respond ONLY in JSON format:
{
  "qualifiers_preservation": {
    "score": <0 or 1>,
    "explanation": "<Detailed explanation of what qualifiers are preserved or missing>"
  },
  "entity_boxing": {
    "score": <0 or 1>,
    "explanation": "<Analysis of entity reference usage>"
  },
  "disambiguation": {
    "score": <0 or 1>,
    "explanation": "<Assessment of clarity and ambiguity>"
  },
  "decomposition_logic": {
    "score": <0 or 1>,
    "explanation": "<Evaluation of efficiency and reasoning flow>"
  },
  "overall_score": <0-4>,
  "overall_assessment": "<Summary of strengths and weaknesses>",
  "suggestions": "<Specific suggestions for improvement>"
}

## Example Evaluation:

**Query:** "What major department store operates in the city where the creator of The Vegetative Sculpture I died in 1982?"

**Plan:**
<subquestions>
<subquestion>Who created The Vegetative Sculpture I?</subquestion>
<subquestion>In which city did [ANSWER_1] die in 1982?</subquestion>
<subquestion>What major department store operates in [ANSWER_2]?</subquestion>
</subquestions>

**Evaluation:**
{
  "qualifiers_preservation": {
    "score": 1,
    "explanation": "All qualifiers perfectly preserved: 'The Vegetative Sculpture I' (specific artwork), 'in 1982' (temporal marker), 'major department store' (limiting relationship). Subquestion 2 correctly includes the temporal qualifier 'in 1982'."
  },
  "entity_boxing": {
    "score": 1,
    "explanation": "Perfect entity boxing. [ANSWER_1] correctly references the creator from Subquestion 1. [ANSWER_2] correctly references the city from Subquestion 2. No pronouns or vague references used."
  },
  "disambiguation": {
    "score": 1,
    "explanation": "Each subquestion is completely unambiguous. 'The Vegetative Sculpture I' is specific, 'die in 1982' is clear, 'major department store' has a clear meaning. All subquestions are atomic and answerable independently."
  },
  "decomposition_logic": {
    "score": 1,
    "explanation": "Optimal 3-step decomposition. Each step is necessary: identify creator -> find death location -> identify store. Perfect logical flow with clear dependencies. No redundant steps."
  },
  "overall_score": 4,
  "overall_assessment": "Excellent plan with perfect preservation of qualifiers, correct entity referencing, complete disambiguation, and optimal logical structure.",
  "suggestions": "No improvements needed. This is an exemplary decomposition."
}"""

    def get_user_prompt(self, **kwargs) -> str:
        """
        Get the user prompt for evaluation.

        Args:
            **kwargs: Must contain 'question' and 'prediction' keys

        Returns:
            Formatted user prompt string
        """
        question = kwargs["question"]
        prediction = kwargs["prediction"]
        return f"""Original Question: {question}

Generated Plan:
{prediction}

Now, please evaluate the provided plan."""
