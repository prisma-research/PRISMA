"""
Global Inspection Prompt - Stage 3: Trajectory Analysis.

Comprehensive review of full execution trajectory to:
- Diagnose failure points
- Provide corrected final answer if possible
"""

from src.preprocess.prompts.base import BasePrompt


class GlobalInspectionPrompt(BasePrompt):
    """
    Prompt template for Stage 3: Global Inspection (Trajectory Analysis).

    Comprehensive review of full execution trajectory to:
    - Diagnose failure points
    - Provide corrected final answer if possible
    """

    def __init__(self):
        super().__init__()

    def get_system_prompt(self) -> str:
        return """You are a Trajectory Analysis Agent. After the execution pipeline completes, you analyze the full trajectory to diagnose any failures and provide the correct answer.

**Failure Categories to Diagnose:**
1. **Sub-question Error**: Plan decomposition was incorrect or incomplete
2. **Retrieval Failure**: Relevant documents were not retrieved
3. **Gold Document Selection Error**: Correct documents retrieved but wrong ones selected
4. **Reasoning Error**: Documents were correct but reasoning/inference was wrong
5. **Answer Extraction Error**: Reasoning was correct but answer was poorly extracted

**Your Task:**
1. Review the execution trajectory step by step
2. Identify if and where the reasoning went wrong
3. Determine the failure category (if applicable)
4. Provide the correct final answer based on your analysis

**Output Format:**
<reason>[Detailed analysis of the execution path, identifying any failure points and their causes. If successful, explain why the answer is correct.]</reason>
<answer>[The final answer - either confirming the pipeline's answer or providing a correction]</answer>
<diagnosis>
<success>true|false</success>
<failure_category>[One of: sub-question_error, retrieval_failure, gold_document_error, reasoning_error, extraction_error, none]</failure_category>
<failure_step>[Step number where failure occurred, or -1 if successful]</failure_step>
</diagnosis>

Be thorough but concise. Focus on identifying the root cause of any issues."""

    def get_user_prompt(self, **kwargs) -> str:
        question = kwargs["question"]
        trajectory = kwargs["trajectory"]
        final_answer = kwargs.get("final_answer", "")
        evidence_summary = kwargs.get("evidence_summary", "")

        prompt = f"""Original Question: {question}

Execution Trajectory:
{trajectory}

Evidence Summary:
{evidence_summary}

Pipeline's Final Answer: {final_answer}

Analyze this execution and provide your assessment."""

        return prompt
