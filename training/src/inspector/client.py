"""
Inspector Client - HTTP client for inspector model server.

Shares the solver vLLM server (same base model + SFT adapter).
Provides methods for all inspection stages including new 2-stage local inspectors.
"""

from typing import Dict, List, Optional

from openai import OpenAI

from src.inspector.prompts import (
    LocalInspectionPrompt,
    ShortcutInspectionPrompt,
    GlobalInspectionPrompt,
    ContextInspectionPrompt,
    ReasoningInspectionPrompt,
)
from src.inspector.extracts import (
    extract_validation_result,
    extract_shortcut_result,
    extract_global_inspection_result,
    extract_context_inspection,
    extract_reasoning_inspection,
)


class InspectorClient:
    """
    Client for the Inspector model.

    Shares the solver vLLM server (same base model + SFT adapter).
    Provides methods for all inspection stages including new 2-stage local inspectors.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8002/v1",  # Same as solver
        model_name: Optional[str] = None,
        temperature: float = 0.3,  # Lower for more deterministic inspection
        max_tokens: int = 1024,
        top_p: float = 0.9,
    ):
        """
        Initialize the inspector client.

        Args:
            base_url: vLLM server URL (shared with solver)
            model_name: Model name (auto-detected if not provided)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
        """
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

        self.client = OpenAI(base_url=base_url, api_key="not-needed")

        # Auto-detect model name
        if model_name:
            self.model_name = model_name
        else:
            models = self.client.models.list()
            if models.data:
                self.model_name = models.data[0].id
            else:
                raise ValueError(f"No models found at {base_url}")

        # Initialize prompts (legacy)
        self.local_prompt = LocalInspectionPrompt()
        self.shortcut_prompt = ShortcutInspectionPrompt()
        self.global_prompt = GlobalInspectionPrompt()

        # Initialize new 2-stage local inspector prompts
        self.plan_retrieval_prompt = ContextInspectionPrompt()
        self.execution_prompt = ReasoningInspectionPrompt()

    def _chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """Send a chat completion request."""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            top_p=self.top_p,
        )
        return response.choices[0].message.content

    def local_reflect(
        self,
        question: str,
        subquestions: List[str],
        reasoning: str = "",
    ) -> Dict:
        """
        Stage 1: Local Inspection - Validate plan before execution.

        Args:
            question: Original multi-hop question
            subquestions: Generated subquestions
            reasoning: Planner reasoning

        Returns:
            Dict with 'valid', 'issues', 'feedback', 'response'
        """
        messages = [
            {"role": "system", "content": self.local_prompt.get_system_prompt()},
            {
                "role": "user",
                "content": self.local_prompt.get_user_prompt(
                    question=question,
                    subquestions=subquestions,
                    reasoning=reasoning,
                ),
            },
        ]

        response = self._chat(messages)
        result = extract_validation_result(response)
        result["response"] = response

        return result

    def shortcut_reflect(self, subquestion: str, known_facts: str) -> Dict:
        """
        Stage 2: Shortcut Inspection - Check if answer exists in memory.

        Args:
            subquestion: Current subquestion
            known_facts: Summary of known facts from evidence store

        Returns:
            Dict with 'found', 'answer', 'source_fact', 'confidence', 'response'
        """
        messages = [
            {"role": "system", "content": self.shortcut_prompt.get_system_prompt()},
            {
                "role": "user",
                "content": self.shortcut_prompt.get_user_prompt(
                    subquestion=subquestion,
                    known_facts=known_facts,
                ),
            },
        ]

        response = self._chat(messages)
        result = extract_shortcut_result(response)
        result["response"] = response

        return result

    def global_reflect(
        self,
        question: str,
        trajectory: str,
        final_answer: str,
        evidence_summary: str = "",
    ) -> Dict:
        """
        Stage 3: Global Inspection - Analyze full trajectory.

        Args:
            question: Original multi-hop question
            trajectory: Formatted execution trajectory
            final_answer: Pipeline's final answer
            evidence_summary: Summary of collected evidence

        Returns:
            Dict with 'reason', 'answer', 'success', 'failure_category',
                   'failure_step', 'response'
        """
        messages = [
            {"role": "system", "content": self.global_prompt.get_system_prompt()},
            {
                "role": "user",
                "content": self.global_prompt.get_user_prompt(
                    question=question,
                    trajectory=trajectory,
                    final_answer=final_answer,
                    evidence_summary=evidence_summary,
                ),
            },
        ]

        response = self._chat(messages)
        result = extract_global_inspection_result(response)
        result["response"] = response

        return result

    # ==========================================
    # New 2-Stage Local Inspector Methods
    # ==========================================

    def reflect_plan_retrieval(
        self,
        original_question: str,
        subquestion: str,
        documents: List[Dict],
        subquestion_index: int = 0,
        previous_answers: List[str] = None,
    ) -> Dict:
        """
        Local Inspector A: Check subquestion quality and retrieval sufficiency.

        Runs after retrieval, before execution. Validates:
        - Is the subquestion clear and answerable?
        - Do the retrieved documents contain the needed information?

        Args:
            original_question: Original multi-hop question
            subquestion: Current subquestion (with placeholders resolved)
            documents: Retrieved documents
            subquestion_index: Index of current subquestion (0-based)
            previous_answers: Answers from previous subquestions

        Returns:
            Dict with 'error_stage', 'explanation', 'has_error', 'response'
            error_stage is one of: none, subquestion, retrieval
        """
        messages = [
            {"role": "system", "content": self.plan_retrieval_prompt.get_system_prompt()},
            {
                "role": "user",
                "content": self.plan_retrieval_prompt.get_user_prompt(
                    original_question=original_question,
                    subquestion=subquestion,
                    documents=documents,
                    subquestion_index=subquestion_index,
                    previous_answers=previous_answers or [],
                ),
            },
        ]

        response = self._chat(messages)
        result = extract_context_inspection(response)
        result["response"] = response

        return result

    def reflect_execution(
        self,
        original_question: str,
        subquestion: str,
        documents: List[Dict],
        solver_response: str,
        extracted_answer: str,
    ) -> Dict:
        """
        Local Inspector B: Check answer quality after execution.

        Runs after solver generates an answer. Validates:
        - Is the reasoning sound and supported by documents?
        - Is the extracted answer correct and concise?

        Args:
            original_question: Original multi-hop question
            subquestion: Current subquestion
            documents: Retrieved documents
            solver_response: Full solver response (with reasoning)
            extracted_answer: The extracted answer from solver

        Returns:
            Dict with 'error_stage', 'explanation', 'has_error', 'response'
            error_stage is one of: none, reasoning, extraction
        """
        messages = [
            {"role": "system", "content": self.execution_prompt.get_system_prompt()},
            {
                "role": "user",
                "content": self.execution_prompt.get_user_prompt(
                    original_question=original_question,
                    subquestion=subquestion,
                    documents=documents,
                    solver_response=solver_response,
                    extracted_answer=extracted_answer,
                ),
            },
        ]

        response = self._chat(messages)
        result = extract_reasoning_inspection(response)
        result["response"] = response

        return result


def check_inspector_server_ready(
    base_url: str = "http://localhost:8002/v1",
) -> bool:
    """
    Check if the inspector server (shared with solver) is ready.

    Args:
        base_url: Server URL

    Returns:
        True if server is responding, False otherwise
    """
    try:
        client = OpenAI(base_url=base_url, api_key="not-needed")
        models = client.models.list()
        return len(models.data) > 0
    except Exception:
        return False


def load_inspector_client(
    base_url: str = "http://localhost:8002/v1",
    **kwargs,
) -> InspectorClient:
    """
    Load inspector client, checking server availability first.

    Args:
        base_url: vLLM server URL
        **kwargs: Additional arguments for InspectorClient

    Returns:
        InspectorClient instance

    Raises:
        RuntimeError: If server is not available
    """
    if not check_inspector_server_ready(base_url):
        raise RuntimeError(f"Inspector server not available at {base_url}")
    return InspectorClient(base_url=base_url, **kwargs)
