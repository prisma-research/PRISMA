"""
Planner Client - HTTP client for planner model server.

Provides an interface to call the planner model deployed via swift deploy/vLLM.
"""

from typing import Dict, List, Optional

from openai import OpenAI

from src.preprocess.prompts.planner import PlannerPrompt
from src.planner.placeholders import replace_answer_placeholders
from src.planner.extracts import extract_subquestions, extract_reasoning


class PlannerClient:
    """Client for the planner model server."""

    def __init__(
        self,
        base_url: str = "http://localhost:8001/v1",
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.9,
    ):
        """
        Initialize the planner client.

        Args:
            base_url: vLLM server URL (e.g., "http://localhost:8001/v1")
            model_name: Model name (auto-detected if not provided)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
        """
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

        # Initialize OpenAI client
        self.client = OpenAI(
            base_url=base_url,
            api_key="not-needed"  # vLLM doesn't require API key
        )

        # Auto-detect model name if not provided
        if model_name:
            self.model_name = model_name
        else:
            models = self.client.models.list()
            if models.data:
                self.model_name = models.data[0].id
            else:
                raise ValueError(f"No models found at {base_url}")

        self.prompt_template = PlannerPrompt()

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Send a chat completion request.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Override default temperature
            max_tokens: Override default max_tokens

        Returns:
            Generated response text
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            top_p=self.top_p,
        )
        return response.choices[0].message.content

    def plan(self, question: str) -> Dict:
        """
        Generate a plan (subquestions) for a question.

        Args:
            question: The multi-hop question to decompose

        Returns:
            Dict with:
                - response: Raw model response
                - reasoning: Extracted reasoning
                - subquestions: List of extracted subquestions
        """
        messages = [
            {"role": "system", "content": self.prompt_template.get_system_prompt()},
            {"role": "user", "content": self.prompt_template.get_user_prompt(question=question)},
        ]

        response = self.chat(messages)

        return {
            "response": response,
            "reasoning": extract_reasoning(response),
            "subquestions": extract_subquestions(response),
        }

    def regenerate_from_index(
        self,
        question: str,
        previous_subquestions: List[str],
        previous_answers: List[str],
        feedback: str,
    ) -> List[str]:
        """
        Regenerate subquestions from a given index with feedback.

        Called when Local Inspector A detects a subquestion error.
        Regenerates only the remaining subquestions, not the entire plan.

        Args:
            question: Original multi-hop question
            previous_subquestions: Subquestions that were already successful
            previous_answers: Answers to the previous subquestions
            feedback: Explanation of what was wrong with the failed subquestion

        Returns:
            List of new subquestions (to replace subquestions from current index onward)
        """
        # Build context of what was already done
        context_parts = []
        for i, (subq, ans) in enumerate(zip(previous_subquestions, previous_answers)):
            context_parts.append(f"Subquestion {i+1}: {subq}")
            context_parts.append(f"Answer {i+1}: {ans}")

        context = "\n".join(context_parts) if context_parts else "No previous subquestions yet."

        # Build the regeneration prompt
        regeneration_prompt = f"""The original question is: {question}

Previous successful decomposition:
{context}

The next subquestion had an issue:
{feedback}

Please regenerate the remaining subquestions starting from subquestion {len(previous_subquestions) + 1}.
Use [ANSWER_1], [ANSWER_2], etc. to reference previous answers where {len(previous_answers)} answers are already available.

Output ONLY the remaining subquestions in XML format:
<subquestions>
<subquestion>[Your subquestion here]</subquestion>
</subquestions>"""

        messages = [
            {"role": "system", "content": self.prompt_template.get_system_prompt()},
            {"role": "user", "content": regeneration_prompt},
        ]

        response = self.chat(messages)

        return extract_subquestions(response)


def check_planner_server_ready(base_url: str = "http://localhost:8001/v1") -> bool:
    """
    Check if the planner server is ready.

    Args:
        base_url: Server URL (e.g., "http://localhost:8001/v1")

    Returns:
        True if server is responding, False otherwise
    """
    try:
        client = OpenAI(base_url=base_url, api_key="not-needed")
        models = client.models.list()
        return len(models.data) > 0
    except Exception:
        return False


def load_planner_client(
    base_url: str = "http://localhost:8001/v1",
    **kwargs
) -> PlannerClient:
    """
    Load planner client, checking server availability first.

    Args:
        base_url: vLLM server URL
        **kwargs: Additional arguments for PlannerClient

    Returns:
        PlannerClient instance

    Raises:
        RuntimeError: If server is not available
    """
    if not check_planner_server_ready(base_url):
        raise RuntimeError(f"Planner server not available at {base_url}")
    return PlannerClient(base_url=base_url, **kwargs)
