"""
Solver Client - HTTP client for solver model server.

Provides an interface to call the solver model deployed via swift deploy/vLLM.
"""

from typing import Dict, List, Optional

from openai import OpenAI

from src.preprocess.prompts.solver_prisma import SolverPrompt
from src.solver.extracts import extract_answer


class SolverClient:
    """Client for the solver model server."""

    def __init__(
        self,
        base_url: str = "http://localhost:8002/v1",
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.9,
    ):
        """
        Initialize the solver client.

        Args:
            base_url: vLLM server URL (e.g., "http://localhost:8002/v1")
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

        self.prompt_template = SolverPrompt()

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

    def execute(self, question: str, documents: List[Dict]) -> Dict:
        """
        Execute a question with retrieved documents.

        Args:
            question: The (sub)question to answer
            documents: List of document dicts with 'title' and 'contents'/'text'

        Returns:
            Dict with:
                - response: Raw model response
                - answer: Extracted answer
        """
        messages = [
            {"role": "system", "content": self.prompt_template.get_system_prompt()},
            {"role": "user", "content": self.prompt_template.get_user_prompt(
                question=question,
                documents=documents
            )},
        ]

        response = self.chat(messages)

        return {
            "response": response,
            "answer": extract_answer(response),
        }

    def execute_with_feedback(
        self,
        subquestion: str,
        documents: List[Dict],
        feedback: str,
        error_type: str,
    ) -> Dict:
        """
        Execute with feedback from Local Inspector B.

        Called when the inspector detects an error in the previous answer.
        Appends the feedback to help the solver correct its mistake.

        Args:
            subquestion: The subquestion to answer
            documents: List of document dicts
            feedback: Explanation of what was wrong
            error_type: Type of error ('reasoning' or 'extraction')

        Returns:
            Dict with:
                - response: Raw model response
                - answer: Extracted answer
        """
        # Build feedback instruction based on error type
        if error_type == "reasoning":
            feedback_instruction = f"""IMPORTANT: Your previous answer had a reasoning error.
Issue: {feedback}

Please re-read the documents carefully and provide a corrected answer with sound reasoning."""
        elif error_type == "extraction":
            feedback_instruction = f"""IMPORTANT: Your previous answer had an extraction error.
Issue: {feedback}

Please provide a more precise, concise answer that directly addresses the question.
The answer should be brief and to the point - avoid unnecessary context or explanations."""
        else:
            feedback_instruction = f"""IMPORTANT: Your previous answer had an issue.
Issue: {feedback}

Please provide a corrected answer."""

        # Build the user prompt with feedback appended
        base_user_prompt = self.prompt_template.get_user_prompt(
            question=subquestion,
            documents=documents
        )
        user_prompt_with_feedback = f"{base_user_prompt}\n\n{feedback_instruction}"

        messages = [
            {"role": "system", "content": self.prompt_template.get_system_prompt()},
            {"role": "user", "content": user_prompt_with_feedback},
        ]

        response = self.chat(messages)

        return {
            "response": response,
            "answer": extract_answer(response),
        }


def check_solver_server_ready(base_url: str = "http://localhost:8002/v1") -> bool:
    """
    Check if the solver server is ready.

    Args:
        base_url: Server URL (e.g., "http://localhost:8002/v1")

    Returns:
        True if server is responding, False otherwise
    """
    try:
        client = OpenAI(base_url=base_url, api_key="not-needed")
        models = client.models.list()
        return len(models.data) > 0
    except Exception:
        return False


def load_solver_client(
    base_url: str = "http://localhost:8002/v1",
    **kwargs
) -> SolverClient:
    """
    Load solver client, checking server availability first.

    Args:
        base_url: vLLM server URL
        **kwargs: Additional arguments for SolverClient

    Returns:
        SolverClient instance

    Raises:
        RuntimeError: If server is not available
    """
    if not check_solver_server_ready(base_url):
        raise RuntimeError(f"Solver server not available at {base_url}")
    return SolverClient(base_url=base_url, **kwargs)
