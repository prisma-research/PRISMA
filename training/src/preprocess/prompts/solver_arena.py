"""Solver template for relevance, analysis and answer fields."""

from src.preprocess.prompts.base import BasePrompt


class SolverArenaPrompt(BasePrompt):
    """Build the three-part Solver prompt."""

    def __init__(self):
        super().__init__()

    def get_system_prompt(self) -> str:
        """Request a relevance list, analysis and a short answer."""
        return """A conversation between User and Assistant. The user asks a question and give some references. The assistant should answer the question based on the references. 
User's input will always contain:

<question>
[The question to answer]
</question>

<references>
[References starting with numbers]
</references>

Assistant's response must contain EXACTLY three sections:

<relevance>
[List ONLY reference numbers that provide useful information in square brackets, e.g. [1,5]]
</relevance>

<analysis>
[Combine information from relevant references to build the answer. Explicitly mention which references support each claim]
</analysis>

<answer>
[Answer with ONLY a short phrase or single word. No explanations]
</answer>"""

    def get_user_prompt(self, **kwargs) -> str:
        """
        获取用户提示词模板

        Args:
            **kwargs: 必须包含 'question' 和 'documents' 参数

        Returns:
            格式化后的用户提示词
        """
        question = kwargs["question"]
        documents = kwargs["documents"]

        # Number references from one.
        refs_text = "\n".join(
            [
                f"{i}. {doc.get('title', '')}: {doc.get('contents', doc.get('paragraph_text', doc.get('text', '')))}".strip()
                for i, doc in enumerate(documents, 1)
            ]
        )

        return f"""<question>
{question}
</question>

<references>
{refs_text}
</references>"""
