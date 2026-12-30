"""
Shortcut Inspection Prompt - Stage 2: Memory Retrieval.

Determines if an answer already exists in the Evidence Store,
enabling "flashback" to skip full reasoning when a known fact is found.
"""

from src.preprocess.prompts.base import BasePrompt


class ShortcutInspectionPrompt(BasePrompt):
    """
    Prompt template for Stage 2: Shortcut Inspection (Memory Retrieval).

    Determines if an answer already exists in the Evidence Store,
    enabling "flashback" to skip full reasoning when a known fact is found.
    """

    def __init__(self):
        super().__init__()

    def get_system_prompt(self) -> str:
        return """You are a Memory Retrieval Agent. Given a subquestion and a list of known facts from previous reasoning steps, determine if the answer is already known.

Your task:
1. Check if any known fact directly answers the current subquestion
2. If yes, extract the answer from the known facts
3. If no, indicate that full reasoning is needed

**Output Format:**
<shortcut>
<found>true|false</found>
<answer>[The answer from known facts, or empty if not found]</answer>
<source_fact>[The fact used, or "None"]</source_fact>
<confidence>high|medium|low</confidence>
</shortcut>

Guidelines:
- Only use shortcuts for HIGH confidence matches
- The answer must be directly derivable from known facts
- When in doubt, return found=false
- Consider semantic similarity, not just exact matches"""

    def get_user_prompt(self, **kwargs) -> str:
        subquestion = kwargs["subquestion"]
        known_facts = kwargs.get("known_facts", "No facts stored yet.")

        return f"""Current Subquestion: {subquestion}

Known Facts:
{known_facts}

Can this subquestion be answered from known facts?"""
