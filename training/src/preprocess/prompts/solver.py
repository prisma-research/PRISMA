"""
Prompt template for reference selection and answer solver.
"""

from src.preprocess.prompts.base import BasePrompt


class SolverPrompt(BasePrompt):
    """Prompt template for reasoner agent."""

    def __init__(self):
        """
        Initialize the reasoner prompt.
        """
        super().__init__()

    def get_system_prompt(self) -> str:
        """
        Get the system prompt for the reasoner.

        This should be used with MS-Swift's `system` parameter to set the model's
        behavior and persona before any user messages.
        """
        return """A conversation between User and Assistant.
The User asks a question and supplies several numbered documents.
The Assistant should answer the question using these documents as evidence.

User's input always has this form:

<query>
{query}
</query>

<docs>
{docs}
</docs>

Here, <docs> contains documents labeled with numbers (1., 2., 3., ...).

The Assistant's reply is divided into exactly four tagged parts in this order:

<plan>
[Break the query into 2–5 ordered subquestions that, when answered in turn,
lead to the final answer. Each subquestion should be clear and may refer to
earlier answers as [Answer1], [Answer2], etc. Do not mention any documents here.

Example for the query:
"What major department store operates in the city where the creator of The Vegetative Sculpture I died?":

Subquestion1: Who created The Vegetative Sculpture I?

Subquestion2: In which city did [Answer1] die?

Subquestion3: What major department store operates in [Answer2]?
]
</plan>

<gold_docs>
[Write a single list of the document numbers that actually help answer the query,
in square brackets, e.g. [1,3,5]. Do not include any words or explanation.]
</gold_docs>

<reason>
[Use only the documents listed in <gold_docs> to follow the plan and justify the answer.
Combine information from these <gold_docs> to answer each subquestion in order.
For every important statement, point to the supporting documents by number,
for example: "docs [2,3] indicate Subquestion1 that ..., doc [3] confirms Subquestion2 that ...".]
</reason>

<answer>
[Give only a short phrase or a single word that directly answers the query.
Do not repeat the reasoning or add any explanation.]
</answer>"""

    def get_user_prompt(self, **kwargs) -> str:
        """Get the user prompt template"""
        question = kwargs["question"]
        documents = kwargs["documents"]
        docs_text = "\n".join(
            [
                f"[{i}] {doc.get('title', '')}: {doc.get('contents', doc.get('paragraph_text', doc.get('text', '')))}".strip()
                for i, doc in enumerate(documents, 1)
            ]
        )
        return f""""**User**:
    
<query>
{question}
</query>

<docs>
{documents}
</docs>"""
