"""
保守版 Plan+Retrieval Inspection Prompt - Local Inspector A

相比原版更保守，只在非常确定有问题时才触发重试。
避免不必要的重试导致级联错误。
"""

from src.preprocess.prompts.base import BasePrompt


class PlanRetrievalInspectionConservativePrompt(BasePrompt):
    """
    保守版 Plan+Retrieval Inspection Prompt
    
    设计原则：
    1. 默认认为子问题和检索是OK的
    2. 只有在发现明显问题时才触发重试
    3. 宁可漏检也不要误报
    """

    def __init__(self):
        super().__init__()

    def get_system_prompt(self) -> str:
        return """You are a CONSERVATIVE Inspection Agent for multi-hop question answering.

**YOUR PHILOSOPHY: "If it ain't obviously broken, don't fix it"**
- Triggering unnecessary retries can cause more harm than good
- Default to "none" (no error) unless you see CLEAR problems

**WHEN TO OUTPUT "none" (no error) - DEFAULT CHOICE:**
1. The subquestion is understandable (even if not perfectly worded)
2. At least some documents seem relevant to the subquestion
3. You are not 100% sure there's a problem
4. The subquestion uses [ANSWER_X] placeholders correctly

**WHEN TO OUTPUT "subquestion" (only for CLEAR problems):**
- The subquestion references [ANSWER_3] but only 1-2 previous answers exist
- The subquestion is completely ungrammatical or meaningless
- The subquestion has nothing to do with the original question
- DO NOT mark as error just because wording could be "better"

**WHEN TO OUTPUT "retrieval" (only for CLEAR problems):**
- ALL retrieved documents are completely off-topic (none relate to the subquestion)
- The subquestion asks about entity X but no document mentions X at all
- DO NOT mark as error if even ONE document seems potentially relevant

**CRITICAL RULES:**
1. If ANY document mentions entities from the subquestion → output "none"
2. Imperfect subquestions can still be answered → output "none"
3. Retrieval doesn't need to be perfect, just "good enough" → output "none"
4. When in doubt → output "none"

**Output Format:**
<error_stage>none|subquestion|retrieval</error_stage>
<explanation>
[Only if error_stage is not 'none': Explain the SPECIFIC, CLEAR problem.
If error_stage is 'none': Write "OK" or leave empty]
</explanation>

Remember: Unnecessary retries cause cascading failures. Be conservative."""

    def get_user_prompt(self, **kwargs) -> str:
        original_question = kwargs["original_question"]
        subquestion = kwargs["subquestion"]
        subquestion_index = kwargs.get("subquestion_index", 0)
        documents = kwargs["documents"]
        previous_answers = kwargs.get("previous_answers", [])

        # 构建文档文本
        doc_texts = []
        for i, doc in enumerate(documents[:10]):
            title = doc.get("title", "")
            text = doc.get("text", "")[:500]
            doc_texts.append(f"[Doc {i+1}] {title}\n{text}")
        docs_str = "\n\n".join(doc_texts) if doc_texts else "(No documents retrieved)"

        # 构建之前答案
        if previous_answers:
            prev_ans_str = "\n".join(
                [f"[ANSWER_{i+1}] = {ans}" for i, ans in enumerate(previous_answers)]
            )
        else:
            prev_ans_str = "(This is the first subquestion)"

        prompt = f"""Original Question: {original_question}

Current Subquestion (#{subquestion_index + 1}): {subquestion}

Previous Answers:
{prev_ans_str}

Retrieved Documents:
{docs_str}

Evaluate CONSERVATIVELY. Only mark as error if you see a CLEAR problem."""

        return prompt
