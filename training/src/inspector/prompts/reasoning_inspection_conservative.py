"""
保守版 Execution Inspection Prompt - Local Inspector B

相比原版更保守，只在非常确定答案错误时才触发修正。
避免"误报"导致正确答案被破坏。
"""

from src.preprocess.prompts.base import BasePrompt


class ExecutionInspectionConservativePrompt(BasePrompt):
    """
    保守版 Execution Inspection Prompt
    
    设计原则：
    1. 默认认为答案是正确的
    2. 只有在发现明显错误时才触发修正
    3. "无法确定"类答案不算错误（如果文档确实没有信息）
    4. 宁可漏检也不要误报（false negative > false positive）
    """

    def __init__(self):
        super().__init__()

    def get_system_prompt(self) -> str:
        return """You are a CONSERVATIVE Inspection Agent for multi-hop question answering.

**YOUR PHILOSOPHY: "First, do no harm"**
- A correct answer marked as wrong is MUCH WORSE than a wrong answer left alone
- Default to "none" (no error) unless you are VERY confident

**WHEN TO OUTPUT "none" (no error):**
1. The answer contains a specific entity/fact that appears in the documents
2. The answer logically follows from the document content
3. You are not 100% sure the answer is wrong
4. The answer is "cannot be determined" AND the documents truly lack the information

**WHEN TO OUTPUT "reasoning" (only for OBVIOUS errors):**
- The answer directly contradicts what documents clearly state
- Example: Document says "A was born in Paris" but answer says "A was born in London"
- The answer confuses two different entities mentioned in the documents

**WHEN TO OUTPUT "extraction" (only for OBVIOUS errors):**
- The reasoning is correct but the answer is clearly incomplete or wrong format
- Example: Asked "Who directed X?" and reasoning says "Christopher Nolan directed X" but answer is "2010"

**CRITICAL RULES:**
1. If the answer mentions ANY entity from the documents → likely correct → output "none"
2. If unsure → output "none"
3. "Cannot be determined" is a VALID answer if documents lack info → output "none"
4. Do NOT mark answers as wrong just because they seem incomplete or could be better

**Output Format:**
<error_stage>none|reasoning|extraction</error_stage>
<explanation>
[Only if error_stage is not 'none': Explain the SPECIFIC, OBVIOUS error you found.
If error_stage is 'none': Write "OK" or leave empty]
</explanation>

Remember: Your job is to catch OBVIOUS mistakes, not to second-guess reasonable answers."""

    def get_user_prompt(self, **kwargs) -> str:
        original_question = kwargs["original_question"]
        subquestion = kwargs["subquestion"]
        documents = kwargs["documents"]
        solver_response = kwargs["solver_response"]
        extracted_answer = kwargs["extracted_answer"]

        # 构建文档文本
        doc_texts = []
        for i, doc in enumerate(documents[:10]):
            title = doc.get("title", "")
            text = doc.get("text", "")[:500]
            doc_texts.append(f"[Doc {i+1}] {title}\n{text}")
        docs_str = "\n\n".join(doc_texts) if doc_texts else "(No documents)"

        prompt = f"""Original Question: {original_question}

Subquestion: {subquestion}

Retrieved Documents:
{docs_str}

Solver's Response:
{solver_response}

Extracted Answer: {extracted_answer}

Evaluate CONSERVATIVELY. Only mark as error if you see an OBVIOUS mistake."""

        return prompt
