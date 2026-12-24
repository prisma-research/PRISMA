"""Extract the relevance, analysis and answer sections from Solver output."""

import re
import string


def normalize_answer(s):
    """标准化答案文本：小写、去除标点、冠词和多余空格"""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def handle_punc(text):
        exclude = set(string.punctuation + "".join([u"'", u"'", u"´", u"`"]))
        return ''.join(ch if ch not in exclude else ' ' for ch in text)

    def lower(text):
        return text.lower()

    def replace_underscore(text):
        return text.replace('_', ' ')

    return white_space_fix(remove_articles(handle_punc(lower(replace_underscore(s))))).strip()


def extract_answer_arena(prediction: str) -> str:
    """
    从模型输出中提取答案

    Args:
        prediction: 模型输出，包含 <answer>...</answer> 标签

    Returns:
        提取的答案字符串，如果未找到则返回空字符串
    """
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return ''


def extract_relevance_arena(prediction: str) -> str:
    """
    从模型输出中提取相关文档 ID

    Args:
        prediction: 模型输出，包含 <relevance>...</relevance> 标签

    Returns:
        提取的相关性标签内容（如 "[1,5]"）
    """
    pattern = r"<relevance>\s*(.*?)\s*</relevance>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return ''


def extract_analysis_arena(prediction: str) -> str:
    """
    从模型输出中提取分析过程

    Args:
        prediction: 模型输出，包含 <analysis>...</analysis> 标签

    Returns:
        提取的分析内容
    """
    pattern = r"<analysis>\s*(.*?)\s*</analysis>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return ''


def parse_relevance_ids(relevance_str: str) -> list:
    """
    解析相关性字符串为 ID 列表

    Args:
        relevance_str: 如 "[1,5]" 或 "[1, 3, 5]"

    Returns:
        整数 ID 列表，如 [1, 5]
    """
    # 移除方括号并分割
    cleaned = relevance_str.strip('[]').strip()
    if not cleaned:
        return []

    try:
        ids = [int(x.strip()) for x in cleaned.split(',') if x.strip()]
        return ids
    except ValueError:
        return []
