"""Extract the relevance, analysis and answer sections from Solver output."""

import re
import string


def normalize_answer(s):
    """Normalize answer text: lowercase and strip punctuation, articles and extra spaces."""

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
    """Extract the answer span from ``<answer>...</answer>`` tags."""
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return ''


def extract_relevance_arena(prediction: str) -> str:
    """Extract the cited document list from ``<relevance>...</relevance>`` tags."""
    pattern = r"<relevance>\s*(.*?)\s*</relevance>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return ''


def extract_analysis_arena(prediction: str) -> str:
    """Extract the reasoning trace from ``<analysis>...</analysis>`` tags."""
    pattern = r"<analysis>\s*(.*?)\s*</analysis>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return ''


def parse_relevance_ids(relevance_str: str) -> list:
    """Parse a relevance string such as ``'[1, 5]'`` into a list of integer IDs."""
    # Strip surrounding brackets and split on commas.
    cleaned = relevance_str.strip('[]').strip()
    if not cleaned:
        return []

    try:
        ids = [int(x.strip()) for x in cleaned.split(',') if x.strip()]
        return ids
    except ValueError:
        return []
