import re


def extract_answer(prediction):
    """
    Extract answer text from executor output.

    Args:
        prediction: Executor output string with <answer> tags

    Returns:
        Extracted answer string, or empty string if not found
    """
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1)
    else:
        return ""
