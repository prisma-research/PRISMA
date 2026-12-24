"""Keep Planner demonstrations aligned with the training template."""

import re
from pathlib import Path

from src.planner.extracts import extract_reasoning, extract_subquestions
from src.preprocess.prompts.planner import PlannerPrompt

ROOT = Path(__file__).resolve().parents[1]


def test_training_and_inference_use_the_same_planner_template():
    template = Path("src/preprocess/prompts/planner.py")
    assert (ROOT / template).read_bytes() == (ROOT / "training" / template).read_bytes()


def test_planner_examples_are_complete_dependency_ordered_plans():
    system = PlannerPrompt().get_system_prompt()
    examples = re.split(r"^### Example \d+:\s*$", system, flags=re.M)[1:]
    expected = [
        [[], [1]],
        [[], [1], [2], [3]],
        [[], [], [1, 2]],
        [[], [1], [], [3], [2, 4]],
    ]
    assert len(examples) == len(expected)
    questions = set()
    for example, dependencies in zip(examples, expected):
        title = re.findall(r'^Question: "(.+?)"$', example, flags=re.M)
        assert len(title) == 1
        questions.add(title[0])
        assert extract_reasoning(example)
        assert "<answer>" not in example.lower()
        hops = extract_subquestions(example)
        actual = [
            sorted(int(n) for n in re.findall(r"\[Answer(\d+)\]", hop)) for hop in hops
        ]
        assert actual == dependencies
    assert len(questions) == len(expected)
