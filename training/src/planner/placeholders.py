"""Share trace utilities across the two separate src packages."""

from pathlib import Path
from runpy import run_path

_tools = run_path(str(Path(__file__).resolve().parents[3] / "src/trace_dependencies.py"))
find_placeholder_indices = _tools["find_placeholder_indices"]
replace_answer_placeholders = _tools["replace_answer_placeholders"]
has_failed_bridge = _tools["has_failed_bridge"]
