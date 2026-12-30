"""Distinguish annotations inferred from a stage from measured answer scores."""


def estimate_outcomes(inspections: list[dict]) -> dict:
    """Use only the predicted error stage when no labeled trace is supplied."""
    records = {}
    for sample in inspections:
        sid = sample["id"]
        if sid in records:
            raise ValueError(f"duplicate inspection id {sid!r}")
        records[sid] = {
            "estimated_match": sample["metadata"]["model_error_stage"] == "none"
        }
    return records


def describe_outcome(outcome: dict) -> str:
    """Label the value consistently in judge prompts and decision caches."""
    fields = {"estimated_match", "exact_match"}.intersection(outcome)
    if len(fields) != 1:
        raise ValueError("expected exactly one outcome")
    field = fields.pop()
    if not isinstance(outcome[field], bool):
        raise ValueError("expected a boolean outcome")
    label = "EM" if field == "exact_match" else "Stage-based estimate"
    return f"{label}={outcome[field]}"
