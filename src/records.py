"""Shared JSON syntax checks. Keep scoring code outside the inference process."""


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    """Reject repeated keys instead of silently using the last supplied value."""
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate JSON field {key!r}")
        record[key] = value
    return record
