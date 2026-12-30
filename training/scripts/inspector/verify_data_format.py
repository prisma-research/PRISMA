"""Check three-turn Inspector SFT conversations and report their stage counts."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.inspector.sft_released import TARGET
from src.qa_scoring import unique_keys


def verify_sample(sample: dict, sample_idx: int) -> list[str]:
    """Check all SFT turns before examining the assistant's XML."""
    messages = sample.get("messages") if isinstance(sample, dict) else None
    if not isinstance(messages, list) or len(messages) != 3:
        return [f"Sample {sample_idx}: expected three SFT messages"]
    for role, msg in zip(("system", "user", "assistant"), messages):
        if (
            not isinstance(msg, dict)
            or msg.get("role") != role
            or not isinstance(msg.get("content"), str)
            or not msg["content"].strip()
        ):
            return [f"Sample {sample_idx}: invalid {role} message"]
    target = TARGET.fullmatch(messages[-1]["content"])
    if (
        not target
        or not target[2].strip()
        or (target[1] == "none" and target[2].strip().upper() != "OK")
    ):
        return [f"Sample {sample_idx}: invalid Inspector target"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        type=Path,
        default=Path("data/data_train/inspector/em1_inspector_sft_train.jsonl"),
    )
    parser.add_argument(
        "--num-samples", type=int, default=0, help="Examples to display"
    )
    args = parser.parse_args()
    if args.num_samples < 0:
        parser.error("--num-samples must be nonnegative")
    counts = Counter()
    samples = []
    try:
        with args.file.open(encoding="utf-8-sig") as stream:
            for n, line in enumerate(stream, 1):
                sample = json.loads(line, object_pairs_hook=unique_keys)
                errors = verify_sample(sample, n)
                if errors:
                    raise ValueError(errors[0])
                counts[TARGET.fullmatch(sample["messages"][-1]["content"])[1]] += 1
                samples.append(sample)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.file}: {exc}")
    if not samples:
        parser.error("empty SFT dataset")
    print(f"Validated {len(samples)} SFT conversations. Stages: {dict(counts)}")
    for sample in random.sample(samples, min(args.num_samples, len(samples))):
        for msg in sample["messages"]:
            print(f"{msg['role']}: {msg['content'][:300]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
