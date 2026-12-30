#!/usr/bin/env python3
"""Reproduce the full-parameter Inspector SFT warm start for the 200-step GRPO run.

Run with --dry-run to view the settings offline. Supply --model, --dataset
and --output-dir together to check local paths and SFT records as well.
Only the training command loads the tokenizer, model and CUDA libraries.
"""

import argparse
import json
import math
from pathlib import Path
import random
import re
from typing import Iterator


EXAMPLES = 4937
EPOCHS = 2
BATCH = 1
ACCUMULATION = 16
MAX_LENGTH = 4096
LR = 1e-5
SEED = 42
STEPS = (EXAMPLES * EPOCHS) // (BATCH * ACCUMULATION)
TARGET = re.compile(
    r"\s*<error_stage>\s*(none|subquestion|retrieval|reasoning|extraction)"
    r"\s*</error_stage>\s*<explanation>(.*?)</explanation>\s*",
    re.DOTALL,
)


def read_messages(path: Path) -> Iterator[list[dict]]:
    """Validate each teacher conversation before it enters the training pool."""
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            location = f"{path}:{line_number}"
            row = json.loads(line)
            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"{location} expected a three-message conversation")
            for role, msg in zip(("system", "user", "assistant"), messages):
                if (
                    not isinstance(msg, dict)
                    or msg.get("role") != role
                    or not isinstance(msg.get("content"), str)
                    or not msg["content"].strip()
                ):
                    raise ValueError(f"{location} invalid {role} message")
            match = TARGET.fullmatch(messages[-1]["content"])
            if (
                not match
                or not match[2].strip()
                or (match[1] == "none" and match[2].strip().upper() != "OK")
            ):
                raise ValueError(f"{location} invalid Inspector target")
            yield messages


def validate_paths(model: Path, dataset: Path, output: Path) -> None:
    """Require local inputs, the released SFT budget and a fresh destination."""
    if not model.is_dir() or not (model / "config.json").is_file():
        raise ValueError("Provide a local base model directory with config.json")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output}")
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    count = sum(1 for _ in read_messages(dataset))
    if count != EXAMPLES:
        raise ValueError(f"Expected {EXAMPLES} SFT examples, found {count}")


def build_examples(tokenizer, dataset: Path, max_len: int = MAX_LENGTH) -> list:
    """Mask the prompt and truncate only its left side, preserving every target."""
    examples = []
    for i, messages in enumerate(read_messages(dataset), 1):
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        full = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        prompt = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        size = len(prompt)
        if size >= len(full) or full[:size] != prompt:
            raise ValueError(f"{dataset}:{i} inconsistent chat template prefix")
        overflow = max(0, len(full) - max_len)
        if overflow >= size:
            raise ValueError(f"{dataset}:{i} assistant target exceeds context budget")
        examples.append((full[overflow:], [-100] * (size - overflow) + full[size:]))
    return examples


def batches(examples: list, epochs: int = EPOCHS) -> Iterator[tuple]:
    """Reproduce the original order and update boundaries across both epochs."""
    micro = 0
    for _ in range(epochs):
        random.shuffle(examples)
        for index, example in enumerate(examples):
            micro += 1
            yield index == 0, example, micro % ACCUMULATION == 0


def train(model_path: Path, dataset: Path, output: Path) -> None:
    """Train one example per microbatch on a single GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.optimization import Adafactor

    random.seed(SEED)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    examples = build_examples(tokenizer, dataset)
    if len(examples) != EXAMPLES:
        raise ValueError("SFT dataset size changed after validation")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    optimizer = Adafactor(
        model.parameters(),
        lr=LR,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        clip_threshold=1.0,
    )
    output.mkdir(parents=True, exist_ok=False)
    step = 0
    running = 0.0
    for epoch_start, (ids, labels), update in batches(examples):
        # The original loop cleared gradients at each epoch boundary while
        # retaining the global microbatch counter. The last partial group
        # receives no extra optimizer update.
        if epoch_start:
            optimizer.zero_grad(set_to_none=True)
        tokens = torch.tensor([ids], dtype=torch.long, device="cuda")
        loss = model(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            labels=torch.tensor([labels], dtype=torch.long, device="cuda"),
        ).loss
        (loss / ACCUMULATION).backward()
        running += loss.item()
        if update:
            if not math.isfinite(running):
                raise ArithmeticError("Non-finite training loss")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 5 == 0:
                print(
                    f"step {step}/{STEPS} loss={running / ACCUMULATION:.4f}", flush=True
                )
            running = 0.0
    if step != STEPS:
        raise RuntimeError(f"Expected {STEPS} updates, completed {step}")
    checkpoint = output / f"checkpoint-{step}"
    model.config.use_cache = True
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    print(f"Saved {checkpoint}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = (args.model, args.dataset, args.output_dir)
    if any(paths) or not args.dry_run:
        if not all(paths):
            parser.error("Supply --model, --dataset and --output-dir together")
        validate_paths(*paths)
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    examples=EXAMPLES,
                    num_train_epochs=EPOCHS,
                    optimizer_steps=STEPS,
                    checkpoint=f"checkpoint-{STEPS}",
                    per_device_train_batch_size=BATCH,
                    gradient_accumulation_steps=ACCUMULATION,
                    learning_rate=LR,
                    max_length=MAX_LENGTH,
                    optimizer="adafactor",
                    train_type="full",
                    bf16=True,
                    seed=SEED,
                    inputs_checked=all(paths),
                )
            )
        )
        return
    train(*paths)


if __name__ == "__main__":
    main()
