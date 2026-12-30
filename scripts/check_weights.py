"""Verify files from the pinned PRISMA model release."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def verify(root: Path, known: dict) -> dict:
    seen = {}
    for name, expected in known.items():
        h = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for data in iter(lambda: stream.read(8 << 20), b""):
                h.update(data)
        seen[name] = h.hexdigest()
        if seen[name] != expected:
            raise ValueError(f"Different public release tensor file: {name}")
    for folder in {Path(name).parent for name in known}:
        files = {
            str(f.relative_to(root)) for f in (root / folder).glob("*.safetensors")
        }
        if files != {name for name in known if Path(name).parent == folder}:
            raise ValueError(f"Unexpected tensor files in {folder}")
    return seen


def verify_metadata(root: Path, known: dict) -> int:
    """Check each non-weight file listed in the release manifest."""
    for name, expected in known.items():
        path = root / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Missing or changed public model file: {name}")
    return len(known)


def tokenizer_copy(root: Path, dest: Path):
    """Translate list-style token metadata for Transformers 4.x, keeping all IDs."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    source = root / "PRISMA-Inspector-Qwen3-4B"
    cfg = json.loads((source / "tokenizer_config.json").read_bytes())
    extra = cfg.get("extra_special_tokens")
    if not isinstance(extra, list):
        raise ValueError("This adaptation applies only to list-style special tokens")
    if cfg.get("additional_special_tokens", extra) != extra:
        raise ValueError("Unexpected special token configuration")
    cfg.update(extra_special_tokens={}, additional_special_tokens=extra)
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("tokenizer.json", "chat_template.jinja"):
        shutil.copyfile(source / name, dest / name)
    (dest / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    original = Tokenizer.from_file(str(source / "tokenizer.json"))
    copy = AutoTokenizer.from_pretrained(dest, local_files_only=True)
    if (
        copy.get_vocab() != original.get_vocab()
        or copy.chat_template != (source / "chat_template.jinja").read_text()
        or any(copy.convert_tokens_to_ids(x) != original.token_to_id(x) for x in extra)
    ):
        raise RuntimeError("Tokenizer mismatch; discard this copy")
    return {
        "tokens": len(copy.get_vocab()),
        "special_tokens": len(extra),
        "template_checked": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--transformers4-tokenizer", type=Path)
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Also check the model metadata files listed in the release manifest",
    )
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("checkpoints.json").read_bytes())
    release = config["public_release"]
    report = {"matched_public_weights": verify(args.root, release["sha256"])}
    if args.all_files:
        report["matched_metadata_files"] = verify_metadata(
            args.root, release["metadata_sha256"]
        )
        report["matched_model_files"] = (
            len(report["matched_public_weights"]) + report["matched_metadata_files"]
        )
    if args.transformers4_tokenizer:
        report["tokenizer_copy"] = tokenizer_copy(
            args.root, args.transformers4_tokenizer
        )
    print(json.dumps(report, indent=2))
