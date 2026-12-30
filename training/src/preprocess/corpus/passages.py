"""Text and row-order checks shared by ingestion, sparse builders and retrieval."""

import hashlib
import json
from pathlib import Path

from scipy import sparse as sp


def document_text(passage: dict) -> str:
    """Use the same title and body for dense and lexical representations."""
    title = (passage.get("title") or "").strip()
    for key in ("text", "contents", "paragraph_text", "passage", "content"):
        body = passage.get(key)
        if isinstance(body, str) and body.strip():
            return f"{title}. {body.strip()}" if title else body.strip()
    raise ValueError("Expected nonempty passage text")


def fingerprint(path: str | Path) -> str:
    """Identify the exact input, including document order."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_sparse(path: str | Path, matrix: sp.csr_matrix, metadata_hash: str) -> None:
    """Bind sparse rows to the ordered passage metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    sp.save_npz(temporary, matrix)
    temporary.replace(path)
    Path(f"{path}.json").write_text(
        json.dumps({"metadata_sha256": metadata_hash, "rows": matrix.shape[0]}),
        encoding="utf-8",
    )
