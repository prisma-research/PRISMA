"""Online BGE-M3 evidence store for one ordered PRISMA run."""

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import requests

DEFAULT_MEMORY_THRESHOLD = 0.675


class Memoize:
    """Cache solved subquestions within and across questions in the same run.

    Call lookup after filling placeholders. On a miss, store the final
    subquestion and selected answer immediately after solving it. Start
    each run with a new instance and close it when the run finishes.
    """

    def __init__(self, endpoint: str, threshold: float = 0.85):
        if not 0 <= threshold <= 1:
            raise ValueError("Expected a cosine threshold in [0, 1]")
        self.threshold = threshold
        self._url = endpoint.rstrip("/") + "/encode"
        self._session = requests.Session()
        self._entries: list[tuple[str, str, int]] = []
        self._vectors = np.empty((0, 1024), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        """Discard all entries and their dense vectors."""
        self._entries.clear()
        self._vectors = np.empty((0, 1024), dtype=np.float32)

    def close(self) -> None:
        """End the run without saving or reloading any past answers."""
        self.clear()
        self._session.close()

    def _encode(self, question: str) -> np.ndarray:
        # Only the filled subquestion is sent to the retrieval service.
        response = self._session.post(
            self._url, json={"texts": [question]}, timeout=30, allow_redirects=False
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise RuntimeError(f"Unexpected encoder status {response.status_code}")
        matrix = np.asarray(response.json()["dense_vecs"], dtype=np.float32)
        if matrix.shape != (1, 1024):
            raise ValueError("Expected a single 1024-dimensional BGE-M3 vector")
        norm = np.linalg.norm(matrix[0])
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Expected a finite, nonzero BGE-M3 vector")
        return matrix[0] / norm

    def lookup(self, question: str) -> dict | None:
        """Use maximum cosine similarity. Earliest insertion wins an exact tie."""
        if not self._entries:
            return None
        scores = self._vectors[: len(self)] @ self._encode(question)
        idx = int(np.argmax(scores))
        similarity = float(np.clip(scores[idx], -1.0, 1.0))
        if similarity < self.threshold:
            return None
        matched, answer, step = self._entries[idx]
        return {
            "matched_question": matched,
            "answer": answer,
            "original_step": step,
            "similarity": similarity,
        }

    def store(self, question: str, answer: str, step: int) -> None:
        """Append the model's selected answer before the next lookup."""
        vector = self._encode(question)
        n = len(self)
        if n == len(self._vectors):
            # Grow geometrically to avoid copying the full matrix on each miss.
            expanded = np.empty((max(16, 2 * n), 1024), dtype=np.float32)
            expanded[:n] = self._vectors
            self._vectors = expanded
        self._vectors[n] = vector
        self._entries.append((question, answer, step))


class CrossQuestionMemory(Memoize):
    """Expose only earlier, completed questions to a serial inference run."""

    def __init__(
        self, endpoint: str, threshold: float = DEFAULT_MEMORY_THRESHOLD
    ) -> None:
        super().__init__(endpoint, threshold)
        self._pending: list[tuple[str, str, int]] | None = None
        self.lookups = 0
        self.hits = 0

    @contextmanager
    def question(self) -> Iterator["CrossQuestionMemory"]:
        """Commit misses in hop order only after the entire question succeeds."""
        if self._pending is not None:
            raise RuntimeError("Process one question at a time per cache")
        start = len(self)
        self._pending = []
        self.lookups = self.hits = 0
        try:
            yield self
            if self.hits + len(self._pending) != self.lookups:
                raise RuntimeError("Each memory miss needs one selected hop answer")
            for entry in self._pending:
                super().store(*entry)
        except BaseException:
            # Even if a later encoding fails, no partial question is visible.
            # Memoize.lookup only scans the populated prefix of the vector array.
            del self._entries[start:]
            raise
        finally:
            self._pending = None

    def lookup(self, question: str) -> dict | None:
        """Include cold-cache misses when counting all eligible lookups."""
        if self._pending is None:
            raise RuntimeError("Memory lookup requires an active question")
        result = super().lookup(question)
        self.lookups += 1
        self.hits += int(result is not None)
        return result

    def store(self, question: str, answer: str, step: int) -> None:
        """Keep the solved (possibly rewritten) subquestion and its hop answer."""
        if self._pending is None:
            raise RuntimeError("Memory store requires an active question")
        self._pending.append((question, answer, step))
