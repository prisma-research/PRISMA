"""Concurrent Inspector quality checks with input-ordered results."""

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from tqdm import tqdm

from src.qa_scoring import unique_keys

from .context_inspector_quality_prompt import Ref1QualityJudgePrompt
from .hop import invalid_citations
from .reasoning_inspector_quality_prompt import Ref2QualityJudgePrompt

DEFAULT_URL = "http://localhost:8000/v1"
MODEL = "Qwen3-30B-A3B-Instruct-2507"
PROMPTS = {
    "context_inspector": Ref1QualityJudgePrompt,
    "reasoning_inspector": Ref2QualityJudgePrompt,
}
_judge_cache: dict[tuple, dict] = {}


def parse_judge_response(response_text: str) -> dict:
    """Accept a valid decision, optionally wrapped in a Markdown code fence."""
    if not isinstance(response_text, str):
        raise TypeError("Missing judge response")
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", response_text, re.DOTALL)
    data = json.loads(
        fenced[1] if fenced else response_text, object_pairs_hook=unique_keys
    )
    if not isinstance(data, dict) or data.get("quality") not in ("good", "bad"):
        raise ValueError("Invalid judge quality")
    if not isinstance(data.get("reason"), str) or not data["reason"].strip():
        raise ValueError("Missing judge reason")
    return {"quality": data["quality"], "reason": data["reason"]}


def _judge(client: OpenAI, system: str, user: str) -> dict:
    """Retry transport and invalid reply failures without assigning a label."""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.0,
                max_tokens=256,
            )
            return parse_judge_response(response.choices[0].message.content)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.5 * 2**attempt)


def call_inspection_judge_batch(
    samples: list[dict],
    outcomes: dict,
    inspection_type: str,
    *,
    judge_url: str | None = None,
) -> list[dict]:
    """Return one decision per sample or fail the batch with unresolved IDs."""
    if inspection_type not in PROMPTS:
        raise ValueError(f"Invalid inspection type: {inspection_type}")
    url = judge_url or os.environ.get("LOCAL_JUDGE_URL") or DEFAULT_URL
    prompt = PROMPTS[inspection_type]()
    system = prompt.get_system_prompt()
    results = [None] * len(samples)
    requests = {}
    for index, sample in enumerate(samples):
        sid = sample["id"]
        user = prompt.get_user_prompt(sample=sample, outcome=outcomes[sid])
        missing = invalid_citations(sample)
        if missing:
            results[index] = {
                "quality": "bad",
                "reason": f"References outside visible documents: {sorted(missing)}",
                "source": "citation_check",
            }
            continue
        key = (url, MODEL, inspection_type, sid, hashlib.sha256(user.encode()).digest())
        if key in _judge_cache:
            results[index] = _judge_cache[key].copy()
        else:
            requests[index] = (key, user)

    if requests:
        failures = []
        client = OpenAI(api_key="EMPTY", base_url=url, max_retries=0, timeout=120)
        try:
            with ThreadPoolExecutor(max_workers=32) as pool:
                pending = {
                    pool.submit(_judge, client, system, user): index
                    for index, (_, user) in requests.items()
                }
                for future in tqdm(as_completed(pending), total=len(pending)):
                    index = pending[future]
                    failure = future.exception()
                    if failure is not None:
                        failures.append(
                            f"{samples[index]['id']!r} ({type(failure).__name__})"
                        )
                        continue
                    judgment = future.result()
                    results[index] = judgment
                    _judge_cache[requests[index][0]] = judgment.copy()
        finally:
            client.close()
        if failures:
            raise RuntimeError(
                f"Judge failed after retries for {len(failures)} inspections: "
                + ", ".join(failures)
            )
    return results


def get_judge_stats() -> dict:
    """Summarize successfully parsed model judgments in this process."""
    return {
        "cache_size": len(_judge_cache),
        "good_count": sum(v["quality"] == "good" for v in _judge_cache.values()),
        "bad_count": sum(v["quality"] == "bad" for v in _judge_cache.values()),
    }
