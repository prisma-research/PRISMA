"""
Retriever-based reward functions for GRPO training.

These rewards measure the actual retrieval performance of decomposed subquestions,
providing a direct signal for optimizing retrieval quality.
"""

import os
import re
from typing import List, Dict, Set
from src.planner.extracts import extract_subquestions

# Global retriever client (lazy initialization)
_retriever_client = None


def get_retriever_client():
    """Get or create the global retriever client."""
    global _retriever_client
    if _retriever_client is None:
        from src.retriever.client import RetrieverClient
        retriever_url = os.environ.get('RETRIEVER_SERVER_URL', 'http://localhost:8010')
        _retriever_client = RetrieverClient(base_url=retriever_url)
    return _retriever_client


def normalize_title(title: str) -> str:
    """
    Normalize document title for matching.

    Args:
        title: Raw document title

    Returns:
        Normalized title (lowercase, stripped)
    """
    return title.lower().strip()


def retrieval_recall_reward(completions, **kwargs):
    """
    V2 reward: Retrieval recall based on actual retriever performance (continuous 0-1).

    Measures how well the decomposed subquestions retrieve the gold supporting documents.
    Uses the retriever client to actually retrieve documents for each subquestion,
    then computes recall against gold supporting facts.

    This provides a direct signal for training: decompositions that lead to better
    retrieval get higher rewards.

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including:
            - 'gold_supporting_facts': List of lists of gold document titles (required)
            - 'retriever_client': RetrieverClient instance (optional, will create if needed)

    Returns:
        List of recall scores (0-1 continuous scale)

    Raises:
        ValueError: If gold_supporting_facts not provided
    """
    gold_titles_list = kwargs.get('gold_supporting_facts', None)

    if gold_titles_list is None:
        raise ValueError("No gold_supporting_facts provided to retrieval_recall_reward")

    # Get or create the global retriever client
    retriever_client = get_retriever_client()

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    scores = []

    for completion, gold_titles in zip(completion_contents, gold_titles_list):
        # Parse completion to extract subquestions
        subquestions = extract_subquestions(completion)

        if not subquestions:
            # No subquestions generated -> 0 recall
            scores.append(0.0)
            continue

        try:
            # Batch retrieve for all subquestions
            # Returns List[List[Dict]] - list of document lists
            retrieved_results = retriever_client.retrieve_batch(
                queries=subquestions,
                top_k=20,
                nprobe=128
            )

            # Aggregate and deduplicate by title
            all_titles = set()
            for documents in retrieved_results:
                # Each element is already a list of documents
                for doc in documents:
                    title = doc.get('title', '')
                    if title:
                        all_titles.add(normalize_title(title))

            # Calculate recall
            gold_set = set(normalize_title(t) for t in gold_titles if t)
            if not gold_set:
                # No gold documents -> perfect recall by default
                recall = 1.0
            else:
                matched = gold_set & all_titles
                recall = len(matched) / len(gold_set)

            scores.append(recall)

        except Exception as e:
            # If retrieval fails, give 0 reward
            # Log the error but don't crash training
            print(f"Warning: Retrieval failed for subquestions {subquestions[:50]}...: {e}")
            scores.append(0.0)

    return scores
