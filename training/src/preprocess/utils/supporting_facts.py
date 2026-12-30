"""Match annotated evidence to the one-based document IDs in Solver prompts."""


def supporting_document_ids(
    contexts: list[dict], facts: list[dict], name: str, question: str
) -> list[int]:
    """Verify the annotated source and sentence before assigning a citation."""
    support = set()
    for fact in facts:
        text = fact["contents"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty supporting content in {name} for {question!r}")
        # HotpotQA and 2Wiki supply sentences. MuSiQue supplies entire passages.
        fields = [
            key
            for key in ("title", "paragraph_id", "doc_id", "id")
            if fact.get(key) not in (None, "")
            and (key == "title" or any(key in doc for doc in contexts))
        ]
        matches = [
            i
            for i, doc in enumerate(contexts, 1)
            if all(doc.get(key) == fact[key] for key in fields)
            and text in doc["contents"]
        ]
        if len(matches) > 1:
            exact = [i for i in matches if contexts[i - 1]["contents"] == text]
            if len(exact) == 1:
                matches = exact
        if len(matches) != 1:
            problem = "Ambiguous" if matches else "Missing"
            raise ValueError(f"{problem} supporting content in {name} for {question!r}")
        support.add(matches[0])
    return sorted(support)
