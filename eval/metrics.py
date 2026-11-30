from math import log2


def retrieval_scores(
    ranked: list[str], relevant: list[str], cutoff: int | None = None
) -> dict:
    labels = set(relevant)
    if not labels:
        return dict.fromkeys(("recall", "precision", "mrr", "ndcg", "hit"))
    limit = len(ranked) if cutoff is None else cutoff
    hits = [chunk in labels for chunk in list(dict.fromkeys(ranked))[:limit]]
    ideal = sum(1 / log2(rank + 2) for rank in range(min(limit, len(labels))))
    return {
        "recall": sum(hits) / len(labels),
        "precision": sum(hits) / limit if limit else 0,
        "mrr": next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0),
        "ndcg": sum(1 / log2(rank + 2) for rank, hit in enumerate(hits) if hit) / ideal
        if ideal
        else 0,
        "hit": int(any(hits)),
    }
