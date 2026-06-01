"""Retrieval metric calculations: MRR, nDCG, and keyword coverage.

These use binary, case-insensitive keyword matching against retrieved chunk
text - the same approach as the original week5 evaluation, kept identical so
scores remain comparable across implementations.
"""

import math

from langchain_core.documents import Document


def reciprocal_rank(keyword: str, docs: list[Document]) -> float:
    """1/rank of the first doc containing the keyword, else 0."""
    kw = keyword.lower()
    for rank, doc in enumerate(docs, start=1):
        if kw in doc.page_content.lower():
            return 1.0 / rank
    return 0.0


def _dcg(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))


def ndcg(keyword: str, docs: list[Document], k: int = 10) -> float:
    """Normalized DCG for a single keyword with binary relevance."""
    kw = keyword.lower()
    relevances = [1 if kw in d.page_content.lower() else 0 for d in docs[:k]]
    dcg = _dcg(relevances, k)
    idcg = _dcg(sorted(relevances, reverse=True), k)
    return dcg / idcg if idcg > 0 else 0.0


def score_retrieval(keywords: list[str], docs: list[Document], k: int = 10) -> dict:
    """Aggregate MRR, nDCG, and keyword coverage across all keywords."""
    if not keywords:
        return {"mrr": 0.0, "ndcg": 0.0, "keywords_found": 0, "total_keywords": 0, "coverage": 0.0}

    rr = [reciprocal_rank(kw, docs) for kw in keywords]
    nd = [ndcg(kw, docs, k) for kw in keywords]
    found = sum(1 for r in rr if r > 0)
    return {
        "mrr": sum(rr) / len(rr),
        "ndcg": sum(nd) / len(nd),
        "keywords_found": found,
        "total_keywords": len(keywords),
        "coverage": found / len(keywords) * 100,
    }
