"""Compare vector-only, synonym-expanded vector, and hybrid retrieval."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from config import BM25_K, VECTOR_K
from retriever import hybrid_search, vector_search
from synonyms import expand_query


QUERIES = (
    "spinach paneer tomatoes",
    "eggs onion bread breakfast",
    "leftover rice peas carrots",
    "vegan south indian breakfast",
    "chocolate cake",
)


def _name_and_score(result, mode: str) -> tuple[str, float]:
    if mode == "hybrid+synonyms":
        return str(result.get("name", "")), float(result.get("score", 0.0))
    document, score = result
    metadata = document.metadata or {}
    return str(metadata.get("name", "")), float(score)


def _print_rows(query: str, mode: str, results: list, rank_limit: int) -> None:
    for rank, result in enumerate(results[:3], start=1):
        name, score = _name_and_score(result, mode)
        print(f"| {query} | {mode} | {rank} | {name} | {score:.4f} |")

    palak_rank = None
    for rank, result in enumerate(results[:rank_limit], start=1):
        name, _ = _name_and_score(result, mode)
        if "palak paneer" in name.casefold():
            palak_rank = rank
            break
    if query == QUERIES[0]:
        print(f"Best Palak Paneer rank in {mode}: {palak_rank or f'>{rank_limit}'}")


def main() -> int:
    project_root = Path(__file__).resolve().parent
    load_dotenv(project_root / ".env")
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key or api_key.lower().startswith("your_"):
        print("PINECONE_API_KEY is missing from the project .env file.", file=sys.stderr)
        return 2

    rank_limit = max(BM25_K, VECTOR_K)
    print("| Query | Mode | Rank | Recipe | Score (cosine for vector, RRF for hybrid) |")
    print("|---|---|---:|---|---:|")
    try:
        for query in QUERIES:
            print(f"\nExpanded query: {expand_query(query)}")
            vector_only = vector_search(query, k=rank_limit, use_synonyms=False)
            vector_synonyms = vector_search(query, k=rank_limit, use_synonyms=True)
            hybrid = hybrid_search(
                query,
                k=rank_limit,
                bm25_k=BM25_K,
                vector_k=VECTOR_K,
            )
            _print_rows(query, "vector-only", vector_only, rank_limit)
            _print_rows(query, "vector+synonyms", vector_synonyms, rank_limit)
            _print_rows(query, "hybrid+synonyms", hybrid, rank_limit)
    except Exception as exc:
        detail = str(exc).replace(api_key, "[redacted]")
        print(f"Retrieval check failed ({type(exc).__name__}): {detail[:300]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
