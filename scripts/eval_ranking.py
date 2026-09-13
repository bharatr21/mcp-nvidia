#!/usr/bin/env python3
"""Compare the removed 70/30 keyword/TF-IDF blend with hybrid ranking on live queries.

Not a test: it hits DuckDuckGo and NVIDIA sites. Use it to choose k and tau, to inspect
BM25 term weights on real results, and to record candidates that
tests/test_ranking_fixtures.py turns into regression fixtures.

    .venv/bin/python scripts/eval_ranking.py
    .venv/bin/python scripts/eval_ranking.py --no-embeddings --rrf-k 30
    .venv/bin/python scripts/eval_ranking.py --record tests/fixtures/ranking
"""

import argparse
import asyncio
import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import httpx

DEFAULT_QUERIES = [
    "CUDA Toolkit download",
    "TensorRT documentation",
    "Nsight Systems profiler",
    "cuDNN installation guide",
    "CUDA memory management",
    "TensorRT inference optimization",
    "Omniverse USD Composer tutorial",
    "Jetson Orin power modes",
]

RECORDED_FIELDS = ("title", "url", "snippet", "snippet_plain", "domain", "published_date", "metadata")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    parser.add_argument("--rrf-k", nargs="+", type=int, default=[10, 20, 30, 40, 60])
    parser.add_argument("--tau", type=float, default=None, help="evidence-floor threshold (default: fusion.py)")
    parser.add_argument("--title-weight", type=int, default=None, help="override lexical.TITLE_WEIGHT")
    parser.add_argument("--expansion-weight", type=float, default=None, help="override lexical.EXPANSION_TERM_WEIGHT")
    parser.add_argument("--model", default=None, help="override MCP_NVIDIA_EMBEDDING_MODEL")
    parser.add_argument("--no-embeddings", action="store_true", help="rank on BM25 only")
    parser.add_argument("--per-domain", type=int, default=3)
    parser.add_argument("--record", type=Path, default=None, help="write candidates to DIR/<query>.json")
    return parser.parse_args()


def configure(args: argparse.Namespace) -> None:
    # Must run before anything loads the model.
    if args.no_embeddings:
        sys.modules["fastembed"] = None  # makes the default loader report not_installed
    if args.model:
        os.environ["MCP_NVIDIA_EMBEDDING_MODEL"] = args.model

    from mcp_nvidia.lib import lexical

    if args.title_weight is not None:
        lexical.TITLE_WEIGHT = args.title_weight
    if args.expansion_weight is not None:
        lexical.EXPANSION_TERM_WEIGHT = args.expansion_weight


async def gather_candidates(query: str, per_domain: int):
    from mcp_nvidia.lib.constants import DEFAULT_DOMAINS
    from mcp_nvidia.lib.deduplication import deduplicate_results
    from mcp_nvidia.lib.relevance import expand_query_with_product_variants
    from mcp_nvidia.lib.search import search_nvidia_domain

    expanded = expand_query_with_product_variants(query)
    async with httpx.AsyncClient(timeout=30.0) as client:
        batches = await asyncio.gather(
            *(search_nvidia_domain(client, domain, expanded, per_domain) for domain in DEFAULT_DOMAINS),
            return_exceptions=True,
        )
    raw = [r for batch in batches if isinstance(batch, list) for r in batch if not r.get("is_error")]
    return expanded, deduplicate_results(raw), len(raw)


def baseline_order(candidates: list[dict], query: str) -> list[int]:
    """The removed 70% keyword / 30% TF-IDF blend, reproduced here for comparison only."""
    from mcp_nvidia.lib.relevance import calculate_search_relevance, calculate_tfidf_scores, get_domain_boost

    tfidf = calculate_tfidf_scores(candidates, query)
    blended = [
        int(calculate_search_relevance(r, query, get_domain_boost(r.get("domain", ""), query)) * 0.7 + tfidf[i] * 30)
        for i, r in enumerate(candidates)
    ]
    return sorted(range(len(candidates)), key=lambda i: (-blended[i], i))


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


async def evaluate(query: str, args: argparse.Namespace) -> None:
    from mcp_nvidia.lib.embeddings import semantic_rank
    from mcp_nvidia.lib.fusion import EVIDENCE_FLOOR_TAU
    from mcp_nvidia.lib.lexical import bm25_scores, document_tokens, query_term_weights
    from mcp_nvidia.lib.search import _rank_candidates

    tau = EVIDENCE_FLOOR_TAU if args.tau is None else args.tau
    expanded, candidates, raw_count = await gather_candidates(query, args.per_domain)
    print(f"\n{'=' * 100}\n{query!r} -> expanded {expanded!r}")
    print(f"candidates: {len(candidates)} after dedupe ({raw_count - len(candidates)} duplicates removed)")
    if not candidates:
        return

    weights = query_term_weights(query, expanded)
    tokens = [document_tokens(c) for c in candidates]
    n = len(tokens)
    print("BM25 query terms (df / Lucene idf / weight):")
    for term, weight in weights.items():
        df = sum(1 for document in tokens if term in document)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        print(f"  {term:16s} {df:>3}/{n:<3}  idf={idf:.3f}  weight={weight}")
    bm25 = bm25_scores(tokens, weights)

    started = time.perf_counter()
    semantic = await semantic_rank(query, candidates)
    encode_ms = (time.perf_counter() - started) * 1000
    print(f"semantic: {semantic.unavailable or 'available'} ({encode_ms:.0f} ms incl. any first load)")

    urls = [c["url"] for c in candidates]
    baseline_rank = {urls[i]: rank for rank, i in enumerate(baseline_order(candidates, expanded), 1)}

    hybrid_rank_by_k = {}
    for k in args.rrf_k:
        ranked = await _rank_candidates(
            copy.deepcopy(candidates), expanded, warnings=[], original_query=query, rrf_k=k, tau=tau
        )
        hybrid_rank_by_k[k] = {r["url"]: rank for rank, r in enumerate(ranked, 1)}
    kept = len(hybrid_rank_by_k[args.rrf_k[0]])
    print(f"evidence floor (tau={tau}): kept {kept}, removed {len(candidates) - kept}")

    main_k = 30 if 30 in args.rrf_k else args.rrf_k[0]
    header = "".join(f"  k={k:<3}" for k in args.rrf_k)
    print(f"\n  {'base':>4}{header}  {'move':>5}  title / url")
    for url in sorted(urls, key=lambda u: hybrid_rank_by_k[main_k].get(u, 10_000)):
        base = baseline_rank[url]
        cells = "".join(f"  {hybrid_rank_by_k[k].get(url, '-')!s:<5}" for k in args.rrf_k)
        new = hybrid_rank_by_k[main_k].get(url)
        move = "drop" if new is None else f"{base - new:+d}"
        title = next(c["title"] for c in candidates if c["url"] == url)
        print(f"  {base:>4}{cells}  {move:>5}  {title[:60]}  <{url[:70]}>")

    if semantic.similarities is not None:
        similarities = semantic.similarities
        print(
            "\nsimilarity p0/p25/p50/p75/p100: "
            + " / ".join(f"{percentile(similarities, f):.3f}" for f in (0.0, 0.25, 0.5, 0.75, 1.0))
        )
        if weights:
            unmatched = [(similarities[i], c["title"]) for i, c in enumerate(candidates) if bm25[i] == 0]
            print(f"results matching NO query term ({len(unmatched)}), by similarity — these are what tau gates:")
            for similarity, title in sorted(unmatched, reverse=True):
                print(f"  {similarity:.3f}  {title[:90]}")

    if args.record:
        args.record.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
        path = args.record / f"{slug}.json"
        fixture = {
            "query": query,
            "expanded_query": expanded,
            "candidates": [{field: c.get(field) for field in RECORDED_FIELDS} for c in candidates],
            "assertions": [],
        }
        path.write_text(json.dumps(fixture, indent=2) + "\n")
        print(f"recorded -> {path}")


async def main() -> None:
    args = parse_args()
    configure(args)
    for query in args.queries:
        await evaluate(query, args)


if __name__ == "__main__":
    asyncio.run(main())
