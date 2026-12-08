"""Rank fusion, fusion-derived relevance scores and the evidence floor.

Pure functions with no I/O. Every signal ranks the *same* candidate set, so fusion is
reranking: there is no penalty for being absent from a list, and it behaves like a
smoothed Borda count rather than classic multi-system reciprocal rank fusion.
"""

from collections.abc import Sequence

# Not the textbook 60, which was tuned on TREC lists of ~1000 documents. With two signals
# (BM25 and semantic) over ~45 candidates, a result ranked first by one signal still beats
# one ranked 15th by both up to k~35; from k~40 agreement wins. 30 sits just on the side
# where a strong top hit can still win. Provisional: not yet evaluated on labeled queries.
RRF_K = 30

# Semantic similarity below which a candidate matching no query term is dropped.
# Provisional: a starting value, not yet measured against real result sets.
EVIDENCE_FLOOR_TAU = 0.5

# A candidate counts as a keyword match only if its lexical (BM25) score is within 25% of
# the best candidate's, that is at least this fraction of the top score. Provisional: a
# starting value until the similarity floor below is tuned on labeled queries.
LEXICAL_GATE_RATIO = 0.75

# Default `min_relevance_score`. A relevance score is a result's fused score as a percentage
# of the best result's, so it depends on position and on k, not on how many candidates
# survived. With k=30, 50 keeps a result ranked about 32nd or better by every signal and
# drops the weak tail; a result ranked 1st by one signal and 45th by the other scores ~70.
# Provisional, like RRF_K.
DEFAULT_MIN_RELEVANCE_SCORE = 50


def rank_by_score(scores: Sequence[float]) -> list[int]:
    """Candidate indices ordered best-first; equal scores keep their original order."""
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def fused_scores(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[float]:
    """Reciprocal rank fusion score of each candidate, indexed by candidate."""
    if not rankings:
        return []

    n = len(rankings[0])
    for ranking in rankings:
        if sorted(ranking) != list(range(n)):
            raise ValueError("every ranking must be a permutation of the same candidates")

    fused = [0.0] * n
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            fused[index] += 1.0 / (k + rank)
    return fused


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Fuse best-first rankings of the same candidates into one best-first order."""
    fused = fused_scores(rankings, k)
    return sorted(range(len(fused)), key=lambda index: (-fused[index], index))


def relevance_from_fused_score(score: float, top_score: float) -> int:
    """0-100 relevance: a fused score as a percentage of the best fused score.

    The top result is 100. Unlike a rank divided by the candidate count, this does not
    depend on how many candidates there are, so a fixed threshold means the same thing
    for 5 results as for 50.
    """
    if top_score <= 0:
        raise ValueError("top_score must be positive")
    return round(100 * score / top_score)


def apply_evidence_floor(
    lexical_scores: Sequence[float],
    similarities: Sequence[float] | None,
    tau: float = EVIDENCE_FLOOR_TAU,
    query_has_terms: bool = True,
    lexical_ratio: float = LEXICAL_GATE_RATIO,
) -> list[int]:
    """Indices of candidates with some evidence of relevance, in original order.

    Rank-derived scores are relative, so without this gate a query whose results are all
    poor would still return most of them. A candidate has lexical evidence when its
    score is at least `lexical_ratio` of the top lexical score, and semantic evidence
    when its similarity is at least tau. It is dropped when it has neither (without
    semantics, only the lexical test applies).
    """
    if similarities is not None and len(similarities) != len(lexical_scores):
        raise ValueError("similarities must align with lexical_scores")

    lexical_cutoff = lexical_ratio * max(lexical_scores, default=0.0)
    kept = []
    for index, lexical_score in enumerate(lexical_scores):
        has_lexical_evidence = query_has_terms and lexical_score > 0 and lexical_score >= lexical_cutoff
        if similarities is None:
            # A query with no terms offers no lexical evidence to gate on, so nothing is dropped.
            keep = has_lexical_evidence or not query_has_terms
        else:
            keep = has_lexical_evidence or similarities[index] >= tau
        if keep:
            kept.append(index)
    return kept
