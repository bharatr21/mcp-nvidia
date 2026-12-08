"""Pipeline and protocol-level tests for hybrid ranking, fully offline."""

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from mcp_nvidia.lib import embeddings, search
from mcp_nvidia.server import app
from tests.search_fakes import FAILING_DOMAIN, FakeEmbeddingModel, install_fake_search

DOMAINS = ["https://developer.nvidia.com/", "https://catalog.ngc.nvidia.com/", "https://ngc.nvidia.com/"]
OPENACC_URL = "https://catalog.ngc.nvidia.com/orgs/hpc/containers/openacc"
JETSON_URL = "https://developer.nvidia.com/embedded/community"
MEMORY_GUIDE_URL = "https://developer.nvidia.com/blog/cuda-memory"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    install_fake_search(monkeypatch)
    embeddings._reset_for_tests(loader=FakeEmbeddingModel)
    yield
    embeddings._reset_for_tests()


async def _search(query="cuda memory", domains=DOMAINS):
    return await search.search_all_domains(
        query=query, domains=domains, max_results_per_domain=3, min_relevance_score=0
    )


async def test_duplicates_are_removed_before_scoring(monkeypatch):
    scored_urls = []
    real_document_tokens = search.document_tokens

    def spy(result):
        scored_urls.append(result["url"])
        return real_document_tokens(result)

    monkeypatch.setattr(search, "document_tokens", spy)

    await _search()

    assert scored_urls.count(OPENACC_URL) == 1
    assert len(scored_urls) == len(set(scored_urls))


async def test_relevance_scores_are_fused_scores_relative_to_the_best_result():
    results, _errors, _warnings, _timing = await _search(query="cuda")

    scores = [r["relevance_score"] for r in results]
    assert len(scores) > 1
    assert scores[0] == 100
    assert scores == sorted(scores, reverse=True)
    assert all(0 < score <= 100 for score in scores)


async def test_min_relevance_score_applies_to_the_fused_score(monkeypatch):
    # Switch the keyword gate off so more than one result reaches the fused ranking.
    real_floor = search.apply_evidence_floor
    monkeypatch.setattr(search, "apply_evidence_floor", lambda *a, **k: real_floor(*a, **{**k, "lexical_ratio": 0.0}))

    everything, *_ = await _search(query="cuda memory")
    assert len(everything) > 1
    cutoff = everything[-1]["relevance_score"] + 1

    results, *_ = await search.search_all_domains(
        query="cuda memory", domains=DOMAINS, max_results_per_domain=3, min_relevance_score=cutoff
    )

    assert results
    assert all(r["relevance_score"] >= cutoff for r in results)
    assert len(results) < len(everything)


async def test_evidence_floor_drops_results_with_no_lexical_or_semantic_match():
    results, *_ = await _search()

    assert JETSON_URL not in [r["url"] for r in results]


async def test_bm25_alone_ranks_the_stronger_match_first():
    def not_installed_loader():
        raise embeddings.EmbeddingsNotInstalledError("no fastembed")

    embeddings._reset_for_tests(loader=not_installed_loader)

    results, _errors, warnings, _timing = await _search()

    assert results[0]["url"] == MEMORY_GUIDE_URL
    assert all(w["code"] != search.SEMANTIC_UNAVAILABLE_WARNING for w in warnings)


async def test_semantic_ranking_embeds_the_original_query(monkeypatch):
    seen_queries = []
    real_semantic_rank = search.semantic_rank

    async def spy(query, results):
        seen_queries.append(query)
        return await real_semantic_rank(query, results)

    monkeypatch.setattr(search, "semantic_rank", spy)

    await _search(query="TensorRT inference")

    assert seen_queries == ["TensorRT inference"]


async def test_error_results_score_zero_and_are_not_ranked():
    results, *_ = await _search(domains=[*DOMAINS, f"https://{FAILING_DOMAIN}/"])

    ranked = [r for r in results if not r.get("is_error")]
    errored = [r for r in results if r.get("is_error")]
    assert errored, "the failing domain should produce an error result"
    assert all(r["relevance_score"] == 0 for r in errored)
    assert ranked[0]["relevance_score"] == 100


async def test_error_results_from_different_domains_are_not_deduplicated(monkeypatch):
    real_fetch = search._fetch_ddgs_results

    async def fail_two_domains(search_query, max_results):
        if search_query.split(maxsplit=1)[0].removeprefix("site:") in {FAILING_DOMAIN, "docs.nvidia.com"}:
            raise RuntimeError("simulated search outage")
        return await real_fetch(search_query, max_results)

    monkeypatch.setattr(search, "_fetch_ddgs_results", fail_two_domains)

    results, *_ = await _search(domains=[*DOMAINS, f"https://{FAILING_DOMAIN}/", "https://docs.nvidia.com/"])

    assert len([r for r in results if r.get("is_error")]) == 2


async def test_installed_but_failing_semantics_warns_and_still_returns_results():
    def failing_loader():
        raise RuntimeError("offline: cannot download weights")

    embeddings._reset_for_tests(loader=failing_loader)

    results, _errors, warnings, _timing = await _search()

    matching = [w for w in warnings if w["code"] == search.SEMANTIC_UNAVAILABLE_WARNING]
    assert matching == [
        {
            "code": "SEMANTIC_RANKING_UNAVAILABLE",
            "message": "Semantic ranking unavailable; results ranked by BM25 only",
            "reason": "model_load_failed",
        }
    ]
    assert results


async def test_cold_model_load_returns_bm25_results_with_a_loading_warning(monkeypatch):
    import threading

    release = threading.Event()

    def slow_loader():
        release.wait(5)
        return FakeEmbeddingModel()

    monkeypatch.setattr(embeddings, "LOAD_GRACE_SECONDS", 0.05)
    embeddings._reset_for_tests(loader=slow_loader)

    results, _errors, warnings, _timing = await _search()
    release.set()

    assert results
    assert [w["reason"] for w in warnings if w["code"] == search.SEMANTIC_UNAVAILABLE_WARNING] == ["model_loading"]


async def test_search_tool_reports_semantic_failure_over_the_protocol():
    def failing_loader():
        raise RuntimeError("corrupt weights")

    embeddings._reset_for_tests(loader=failing_loader)

    # Session entered inside the test body, never in a fixture (see Global Constraints).
    async with create_connected_server_and_client_session(app) as session:
        result = await session.call_tool(
            "search_nvidia",
            {"query": "cuda memory", "domains": ["developer.nvidia.com"], "min_relevance_score": 0},
        )

    assert result.isError is False
    payload = result.structuredContent
    assert "SEMANTIC_RANKING_UNAVAILABLE" in [w["code"] for w in payload["warnings"]]
    assert payload["results"], "BM25 ranking should still return results"


async def test_weak_keyword_matches_are_dropped_when_far_below_the_best_match():
    results, *_ = await _search(query="cuda memory")

    # "CUDA Toolkit Downloads" matches only one of the two terms, well under 75% of the best.
    assert [r["url"] for r in results] == [MEMORY_GUIDE_URL]
