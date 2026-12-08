"""Unit tests for the load-once embedding model and semantic ranking."""

import asyncio
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from mcp_nvidia.lib import embeddings
from tests.search_fakes import FakeEmbeddingModel


@pytest.fixture(autouse=True)
def _fresh_model_state():
    embeddings._reset_for_tests()
    yield
    embeddings._reset_for_tests()


def test_concurrent_first_calls_load_the_model_exactly_once():
    load_count = 0
    count_lock = threading.Lock()

    def slow_loader():
        nonlocal load_count
        with count_lock:
            load_count += 1
        time.sleep(0.2)  # long enough that every thread arrives mid-load
        return FakeEmbeddingModel()

    embeddings._reset_for_tests(loader=slow_loader)
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _: embeddings._get_model(), range(8)))

    assert load_count == 1
    first_model = outcomes[0][0]
    assert first_model is not None
    assert all(model is first_model and failure is None for model, failure in outcomes)


def test_load_failure_is_remembered_and_not_retried():
    calls = 0

    def failing_loader():
        nonlocal calls
        calls += 1
        raise RuntimeError("offline: cannot download weights")

    embeddings._reset_for_tests(loader=failing_loader)

    assert embeddings._get_model() == (None, embeddings.MODEL_LOAD_FAILED)
    assert embeddings._get_model() == (None, embeddings.MODEL_LOAD_FAILED)
    assert calls == 1


def test_missing_fastembed_is_reported_as_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes `import fastembed` raise ImportError
    embeddings._reset_for_tests()  # use the real default loader

    assert embeddings._get_model() == (None, embeddings.NOT_INSTALLED)


async def test_semantic_rank_orders_results_by_similarity():
    embeddings._reset_for_tests(loader=FakeEmbeddingModel)
    results = [
        {"title": "Jetson robotics", "snippet": "community builds"},
        {"title": "CUDA memory", "snippet": "memory pools in cuda"},
    ]

    ranking = await embeddings.semantic_rank("cuda memory", results)

    assert ranking.unavailable is None
    assert ranking.order == [1, 0]
    assert ranking.similarities is not None
    assert ranking.similarities[1] > ranking.similarities[0]


async def test_unavailable_model_returns_the_failure_reason():
    def failing_loader():
        raise RuntimeError("corrupt weights")

    embeddings._reset_for_tests(loader=failing_loader)

    ranking = await embeddings.semantic_rank("cuda", [{"title": "CUDA", "snippet": "cuda"}])

    assert ranking == embeddings.SemanticRanking(
        order=None, similarities=None, unavailable=embeddings.MODEL_LOAD_FAILED
    )


async def test_encode_exception_is_reported_as_encode_failed():
    class BrokenModel(FakeEmbeddingModel):
        def embed(self, _texts):
            raise RuntimeError("onnxruntime error")

    embeddings._reset_for_tests(loader=BrokenModel)

    ranking = await embeddings.semantic_rank("cuda", [{"title": "CUDA", "snippet": "cuda"}])

    assert ranking.unavailable == embeddings.ENCODE_FAILED
    assert ranking.order is None
    assert ranking.similarities is None


async def test_encode_timeout_is_reported_as_encode_failed(monkeypatch):
    class SlowModel(FakeEmbeddingModel):
        def embed(self, texts):
            time.sleep(0.5)
            return super().embed(texts)

    monkeypatch.setattr(embeddings, "ENCODE_TIMEOUT_SECONDS", 0.05)
    embeddings._reset_for_tests(loader=SlowModel)

    ranking = await embeddings.semantic_rank("cuda", [{"title": "CUDA", "snippet": "cuda"}])

    assert ranking.unavailable == embeddings.ENCODE_FAILED


RESULTS = [{"title": "CUDA", "snippet": "cuda"}]


async def _wait_for_abandoned_load():
    """The abandoned worker thread holds the load lock until its loader returns."""
    await asyncio.to_thread(embeddings._lock.acquire)
    embeddings._lock.release()


async def test_slow_load_falls_back_without_blocking_then_picks_the_model_up(monkeypatch):
    release = threading.Event()

    def slow_loader():
        release.wait(5)
        return FakeEmbeddingModel()

    monkeypatch.setattr(embeddings, "LOAD_GRACE_SECONDS", 0.05)
    embeddings._reset_for_tests(loader=slow_loader)

    started = time.perf_counter()
    first = await embeddings.semantic_rank("cuda", RESULTS)
    assert time.perf_counter() - started < 1.0, "a cold load must not block the search"
    assert first.unavailable == embeddings.MODEL_LOADING
    assert first.order is None

    release.set()
    await embeddings._state.load_task
    second = await embeddings.semantic_rank("cuda", RESULTS)
    assert second.unavailable is None
    assert second.order == [0]


async def test_load_exceeding_the_ceiling_is_reported_and_remembered(monkeypatch):
    release = threading.Event()

    def stalled_loader():
        release.wait(5)
        return FakeEmbeddingModel()

    monkeypatch.setattr(embeddings, "LOAD_GRACE_SECONDS", 1.0)
    monkeypatch.setattr(embeddings, "LOAD_TIMEOUT_SECONDS", 0.05)
    embeddings._reset_for_tests(loader=stalled_loader)

    first = await embeddings.semantic_rank("cuda", RESULTS)
    second = await embeddings.semantic_rank("cuda", RESULTS)
    release.set()

    assert first.unavailable == embeddings.MODEL_LOAD_TIMEOUT
    assert second.unavailable == embeddings.MODEL_LOAD_TIMEOUT


async def test_a_failed_load_is_retried_after_the_cool_down(monkeypatch):
    attempts = []

    def flaky_loader():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("network down")
        return FakeEmbeddingModel()

    embeddings._reset_for_tests(loader=flaky_loader)

    first = await embeddings.semantic_rank("cuda", RESULTS)
    within_cool_down = await embeddings.semantic_rank("cuda", RESULTS)
    assert first.unavailable == within_cool_down.unavailable == embeddings.MODEL_LOAD_FAILED
    assert len(attempts) == 1

    monkeypatch.setattr(embeddings, "LOAD_RETRY_AFTER_SECONDS", 0.0)
    recovered = await embeddings.semantic_rank("cuda", RESULTS)

    assert recovered.unavailable is None
    assert len(attempts) == 2


async def test_not_installed_is_never_retried(monkeypatch):
    monkeypatch.setattr(embeddings, "LOAD_RETRY_AFTER_SECONDS", 0.0)
    attempts = []

    def not_installed_loader():
        attempts.append(1)
        raise embeddings.EmbeddingsNotInstalledError("no fastembed")

    embeddings._reset_for_tests(loader=not_installed_loader)

    for _ in range(3):
        ranking = await embeddings.semantic_rank("cuda", RESULTS)
        assert ranking.unavailable == embeddings.NOT_INSTALLED

    assert len(attempts) == 1


async def test_only_the_search_that_starts_a_load_waits_for_it(monkeypatch):
    release = threading.Event()

    def slow_loader():
        release.wait(5)
        return FakeEmbeddingModel()

    monkeypatch.setattr(embeddings, "LOAD_GRACE_SECONDS", 0.5)
    embeddings._reset_for_tests(loader=slow_loader)

    first = asyncio.create_task(embeddings.semantic_rank("cuda", RESULTS))
    await asyncio.sleep(0.05)  # let the first search start the load
    started = time.perf_counter()
    second = await embeddings.semantic_rank("cuda", RESULTS)
    waited = time.perf_counter() - started

    assert second.unavailable == embeddings.MODEL_LOADING
    assert waited < 0.25, "a search arriving mid-load must not wait out the grace period again"
    assert (await first).unavailable == embeddings.MODEL_LOADING
    release.set()
    await embeddings._state.load_task


async def test_a_late_load_after_a_timeout_clears_the_failure(monkeypatch):
    release = threading.Event()

    def stalled_loader():
        release.wait(5)
        return FakeEmbeddingModel()

    monkeypatch.setattr(embeddings, "LOAD_TIMEOUT_SECONDS", 0.05)
    embeddings._reset_for_tests(loader=stalled_loader)

    timed_out = await embeddings.semantic_rank("cuda", RESULTS)
    assert timed_out.unavailable == embeddings.MODEL_LOAD_TIMEOUT

    release.set()
    await _wait_for_abandoned_load()

    assert embeddings._get_model()[1] is None
    assert (await embeddings.semantic_rank("cuda", RESULTS)).unavailable is None


async def test_no_retry_starts_while_an_abandoned_load_is_still_running(monkeypatch):
    release = threading.Event()
    attempts = []

    def stalled_loader():
        attempts.append(1)
        release.wait(5)
        return FakeEmbeddingModel()

    monkeypatch.setattr(embeddings, "LOAD_TIMEOUT_SECONDS", 0.05)
    embeddings._reset_for_tests(loader=stalled_loader)
    await embeddings.semantic_rank("cuda", RESULTS)

    monkeypatch.setattr(embeddings, "LOAD_RETRY_AFTER_SECONDS", 0.0)
    for _ in range(3):
        ranking = await embeddings.semantic_rank("cuda", RESULTS)
        assert ranking.unavailable == embeddings.MODEL_LOAD_TIMEOUT

    release.set()
    await _wait_for_abandoned_load()
    assert len(attempts) == 1


def test_document_text_uses_title_and_plain_snippet():
    text = embeddings.build_document_text({"title": "CUDA", "snippet": "**bold** text", "snippet_plain": "bold text"})
    assert text == "CUDA. bold text"


def test_document_text_strips_highlight_markers_without_snippet_plain():
    assert embeddings.build_document_text({"title": "CUDA", "snippet": "**bold** text"}) == "CUDA. bold text"
