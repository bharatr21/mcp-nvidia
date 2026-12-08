"""Optional semantic ranking with a small local embedding model (fastembed, no torch).

The model is loaded lazily on first use, exactly once per process: a lock ensures that
threads arriving during a load wait for it instead of loading again. A failed load is
remembered until restart, so an offline deployment does not retry a slow download on
every query. Loading and encoding run in worker threads so they never block the event
loop, and callers receive an explicit reason whenever semantic ranking is unavailable.

A search never waits long for the model. The first search starts the load in the
background and waits a short grace period; if the model is not ready by then (a cold
download), that search is ranked by BM25 alone and later searches pick the model up once
it is loaded. A load that errors or exceeds a hard ceiling also falls back to BM25, and is
retried after a cool-down rather than disabling semantic ranking until restart.
"""

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mcp_nvidia.lib.fusion import rank_by_score

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_THREADS = 4
ENCODE_TIMEOUT_SECONDS = 10.0
LOAD_GRACE_SECONDS = 3.0  # how long one search waits for a model that is still loading
LOAD_TIMEOUT_SECONDS = 120.0  # hard ceiling on a model load (download included)
LOAD_RETRY_AFTER_SECONDS = 300.0  # cool-down before a failed or timed-out load is retried

NOT_INSTALLED = "not_installed"
MODEL_LOAD_FAILED = "model_load_failed"
ENCODE_FAILED = "encode_failed"
MODEL_LOADING = "model_loading"
MODEL_LOAD_TIMEOUT = "model_load_timeout"

_RETRYABLE_FAILURES = frozenset({MODEL_LOAD_FAILED, MODEL_LOAD_TIMEOUT})


class EmbeddingsNotInstalledError(Exception):
    """The optional [embeddings] extra (fastembed) is not installed."""


@dataclass(frozen=True)
class SemanticRanking:
    order: list[int] | None  # candidate indices, most similar first
    similarities: list[float] | None  # cosine similarity per candidate, aligned to the input
    unavailable: str | None  # reason when order is None


@dataclass
class _ModelState:
    model: Any = None
    failure: str | None = None
    failed_at: float = 0.0  # time.monotonic() of the failure
    loader: Callable[[], Any] | None = None
    loading: bool = False  # a worker thread is inside the loader, possibly abandoned after a timeout
    load_task: "asyncio.Task[None] | None" = None


_state = _ModelState()
_lock = threading.Lock()


def _default_loader() -> Any:
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise EmbeddingsNotInstalledError("install mcp-nvidia[embeddings] to enable semantic ranking") from exc

    model_name = os.getenv("MCP_NVIDIA_EMBEDDING_MODEL", DEFAULT_MODEL)
    threads = int(os.getenv("MCP_NVIDIA_EMBEDDING_THREADS", str(DEFAULT_THREADS)))
    return TextEmbedding(model_name=model_name, threads=threads)


def _retry_due() -> bool:
    return _state.failure in _RETRYABLE_FAILURES and time.monotonic() - _state.failed_at >= LOAD_RETRY_AFTER_SECONDS


def _record_failure(reason: str) -> None:
    _state.failure = reason
    _state.failed_at = time.monotonic()


def _get_model() -> tuple[Any | None, str | None]:
    """Return (model, None) or (None, reason). Loads at most once per process, retrying a
    failed load only after LOAD_RETRY_AFTER_SECONDS."""
    # Fast path without the lock: once set, these only change through _reset_for_tests
    # or a retry, which takes the lock.
    if _state.model is not None:
        return _state.model, None
    if _state.failure is not None and not _retry_due():
        return None, _state.failure

    with _lock:
        # Re-check: another thread may have finished loading while this one waited.
        if _state.model is not None:
            return _state.model, None
        if _state.failure is not None and not _retry_due():
            return None, _state.failure

        _state.failure = None
        loader = _state.loader or _default_loader
        _state.loading = True
        try:
            _state.model = loader()
        except EmbeddingsNotInstalledError:
            _record_failure(NOT_INSTALLED)
            logger.info("Semantic ranking disabled: fastembed is not installed (pip install 'mcp-nvidia[embeddings]')")
        except Exception as exc:
            _record_failure(MODEL_LOAD_FAILED)
            logger.warning(
                "Embedding model failed to load; ranking by BM25 only, retrying in %.0fs: %r",
                LOAD_RETRY_AFTER_SECONDS,
                exc,
            )
        else:
            # A timeout may have been recorded while this load was still running.
            _state.failure = None
            logger.info("Embedding model loaded")
        finally:
            _state.loading = False
        return _state.model, _state.failure


async def _load_in_background() -> None:
    try:
        await asyncio.wait_for(asyncio.to_thread(_get_model), timeout=LOAD_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:  # not the builtin: they are only aliases from Python 3.11
        # The worker thread cannot be cancelled and keeps the load lock; if it finishes
        # later its model is used, because a loaded model takes precedence over a failure.
        if _state.model is None:
            _record_failure(MODEL_LOAD_TIMEOUT)
            logger.warning(
                "Embedding model load exceeded %.0fs; ranking by BM25 only, retrying in %.0fs",
                LOAD_TIMEOUT_SECONDS,
                LOAD_RETRY_AFTER_SECONDS,
            )


async def _model_or_reason() -> tuple[Any | None, str | None]:
    """The loaded model, or why there is none. Waits at most LOAD_GRACE_SECONDS."""
    if _state.model is not None:
        return _state.model, None
    if _state.failure is not None and (not _retry_due() or _state.loading):
        # Still cooling down, or an abandoned load is still running: starting another
        # would only queue a thread behind its lock.
        return None, _state.failure

    task = _state.load_task
    if task is not None and not task.done():
        # Another search started this load and is waiting out the grace period; do not
        # add a second wait to every search that arrives while it downloads.
        return None, MODEL_LOADING
    task = _state.load_task = asyncio.create_task(_load_in_background())
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=LOAD_GRACE_SECONDS)
    except asyncio.TimeoutError:  # not the builtin: they are only aliases from Python 3.11
        return None, MODEL_LOADING

    if _state.model is not None:
        return _state.model, None
    return None, _state.failure or MODEL_LOAD_FAILED


def _reset_for_tests(loader: Callable[[], Any] | None = None) -> None:
    """Forget any loaded model or failure. Tests only; pass a loader to swap in a fake."""
    with _lock:
        _state.model = None
        _state.failure = None
        _state.failed_at = 0.0
        _state.loading = False
        _state.loader = loader
        _state.load_task = None


def build_document_text(result: Mapping[str, Any]) -> str:
    """Text embedded for one result: title plus plain snippet. The seam for future chunking."""
    title = str(result.get("title", ""))
    snippet = str(result.get("snippet_plain") or result.get("snippet", "")).replace("**", "")
    return f"{title}. {snippet}".strip()


def _cosine_similarities(model: Any, query: str, documents: Sequence[str]) -> list[float]:
    import numpy as np  # fastembed brings numpy; importing here keeps the base install independent of it

    query_vector = np.asarray(next(iter(model.query_embed([query]))), dtype=np.float64)
    document_matrix = np.asarray(list(model.embed(list(documents))), dtype=np.float64)
    denominators = np.maximum(np.linalg.norm(document_matrix, axis=1) * np.linalg.norm(query_vector), 1e-12)
    return ((document_matrix @ query_vector) / denominators).tolist()


async def semantic_rank(query: str, results: Sequence[Mapping[str, Any]]) -> SemanticRanking:
    """Rank results by semantic similarity to the query, or say why that is unavailable."""
    if not results:
        return SemanticRanking(order=[], similarities=[], unavailable=None)

    model, failure = await _model_or_reason()
    if model is None:
        return SemanticRanking(order=None, similarities=None, unavailable=failure)

    documents = [build_document_text(result) for result in results]
    try:
        # On timeout the worker thread finishes in the background; its result is discarded.
        similarities = await asyncio.wait_for(
            asyncio.to_thread(_cosine_similarities, model, query, documents),
            timeout=ENCODE_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning("Semantic encoding failed; ranking without it: %r", exc)
        return SemanticRanking(order=None, similarities=None, unavailable=ENCODE_FAILED)

    return SemanticRanking(order=rank_by_score(similarities), similarities=similarities, unavailable=None)
