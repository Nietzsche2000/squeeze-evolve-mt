"""Reference-free Quality Estimation (QE) scoring for free-form generation tasks.

Used by the orchestrator when ``routing.fitness == "qe"``. Replaces the
vLLM-prompt-logprob scoring path with a generic call to a configured
``fitness_backend`` model (e.g. GPT-5 running the TASER reference-free
metric prompt).

A run-scoped :class:`QECache` deduplicates scoring calls — a single
``(source, candidate)`` pair is only scored once even when the same
candidate persists across loops under ``update: replace``-with-elitism
or ``accumulate``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("squeeze_evolve")

# A qe_scorer registered in `qe_scorer` registry has this shape:
#   async def(backend, source: str, candidate: str, **kwargs) -> float
QEScorer = Callable[..., Awaitable[float]]


def _key(source: str, candidate: str) -> str:
    """Stable cache key for a (source, candidate) pair."""
    h = hashlib.sha1()
    h.update(source.encode("utf-8", errors="replace"))
    h.update(b"\x00")
    h.update(candidate.encode("utf-8", errors="replace"))
    return h.hexdigest()


class QECache:
    """In-memory async-safe cache mapping (source, candidate) -> float score."""

    def __init__(self) -> None:
        self._store: dict[str, float] = {}
        self._lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    async def get(self, source: str, candidate: str) -> Optional[float]:
        async with self._lock:
            v = self._store.get(_key(source, candidate))
            if v is None:
                self.misses += 1
            else:
                self.hits += 1
            return v

    async def put(self, source: str, candidate: str, score: float) -> None:
        async with self._lock:
            self._store[_key(source, candidate)] = score

    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits) / total if total > 0 else 0.0


async def score_candidates(
    backend: Any,
    scorer_fn: QEScorer,
    problems: list,  # list[ProblemState]
    cache: QECache,
    semaphore: Optional[asyncio.Semaphore] = None,
    **scorer_kwargs: Any,
) -> dict[tuple[int, int], float]:
    """Score every (problem, candidate) pair via *scorer_fn*.

    Returns a dict matching the shape of the existing logprob-based
    ``_score_population`` output: ``{(p_idx, c_idx) -> float}``.

    Cache hits skip the backend call. Misses run concurrently, throttled
    by *semaphore* if provided (the backend itself also throttles via its
    own semaphore, so this is a soft outer bound).
    """
    pending: list[tuple[tuple[int, int], str, str]] = []  # (key, source, candidate)
    scores: dict[tuple[int, int], float] = {}

    # First pass — collect cache hits, queue misses
    for p_idx, problem in enumerate(problems):
        if not problem.candidates:
            continue
        source = _prompt_text(problem.orig_prompt)
        for c_idx, cand in enumerate(problem.candidates):
            cached = await cache.get(source, cand)
            if cached is not None:
                scores[(p_idx, c_idx)] = cached
            else:
                pending.append(((p_idx, c_idx), source, cand))

    if not pending:
        return scores

    async def _one(key: tuple[int, int], source: str, candidate: str) -> tuple[tuple[int, int], float]:
        async def _call() -> Optional[float]:
            return await scorer_fn(backend, source, candidate, **scorer_kwargs)
        if semaphore is not None:
            async with semaphore:
                score = await _call()
        else:
            score = await _call()
        # Only cache real scores. A None return signals scorer failure
        # (transient API error, parse failure, etc.) — caching it would
        # poison the candidate's score for the rest of the run, so the
        # next time it's seen we'll retry. Orchestrator-facing fallback
        # for failure is 0.0 (low fitness → routed to the stronger model).
        if score is not None:
            await cache.put(source, candidate, score)
            return key, score
        return key, 0.0

    results = await asyncio.gather(*(_one(k, s, c) for k, s, c in pending))
    for key, score in results:
        scores[key] = score

    return scores


def _prompt_text(prompt: Any) -> str:
    """Extract plain text from a Prompt (str or MultimodalPrompt).

    Kept local to avoid a circular import with the orchestrator.
    """
    text = getattr(prompt, "text", None)
    if text is not None:
        return str(text)
    return str(prompt)
