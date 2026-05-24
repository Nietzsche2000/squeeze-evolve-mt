"""Tests for the WMT25 MT variant: operators, QE cache, and core qe-mode wiring.

Network-free: all OpenAI calls are mocked, and COMET / sacrebleu are
allowed to be missing (operators degrade gracefully).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import pytest

# conftest.py auto-discovers benchmarks/*/register.py, so these are populated.
from squeeze_evolve import evaluation, lite_agg, qe_scorer, recombination
from squeeze_evolve.algorithm.operators import fitness
from squeeze_evolve.algorithm.qe_scoring import QECache, score_candidates
from squeeze_evolve.core.config import (
    ModelConfig,
    RoutingConfig,
    RunConfig,
    validate_scoring_policy,
)


_HAS_SACREBLEU = importlib.util.find_spec("sacrebleu") is not None


def _model(**overrides) -> ModelConfig:
    base = dict(name="test", base_url="http://localhost:8000/v1")
    base.update(overrides)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# Registry presence
# ---------------------------------------------------------------------------

def test_wmt25_operators_are_registered() -> None:
    assert "wmt25-aggregate" in recombination
    assert "wmt25-multimetric" in evaluation
    assert "mbr-chrf" in lite_agg
    assert "taser-rf" in qe_scorer


def test_qe_fitness_aggregator_registered() -> None:
    assert "qe" in fitness
    # qe is mean over the per-candidate QE scores
    assert fitness.get("qe")([0.2, 0.4, 0.6]) == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# Recombination
# ---------------------------------------------------------------------------

def test_wmt25_aggregate_no_candidates_returns_query() -> None:
    agg = recombination.get("wmt25-aggregate")
    assert agg("Translate from English to German: hello", []) == \
        "Translate from English to German: hello"


def test_wmt25_aggregate_single_candidate_says_refine() -> None:
    agg = recombination.get("wmt25-aggregate")
    p = agg("Translate from English to German: hello", ["hallo"])
    assert "one candidate translation" in p.lower()
    assert "hallo" in p
    assert "Translate from English to German" in p
    # No math-format leftovers
    assert "\\boxed" not in p


def test_wmt25_aggregate_multi_candidate_says_aggregate() -> None:
    agg = recombination.get("wmt25-aggregate")
    p = agg(
        "Translate from English to German: hello world",
        ["hallo welt", "hallo, welt", "guten tag welt"],
    )
    assert "3 candidate translations" in p
    assert "---- Candidate 1 ----" in p
    assert "---- Candidate 3 ----" in p
    assert "hallo welt" in p
    assert "guten tag welt" in p
    assert "Output only the translation" in p


# ---------------------------------------------------------------------------
# MBR-chrF
# ---------------------------------------------------------------------------

def test_mbr_chrf_empty_group() -> None:
    fn = lite_agg.get("mbr-chrf")
    assert fn([]) == ""


def test_mbr_chrf_single_candidate() -> None:
    fn = lite_agg.get("mbr-chrf")
    assert fn(["hallo welt"]) == "hallo welt"


@pytest.mark.skipif(not _HAS_SACREBLEU, reason="sacrebleu not installed")
def test_mbr_chrf_picks_consensus() -> None:
    """The first 3 candidates are near-identical; the 4th is an outlier.
    MBR-chrF should pick one of the consensus translations, not the outlier.
    """
    fn = lite_agg.get("mbr-chrf")
    group = [
        "the cat sat on the mat",
        "the cat sat on the mat.",
        "the cat sat on a mat",
        "completely unrelated translation about dogs and dinosaurs",
    ]
    pick = fn(group)
    assert pick != group[3], "MBR-chrF should reject the outlier"
    assert pick in group[:3]


# ---------------------------------------------------------------------------
# TASER score parsing
# ---------------------------------------------------------------------------

# Parser tests go through the public scorer with mocked backend responses
# rather than importing private helpers (the register.py module is not
# kept in sys.modules by conftest's loader).

@pytest.mark.asyncio
async def test_taser_rf_parses_plain_integer() -> None:
    scorer = qe_scorer.get("taser-rf")
    score = await scorer(_MockBackend("Final score (0-100):\n85"), "src", "cand")
    assert score == pytest.approx(0.85)


@pytest.mark.asyncio
async def test_taser_rf_takes_final_integer() -> None:
    scorer = qe_scorer.get("taser-rf")
    text = "Accuracy: 90. Fluency: 70. Overall, considering all factors, 78."
    score = await scorer(_MockBackend(text), "src", "cand")
    assert score == pytest.approx(0.78)


@pytest.mark.asyncio
async def test_taser_rf_no_integers_returns_zero() -> None:
    scorer = qe_scorer.get("taser-rf")
    score = await scorer(_MockBackend("no integers here at all"), "src", "cand")
    assert score == 0.0


@pytest.mark.asyncio
async def test_taser_rf_out_of_range_skipped() -> None:
    scorer = qe_scorer.get("taser-rf")
    # 200 is out of [0, 100]; parser should fall through to the valid 42
    score = await scorer(_MockBackend("score 200, actually 42"), "src", "cand")
    assert score == pytest.approx(0.42)


# ---------------------------------------------------------------------------
# TASER scorer (mocked backend)
# ---------------------------------------------------------------------------

@dataclass
class _MockResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class _MockBackend:
    """Conforms to the parts of OpenAIBackend that taser_rf uses."""
    def __init__(self, response_text: str) -> None:
        self._response = response_text
        self.calls: list[list[str]] = []

    async def generate(self, prompts: list[str]) -> list[_MockResponse]:
        self.calls.append(list(prompts))
        return [_MockResponse(text=self._response) for _ in prompts]


class _ErrorBackend:
    async def generate(self, prompts: list[str]) -> list[_MockResponse]:
        raise RuntimeError("API down")


@pytest.mark.asyncio
async def test_taser_rf_returns_normalized_score() -> None:
    scorer = qe_scorer.get("taser-rf")
    backend = _MockBackend("Reasoning... Final score (0-100):\n72")
    score = await scorer(backend, "hello world", "hallo welt")
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(0.72)
    assert len(backend.calls) == 1
    # The prompt should embed both source and candidate
    sent = backend.calls[0][0]
    assert "hello world" in sent
    assert "hallo welt" in sent


@pytest.mark.asyncio
async def test_taser_rf_empty_candidate_short_circuits() -> None:
    scorer = qe_scorer.get("taser-rf")
    backend = _MockBackend("99")
    score = await scorer(backend, "hello", "")
    assert score == 0.0
    assert backend.calls == []  # no API call made


@pytest.mark.asyncio
async def test_taser_rf_backend_error_returns_none() -> None:
    """On transient backend failure, scorer returns None (not 0.0).

    The None signals to score_candidates that this score should NOT be
    cached, so the next encounter of the same (source, candidate) will
    retry. Caching 0.0 would poison the candidate's score for the run.
    """
    scorer = qe_scorer.get("taser-rf")
    score = await scorer(_ErrorBackend(), "hello", "hallo")
    assert score is None


# ---------------------------------------------------------------------------
# QECache + score_candidates helper
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_qe_cache_basic_put_get() -> None:
    cache = QECache()
    assert await cache.get("src", "cand") is None
    assert cache.misses == 1
    await cache.put("src", "cand", 0.7)
    assert await cache.get("src", "cand") == pytest.approx(0.7)
    assert cache.hits == 1


@pytest.mark.asyncio
async def test_qe_cache_hit_rate() -> None:
    cache = QECache()
    await cache.get("a", "x")     # miss
    await cache.put("a", "x", 0.5)
    await cache.get("a", "x")     # hit
    await cache.get("a", "x")     # hit
    assert cache.hit_rate == pytest.approx(2 / 3)


@pytest.mark.asyncio
async def test_score_candidates_uses_cache_across_calls() -> None:
    """A candidate that recurs across calls should only hit the backend once."""

    @dataclass
    class _Prob:
        orig_prompt: str
        candidates: list[str]

    call_count = 0

    async def fake_scorer(backend, source, candidate, **kw):
        nonlocal call_count
        call_count += 1
        # Deterministic score based on candidate length
        return len(candidate) / 100.0

    cache = QECache()
    problems = [_Prob(orig_prompt="src1", candidates=["c1", "c2"])]

    scores1 = await score_candidates(backend=None, scorer_fn=fake_scorer,
                                     problems=problems, cache=cache)
    assert len(scores1) == 2
    assert call_count == 2

    # Same problems again — every candidate is a cache hit
    scores2 = await score_candidates(backend=None, scorer_fn=fake_scorer,
                                     problems=problems, cache=cache)
    assert scores2 == scores1
    assert call_count == 2, "cache should have prevented additional scorer calls"
    assert cache.hits >= 2


@pytest.mark.asyncio
async def test_score_candidates_does_not_cache_none_failures() -> None:
    """Scorer-failure (returns None) must NOT be cached.

    Otherwise a transient API blip on the first scoring of a candidate
    would poison its score for the entire run.
    """

    @dataclass
    class _Prob:
        orig_prompt: str
        candidates: list[str]

    call_count = 0
    fail_first_n = 1  # first scorer call returns None, subsequent succeed

    async def flaky_scorer(backend, source, candidate, **kw):
        nonlocal call_count
        call_count += 1
        if call_count <= fail_first_n:
            return None     # simulate transient API failure
        return 0.42         # success on retry

    cache = QECache()
    problems = [_Prob(orig_prompt="src1", candidates=["c1"])]

    # First scoring: fails → returns 0.0 fallback, does NOT cache
    scores1 = await score_candidates(backend=None, scorer_fn=flaky_scorer,
                                     problems=problems, cache=cache)
    assert scores1[(0, 0)] == 0.0
    assert cache.size == 0, "failed score must not enter the cache"

    # Second scoring: succeeds → returns real score, caches it
    scores2 = await score_candidates(backend=None, scorer_fn=flaky_scorer,
                                     problems=problems, cache=cache)
    assert scores2[(0, 0)] == pytest.approx(0.42)
    assert cache.size == 1, "successful retry should now be cached"

    # Third scoring: cache hit
    scores3 = await score_candidates(backend=None, scorer_fn=flaky_scorer,
                                     problems=problems, cache=cache)
    assert scores3[(0, 0)] == pytest.approx(0.42)
    assert call_count == 2, "third call should have hit cache, not the scorer"


# ---------------------------------------------------------------------------
# wmt25-multimetric evaluator shape
# ---------------------------------------------------------------------------

def test_wmt25_multimetric_returns_expected_keys() -> None:
    fn = evaluation.get("wmt25-multimetric")
    result = fn(
        candidates=["hallo welt", "hallo, welt"],
        gt="hallo welt",
        options={"source_raw": "hello world", "src_lang": "en", "tgt_lang": "de"},
        candidate_confidences={0: 0.8, 1: 0.7},
    )
    # New schema (COMET dropped): chrF + GEMBA + length_ratio + housekeeping keys
    for k in ("pred_accuracies", "mean_acc", "chrf", "best_chrf",
              "gemba", "best_gemba", "length_ratio"):
        assert k in result, f"missing key {k}"
    # COMET keys must NOT be present anymore
    assert "comet22" not in result
    assert "best_comet22" not in result
    assert len(result["pred_accuracies"]) == 2
    assert isinstance(result["mean_acc"], float)
    assert 0.0 <= result["length_ratio"] <= 5.0
    # GEMBA passthrough — mean of [0.8, 0.7]
    assert result["gemba"] == pytest.approx(0.75)
    assert result["best_gemba"] == pytest.approx(0.8)


def test_wmt25_multimetric_no_confidences_zeros_gemba() -> None:
    """When the orchestrator doesn't thread candidate_confidences (e.g. loop 0
    eval before any scoring has happened), GEMBA stats default to 0."""
    fn = evaluation.get("wmt25-multimetric")
    result = fn(
        candidates=["hallo welt"],
        gt="hallo welt",
        options={"source_raw": "hello world"},
    )
    assert result["gemba"] == 0.0
    assert result["best_gemba"] == 0.0


def test_wmt25_multimetric_minimal_options_still_works() -> None:
    """Evaluator must run with no source_raw or extra options (chrF is reference-based,
    GEMBA falls back to 0 — both work fine without source)."""
    fn = evaluation.get("wmt25-multimetric")
    result = fn(
        candidates=["hallo welt"],
        gt="hallo welt",
        options={},
    )
    # chrF should still be computed (close to 1.0 on identical strings)
    assert result["chrf"] > 0.9
    assert result["gemba"] == 0.0  # no confidences passed → defaults to 0


# ---------------------------------------------------------------------------
# Config: qe mode validation
# ---------------------------------------------------------------------------

def test_qe_mode_requires_fitness_backend() -> None:
    cfg = RunConfig(
        routing=RoutingConfig(k=2, population=4, loops=2, fitness="qe"),
        models=[_model(), _model()],
        fitness_backend=None,
    )
    with pytest.raises(ValueError, match="fitness_backend"):
        validate_scoring_policy(cfg)


def test_qe_mode_with_fitness_backend_validates() -> None:
    cfg = RunConfig(
        routing=RoutingConfig(k=2, population=4, loops=2, fitness="qe"),
        models=[_model(), _model()],
        fitness_backend=_model(),
    )
    # Should not raise
    validate_scoring_policy(cfg)


def test_qe_mode_skips_scoring_model_requirement() -> None:
    """qe mode bypasses the multi-model -> scoring_model.vllm_extensions check."""
    cfg = RunConfig(
        routing=RoutingConfig(k=2, population=4, loops=2, fitness="qe"),
        models=[_model(), _model(), _model()],
        fitness_backend=_model(),
        scoring_model=None,  # would normally be required for multi-model
    )
    validate_scoring_policy(cfg)


def test_routing_config_qe_scorer_default() -> None:
    rc = RoutingConfig(k=1, population=2, loops=1)
    assert rc.qe_scorer == "taser-rf"


def test_routing_config_qe_scorer_override() -> None:
    rc = RoutingConfig(k=1, population=2, loops=1, qe_scorer="my-custom-scorer")
    assert rc.qe_scorer == "my-custom-scorer"
