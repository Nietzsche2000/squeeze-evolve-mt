"""WMT25 General MT benchmark operators.

Reference-free TASER over an LRM as the routing fitness signal, MBR-chrF
for lite aggregation of free-form translations, and a multi-metric
evaluator that reports COMET-22 (if installed) alongside chrF and a
length-ratio sanity check.

All benchmark-specific logic lives here. The orchestrator's QE-fitness
dispatch (added when ``routing.fitness == "qe"``) routes each candidate
through ``taser-rf`` via the configured ``fitness_backend`` model.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from squeeze_evolve import evaluation, lite_agg, qe_scorer, recombination

logger = logging.getLogger("squeeze_evolve")


# ---------------------------------------------------------------------------
# Recombination — aggregate candidate translations into one improved output
# ---------------------------------------------------------------------------

@recombination.register("wmt25-aggregate")
def wmt25_aggregate(query: str, candidates: list[str], **kwargs: Any) -> str:
    """Build an MT-aware aggregation prompt.

    The *query* is the original (already-templated) translation prompt produced
    by ``scripts/prepare_wmt25.py`` — e.g. starting with
    "Translate the following English text into German...". The recombination
    prompt asks the model to refine / aggregate the candidate translations
    while staying faithful to that original task.
    """
    if not candidates:
        return query

    parts: list[str] = []
    if len(candidates) == 1:
        parts.append(
            "Below is a translation task and one candidate translation. "
            "The candidate may contain inaccuracies, awkward phrasings, or omissions. "
            "Refine it into an improved, faithful, and fluent translation.\n"
        )
    else:
        parts.append(
            f"Below is a translation task and {len(candidates)} candidate translations. "
            "They may differ in accuracy or fluency. "
            "Aggregate the strongest ideas from each and produce a single, improved translation. "
            "Where candidates disagree on meaning, prefer the rendering most faithful to the source.\n"
        )

    parts.append("Original task:\n")
    parts.append(query.strip() + "\n")
    parts.append("Candidate translations:\n")
    for i, c in enumerate(candidates, 1):
        parts.append(f"---- Candidate {i} ----\n{(c or '').strip()}\n")
    parts.append(
        "Now write a single improved translation. "
        "Output only the translation text itself, with no commentary, "
        "no quotes, and no explanation."
    )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# QE scorer — TASER reference-free
# ---------------------------------------------------------------------------

# Approximation of the TASER reference-free prompt (Apple, arXiv 2510.00255).
# The original paper uses an LRM with zero-shot step-by-step reasoning to
# score translation quality on a normalized scale. Configure the
# ``fitness_backend`` with a reasoning-capable model (e.g. gpt-5 with
# ``reasoning_effort="low"`` or "high").
_TASER_RF_PROMPT = """You are an expert machine translation evaluator.

Below is a translation task and a candidate translation. Evaluate the candidate \
on a 0-100 integer scale. Consider:
  1. Accuracy: does it preserve the meaning of the source?
  2. Fluency: is it grammatical and natural in the target language?
  3. Completeness: are there omissions, additions, or hallucinations?

You may reason about each criterion internally. In your final line, output \
ONLY a single integer 0-100 with no other text, no units, no explanation.

Translation task:
{source}

Candidate translation:
{candidate}

Final score (0-100):"""


_SCORE_RE = re.compile(r"\b(\d{1,3})\b")


def _extract_taser_score(text: str) -> float:
    """Parse a 0-100 integer from a TASER response. Returns normalized [0, 1].

    Searches from the end so we pick the model's final answer rather than
    any intermediate scores it mentions while reasoning.
    """
    if not text:
        return 0.0
    matches = list(_SCORE_RE.finditer(text))
    if not matches:
        return 0.0
    for m in reversed(matches):
        v = int(m.group(1))
        if 0 <= v <= 100:
            return v / 100.0
    return 0.0


@qe_scorer.register("taser-rf")
async def taser_rf(backend: Any, source: str, candidate: str, **kwargs: Any) -> float | None:
    """Reference-free TASER over the configured fitness_backend.

    Returns:
      * A normalized quality score in [0, 1] on success.
      * 0.0 for an empty / whitespace candidate (semantically "lowest fitness",
        safe to cache).
      * None on transient failure (API error, empty response) — signals to the
        cache layer NOT to memoize, so the next encounter retries.
    """
    if not candidate.strip():
        return 0.0
    prompt = _TASER_RF_PROMPT.format(source=source, candidate=candidate)
    try:
        responses = await backend.generate([prompt])
    except Exception as exc:  # noqa: BLE001
        logger.warning("taser-rf scoring failed (will retry on next encounter): %s", exc)
        return None
    if not responses:
        return None
    return _extract_taser_score(responses[0].text)


# ---------------------------------------------------------------------------
# GEMBA-DA (reference-free) — Kocmi & Federmann, arXiv 2302.14520
# ---------------------------------------------------------------------------

# GEMBA-DA reference-free uses a minimal direct-assessment prompt. The original
# paper used GPT-4 with greedy decoding; we use the configured fitness_backend.
# Optional src_lang_name / tgt_lang_name come from row options if available.
_GEMBA_DA_RF_PROMPT = """Score the following translation \
from {src_lang} to {tgt_lang} on a continuous scale from 0 to 100, where \
a score of zero means "no meaning preserved" and score of one hundred means \
"perfect meaning and grammar".

{src_lang} source: "{source}"
{tgt_lang} translation: "{candidate}"

Score (0-100): """


@qe_scorer.register("gemba-da")
async def gemba_da(backend: Any, source: str, candidate: str, **kwargs: Any) -> float | None:
    """Reference-free GEMBA-DA direct-assessment QE.

    Lightweight LLM-as-judge: prompt the fitness_backend with the source +
    candidate, ask for a 0-100 quality score, parse the final integer.
    Cheaper than TASER (no chain-of-thought instruction; shorter responses).

    Returns:
      * A normalized quality score in [0, 1] on success.
      * 0.0 for an empty / whitespace candidate (safe to cache).
      * None on transient failure (API error, empty response) — signals to
        the cache layer NOT to memoize, so the next encounter retries.

    Reads optional ``src_lang_name`` / ``tgt_lang_name`` from kwargs to label
    the source / target language for the model. Falls back to "the source
    language" / "the target language" if not present.
    """
    if not candidate.strip():
        return 0.0
    src_lang = str(kwargs.get("src_lang_name") or "the source language")
    tgt_lang = str(kwargs.get("tgt_lang_name") or "the target language")
    prompt = _GEMBA_DA_RF_PROMPT.format(
        src_lang=src_lang, tgt_lang=tgt_lang,
        source=source, candidate=candidate,
    )
    try:
        responses = await backend.generate([prompt])
    except Exception as exc:  # noqa: BLE001
        logger.warning("gemba-da scoring failed (will retry on next encounter): %s", exc)
        return None
    if not responses:
        return None
    # Same parser as TASER: 0-100 integer, normalized to [0, 1].
    return _extract_taser_score(responses[0].text)


# ---------------------------------------------------------------------------
# Lite aggregation — MBR with chrF utility
# ---------------------------------------------------------------------------

@lite_agg.register("mbr-chrf")
def mbr_chrf(group: list[str], **kwargs: Any) -> str:
    """Minimum-Bayes-Risk selection with intra-group chrF as utility.

    Picks ``argmax_i mean_{j != i} chrF(c_i, c_j)`` — the candidate that is
    most consistent with the rest of the group. Free-form text equivalent
    of majority vote; zero model calls.
    """
    if not group:
        return ""
    if len(group) == 1:
        return group[0]
    try:
        from sacrebleu import sentence_chrf
    except ImportError:
        logger.warning(
            "sacrebleu not installed; mbr-chrf falling back to first candidate. "
            "Install with `uv sync --extra mt`."
        )
        return group[0]

    utilities: list[float] = []
    for i, c_i in enumerate(group):
        if not c_i:
            utilities.append(0.0)
            continue
        total = 0.0
        n = 0
        for j, c_j in enumerate(group):
            if i == j or not c_j:
                continue
            total += sentence_chrf(c_i, [c_j]).score
            n += 1
        utilities.append(total / n if n > 0 else 0.0)
    return group[int(np.argmax(utilities))]


# ---------------------------------------------------------------------------
# Evaluation — multi-metric oracle scoring
# ---------------------------------------------------------------------------

_comet_model: Any = None

# Module-level COMET score cache.
# Under `update: accumulate`, the same (source, candidate, reference) triple
# is re-evaluated every loop as the population grows. With pop=8 + loops=5
# that's 5x redundant work on identical inputs — ~67% of total COMET wall time.
# This cache makes only the NEW candidates incur a COMET predict call.
# Key: sha1(source ∥ \x00 ∥ candidate ∥ \x00 ∥ reference). Value: float score.
_COMET_CACHE: dict[str, float] = {}


def _comet_cache_key(source: str, candidate: str, reference: str) -> str:
    import hashlib
    h = hashlib.sha1()
    h.update(source.encode("utf-8", errors="replace"))
    h.update(b"\x00")
    h.update(candidate.encode("utf-8", errors="replace"))
    h.update(b"\x00")
    h.update(reference.encode("utf-8", errors="replace"))
    return h.hexdigest()


def _load_comet() -> Any:
    """Lazily load Unbabel/wmt22-comet-da. Returns None on import failure."""
    global _comet_model
    if _comet_model is not None:
        return _comet_model
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        logger.warning(
            "unbabel-comet not installed; COMET scores will be 0.0. "
            "Install with `uv sync --extra mt`."
        )
        return None
    path = download_model("Unbabel/wmt22-comet-da")
    _comet_model = load_from_checkpoint(path)
    return _comet_model


def _comet_scores(source: str, candidates: list[str], reference: str) -> list[float]:
    if not source:
        return [0.0] * len(candidates)

    # First pass: pull cache hits, queue misses
    n = len(candidates)
    results: list[float] = [0.0] * n
    miss_idx: list[int] = []
    miss_cands: list[str] = []
    for i, c in enumerate(candidates):
        cand_text = c or ""
        key = _comet_cache_key(source, cand_text, reference)
        cached = _COMET_CACHE.get(key)
        if cached is not None:
            results[i] = cached
        else:
            miss_idx.append(i)
            miss_cands.append(cand_text)

    if not miss_cands:
        return results  # everything cached — no COMET call this loop

    model = _load_comet()
    if model is None:
        for i in miss_idx:
            results[i] = 0.0
        return results

    data = [{"src": source, "mt": c, "ref": reference} for c in miss_cands]
    try:
        # num_workers must be >0 — unbabel-comet 2.2.7 sets multiprocessing_context
        # unconditionally which torch's DataLoader rejects when num_workers=0.
        out = model.predict(data, batch_size=8, gpus=0, num_workers=2, progress_bar=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("COMET prediction failed for %d candidates: %s", len(miss_cands), exc)
        # Failed scores are NOT cached — next loop retries.
        for i in miss_idx:
            results[i] = 0.0
        return results

    # Slot the fresh scores back into the results list and cache them.
    fresh_scores = [float(s) for s in out["scores"]]
    for i, orig_idx in enumerate(miss_idx):
        score = fresh_scores[i]
        results[orig_idx] = score
        cand_text = miss_cands[i]
        _COMET_CACHE[_comet_cache_key(source, cand_text, reference)] = score
    return results


def _length_ratio(candidate: str, reference: str) -> float:
    rl = len((reference or "").split())
    if rl == 0:
        return 0.0
    return len((candidate or "").split()) / rl


@evaluation.register("wmt25-multimetric")
def wmt25_multimetric(candidates: list[str], gt: Any, **kwargs: Any) -> dict[str, Any]:
    """Per-population evaluation: chrF + length-ratio + GEMBA.

    Skips COMET entirely — COMET inference is CPU-heavy and dominated
    eval wall time without adding signal for the deadline-bound study.
    The two tracked metrics are:

      * **chrF** — reference-based character-n-gram F-score (sacrebleu).
        Mean and best-of-population.
      * **GEMBA** — reference-free QE scores already computed by the
        orchestrator's QE-scoring phase. Sourced from
        ``kwargs["candidate_confidences"]`` if the orchestrator threads
        it through, otherwise 0.0.

    plus a length-ratio sanity check.
    """
    reference = str(gt or "")

    # chrF — fast, no model load
    try:
        from sacrebleu import sentence_chrf
        chrf_per = [
            (sentence_chrf(c or "", [reference]).score / 100.0)
            for c in candidates
        ]
    except ImportError:
        chrf_per = [0.0] * len(candidates)

    # Length ratio — sanity check for under/over-translation
    lr_per = [_length_ratio(c, reference) for c in candidates]

    # GEMBA — pulled from the orchestrator's candidate_confidences if available.
    # The orchestrator may or may not pass this through; if absent, return 0.
    #
    # Important: under `update: accumulate`, the eval phase runs AFTER
    # recombination. The candidates added by this loop's recombination are
    # NOT in candidate_confidences yet (they'll be scored next loop). If we
    # padded those positions with 0, the mean would be artificially deflated
    # (e.g. loop 1 mean drops from ~0.85 to ~0.42 because half the pop is
    # un-scored). Aggregate only over the candidates that actually have
    # scores; this gives the true "fitness of the scored population" signal.
    confs = kwargs.get("candidate_confidences") or {}
    if isinstance(confs, dict) and confs:
        gemba_per = [float(v) for v in confs.values()]
    else:
        gemba_per = [0.0] * len(candidates)

    return {
        # mean_acc is the headline number the orchestrator plots; use chrF since
        # it's the only reference-based metric we still compute.
        "mean_acc": float(np.mean(chrf_per)) if chrf_per else 0.0,
        "chrf": float(np.mean(chrf_per)) if chrf_per else 0.0,
        "best_chrf": float(np.max(chrf_per)) if chrf_per else 0.0,
        "gemba": float(np.mean(gemba_per)) if gemba_per else 0.0,
        "best_gemba": float(np.max(gemba_per)) if gemba_per else 0.0,
        "length_ratio": float(np.mean(lr_per)) if lr_per else 0.0,
        "pred_accuracies": chrf_per,
    }
