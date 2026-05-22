# WMT25 MT Variant — End-to-End Flow

How a WMT25 General MT document moves through Squeeze-Evolve's
cost-routed evolutionary loop. Companion to `README.md` (which covers
setup and run commands); this doc explains *what happens to each
document* between parquet-in and metrics-out.

---

## Pipeline at a glance

```
                              ┌──────────────────────────┐
   raw JSONL                  │  scripts/prepare_wmt25   │
   (wmt25-genmt.jsonl)  ───▶ │  jsonl → parquet         │ ──▶ data/wmt25/test.parquet
                              │  · embeds prompt_instr.  │     (1,662 rows × 15 pairs)
                              │  · filters to refs-only  │
                              └──────────────────────────┘
                                          │
                                          ▼
              ┌──────────────────────────────────────────────────┐
              │  RoutingOrchestrator.run()                       │
              │                                                  │
              │  Loop 0 (initialisation, all on gpt-5)           │
              │  ┌─────────────────────────────────────────────┐ │
              │  │ 16 candidate translations per doc           │ │
              │  └─────────────────────────────────────────────┘ │
              │                  │                               │
              │  Loops 1..4  ◀───┤                               │
              │  ┌─────────────────────────────────────────────┐ │
              │  │ 1. SCORE       TASER QE via fitness_backend │ │
              │  │                (gpt-5 reasoning=low)        │ │
              │  │                cached by (source,candidate) │ │
              │  │                                             │ │
              │  │ 2. SELECT      uniform K=4 subsets,         │ │
              │  │                M=16 groups per doc          │ │
              │  │                                             │ │
              │  │ 3. ROUTE       percentile threshold (50.0)  │ │
              │  │                ├─ low fitness  → gpt-5      │ │
              │  │                ├─ high fitness → gpt-5-mini │ │
              │  │                └─ (optional)   → mbr-chrf   │ │
              │  │                                             │ │
              │  │ 4. RECOMBINE   per tier, in parallel        │ │
              │  │                (wmt25-aggregate prompt)     │ │
              │  │                                             │ │
              │  │ 5. UPDATE      population ← new candidates  │ │
              │  └─────────────────────────────────────────────┘ │
              │                  │                               │
              │                  ▼                               │
              │  Evaluate (after every loop)                     │
              │  ┌─────────────────────────────────────────────┐ │
              │  │ wmt25-multimetric: COMET-22 + chrF +        │ │
              │  │                    length-ratio             │ │
              │  └─────────────────────────────────────────────┘ │
              └──────────────────────────────────────────────────┘
                                          │
                                          ▼
                          results/wmt25/example.json
                          artifacts/wmt25/example/metrics.json
                          artifacts/wmt25/example/checkpoints/
```

---

## Stage 0 — Data preparation

**Script:** `scripts/prepare_wmt25.py`

Reads `data/wmt25/raw/wmt25-genmt.jsonl` (the official WMT25 General
MT release) and emits one parquet row per source document:

| Parquet column | Source field | Purpose |
|---|---|---|
| `prompt` | `prompt_instruction` + `\n\n` + `src_text` | What the orchestrator sends to the generation models. The organizer-provided `prompt_instruction` is professional-translator framing, locale-aware, domain-aware. |
| `reward_model.ground_truth` | `refs.refA.ref` | Used by COMET / chrF in the evaluator. Rows without `refA` are dropped. |
| `options.source_raw` | `src_text` | Raw source (no prompt wrapper). COMET needs this — it scores `(src, mt, ref)` triples. |
| `options.src_lang` / `tgt_lang` | row fields | Plus `src_lang_name`, `tgt_lang_name` (ISO-639 → English name lookup). |
| `options.domain` | row field | One of: `news`, `social`, `speech`, `edu`, `dialogue`, `literary`. |
| `options.doc_id` | row field | WMT25's structured doc id (`<src>-<tgt>_#_<domain>_#_<name>`). |

**Filter behavior:** rows with empty `refs={}` are silently dropped
(`prepare_wmt25.py:_extract_ref`). The full release has 3,080 rows
across 31 language pairs; after ref-filtering, 1,662 rows across 15
pairs survive.

---

## Stage 1 — Loop 0 (initial population)

**Code:** `orchestrator.py::_loop0` (≈ line 181)

```
for each doc in problems:
    prompt ← _recomb(orig_prompt, candidates=[])         # empty → returns prompt unchanged
    responses ← gpt-5.generate_batched([prompt] × 16)    # population=16
    doc.candidates ← [r.text for r in responses]
```

- Uses **`self.backends[-1]`** — the most expensive tier (`gpt-5`).
  This is the single strongest predictor of final quality per the
  paper, so it always goes to the best model regardless of routing
  config.
- Generates `population=16` candidate translations per doc, in
  parallel up to `max_concurrency=8`.
- No fitness scoring yet. Routing only kicks in from loop 1.

After loop 0, every doc has a population of 16 GPT-5 translations
that disagree with each other.

---

## Stage 2 — Loops 1..4 (evolution)

**Code:** `orchestrator.py::_evolve_loop` (≈ line 247)

Each loop does five things, in order.

### 2.1  SCORE — TASER QE via the fitness_backend

**Code:** `orchestrator.py::_score_population` + `algorithm/qe_scoring.py`

```python
if cfg.routing.fitness == "qe":
    scores = await qe_score_candidates(
        backend=self.qe_backend,           # gpt-5, reasoning_effort="low"
        scorer_fn=self._qe_scorer_fn,      # qe_scorer.get("taser-rf")
        problems=problems,
        cache=self._qe_cache,              # run-scoped QECache
        ...,
    )
```

For each `(problem, candidate)` pair that isn't already in the cache,
the orchestrator calls `taser-rf`:

1. Render the TASER prompt:
   ```
   You are an expert machine translation evaluator.

   Below is a translation task and a candidate translation.
   Evaluate the candidate on a 0–100 integer scale. Consider:
     1. Accuracy
     2. Fluency
     3. Completeness

   In your final line, output ONLY a single integer 0-100.

   Translation task:
   {source}

   Candidate translation:
   {candidate}

   Final score (0-100):
   ```
2. Send to `gpt-5` with `reasoning_effort="low"` and
   `temperature=0`.
3. Parse the response back-to-front for an integer ∈ [0, 100]
   (`benchmarks/wmt25/register.py::_extract_taser_score`).
4. Normalise to `[0, 1]` and cache under `sha1(source ∥ candidate)`.

Result: `candidate_scores: dict[(problem_idx, candidate_idx) → float]`,
with each value being a normalised TASER QE score.

**Cache impact:** under `update: replace`, the population is wholly
replaced each loop, so cache hits are limited to coincidental string
matches across loops. Under `update: accumulate`, the old candidates
stay in the population and re-scoring is fully cached — typically
50%+ hit rate by loop 3.

### 2.2  SELECT — fitness-weighted K-subsets

**Code:** `algorithm/operators.py::select_weighted`

For each doc, draw `groups=16` K-subsets of size `k=4` from the
current population, where the probability of a candidate being chosen
is `softmax(taser_score / 0.5)`. At `selection_temperature=0.5`,
high-TASER candidates appear in groups roughly 3× more often than
low-TASER candidates (sample-without-replacement within a group, so the
top of the population doesn't dominate any single group). Each subset
is one "group" that will be recombined.

> **Baseline ablation** (`configs/baseline.py`) instead uses
> `select_uniform` with `selection_temperature=1.0`, which makes
> selection essentially random regardless of fitness. Both configs
> share everything else; running them side-by-side tests whether
> fitness-weighted group composition actually improves COMET vs.
> random groups at matched cost.

### 2.3  ROUTE — percentile thresholds

**Code:** `algorithm/operators.py::compute_thresholds` + `assign_routes`

Per doc, compute the per-group fitness:
```python
group_fitness = mean([candidate_scores[(doc, i)] for i in group])
```
(`fitness.get("qe")` is just `np.mean`, registered alongside the
existing `confidence` aggregator.)

Then split groups by per-doc percentile thresholds. With
`confidence_percentiles=[50.0]` and 2 models:

| Group fitness | Routed to |
|---|---|
| Below per-doc median | `model_1` = **gpt-5** (the harder groups get the stronger model) |
| Above per-doc median | `model_0` = **gpt-5-mini** (the consensus groups get the cheaper model) |

If `lite_fraction > 0`, the easiest fraction of the `model_0` bucket
falls through to **`mbr-chrf`** (no API call at all — see Stage 2.4
below).

Thresholds are **per-doc**, not global. This means cost-routing adapts
to each document's difficulty: a doc where all 16 candidates agree
mostly bypasses gpt-5; a doc where they disagree wildly mostly hits
gpt-5.

### 2.4  RECOMBINE — per tier, in parallel

**Code:** `orchestrator.py::_evolve_loop` (the `_agg_tier` block ≈ line 305)
and `benchmarks/wmt25/register.py::wmt25_aggregate`

For each non-lite group, build a recombination prompt:

```
Below is a translation task and 4 candidate translations.
They may differ in accuracy or fluency. Aggregate the
strongest ideas from each and produce a single, improved
translation. Where candidates disagree on meaning, prefer
the rendering most faithful to the source.

Original task:
{prompt_instruction + src_text}

Candidate translations:
---- Candidate 1 ---- {c1}
---- Candidate 2 ---- {c2}
---- Candidate 3 ---- {c3}
---- Candidate 4 ---- {c4}

Now write a single improved translation. Output only the
translation text itself, with no commentary.
```

Each tier's batch runs **in parallel** via `asyncio.gather`. So all
gpt-5 groups for all docs go out concurrently, and all gpt-5-mini
groups go out concurrently. The wall-clock time per loop is bounded
by `max(tier_latency)`, not the sum.

For `lite`-routed groups, no API call is made. Instead,
**MBR-chrF** picks the most-consensus candidate:

```python
def mbr_chrf(group):
    return argmax_i mean_{j ≠ i} chrF(group[i], group[j])
```

This is the free-form analogue of majority-vote (which is meaningless
for translations): the candidate that is most chrF-similar to all the
others wins. Pure `sacrebleu`, zero API cost.

### 2.5  UPDATE — accumulate (default) or replace

**Code:** `algorithm/operators.py::update_accumulate` / `update_replace`

The production config uses `accumulate`: new candidates are appended
to the existing population rather than replacing it. The population
grows across loops:

| Loop | Population size |
|---|---|
| 0 | 16 (initial) |
| 1 | 16 + 16 = 32 |
| 2 | 32 + 16 = 48 |
| 3 | 48 + 16 = 64 |
| 4 | 64 + 16 = **80** |

Combined with weighted selection (Stage 2.2), this means the best
candidates from every loop stay in the selection pool and can be
recombined again later. Without accumulate, a high-TASER candidate
from loop 1 would be discarded before loop 2 — so the fitness signal
we paid TASER to compute would not actually drive evolutionary
exploitation.

> **Baseline ablation** (`configs/baseline.py`) uses `update: replace`,
> which keeps the population at a fixed size of 16 across all loops
> (loop-N population = loop-N recombinations only). Running both
> configs at matched seed isolates whether history retention is the
> dominant effect or whether weighted selection alone is enough.

Note: the QE cache benefit is small in either mode — both generate 16
fresh recombinations per loop, so per-loop *new* TASER calls are 16
either way. Accumulate's main value is selection-pool richness, not
cost savings.

---

## Stage 3 — Evaluation

**Code:** `orchestrator.py::_evaluate` + `benchmarks/wmt25/register.py::wmt25_multimetric`

After every loop (including loop 0), every doc's current population is
scored against the reference:

| Metric | Source | Notes |
|---|---|---|
| `comet22` | Unbabel/wmt22-comet-da | Primary signal. Lazy-loaded local model. Mean across the population. |
| `best_comet22` | same | Max across the population (best-of-N upper bound). |
| `chrf` | sacrebleu | Character n-gram F-score, normalised to [0, 1]. |
| `best_chrf` | sacrebleu | Best-of-N. |
| `length_ratio` | word counts | Sanity check for under/over-translation. ~1.0 is healthy. |

`mean_acc` is aliased to `comet22` so the orchestrator's existing
`mean_acc` curve stays meaningful.

`aggregate_eval_results` averages every numeric key across docs and
emits them as `eval_<key>` in `metrics.json`.

---

## Worked example: one doc through one loop

Take doc `en-cs_CZ_#_news_#_en.ndtv.com.357237` — a short news article,
~1,940 source chars (~485 tokens).

| Step | Action | Cost (approx) |
|---|---|---|
| Loop 0 init | gpt-5 generates 16 candidate translations | $0.08 |
| Loop 1 — score | TASER on 16 fresh candidates × gpt-5 (low reasoning) | $0.16 (no cache) |
| Loop 1 — select | uniform random 16 groups × K=4 | $0 |
| Loop 1 — route | per-doc median split → 8 to gpt-5, 8 to gpt-5-mini | $0 |
| Loop 1 — recombine | 8 gpt-5 calls + 8 gpt-5-mini calls (parallel) | $0.06 + $0.01 |
| Loop 1 — update | replace population with 16 new candidates | $0 |
| **Per-doc per-loop subtotal** | | **~$0.31** |
| × 4 evolutionary loops | | **~$1.24** |
| + loop 0 init | | **~$0.08** |
| **Per-doc total** | | **~$1.32** |

(See README "Costs" section for full-benchmark scaling.)

---

## Where each component lives

| Concept | File | Symbol |
|---|---|---|
| QE-mode dispatch in scoring | `src/squeeze_evolve/algorithm/orchestrator.py` | `_score_population` (the `if cfg.routing.fitness == "qe":` branch) |
| QE cache + parallel scorer | `src/squeeze_evolve/algorithm/qe_scoring.py` | `QECache`, `score_candidates` |
| `qe_scorer` registry | `src/squeeze_evolve/algorithm/operators.py` | `qe_scorer: Registry[Callable]` |
| `fitness["qe"]` aggregator | `src/squeeze_evolve/algorithm/operators.py` | `@fitness.register("qe")` (mean) |
| `fitness_backend` config + qe validation | `src/squeeze_evolve/core/config.py` | `RunConfig.fitness_backend`, `validate_scoring_policy` qe-branch |
| TASER-RF prompt + parser | `benchmarks/wmt25/register.py` | `_TASER_RF_PROMPT`, `_extract_taser_score`, `taser_rf` |
| MT recombination prompt | `benchmarks/wmt25/register.py` | `wmt25_aggregate` |
| MBR-chrF lite aggregation | `benchmarks/wmt25/register.py` | `mbr_chrf` |
| Multi-metric evaluator | `benchmarks/wmt25/register.py` | `wmt25_multimetric` |
| Data prep | `scripts/prepare_wmt25.py` | `main`, `_build_prompt`, `_extract_ref` |

---

## Extension points

The variant is intentionally pluggable through the existing
registries. Common swaps:

| Knob | Default | Alternatives |
|---|---|---|
| `routing.qe_scorer` | `"taser-rf"` | Register `"cometkiwi-22"` / `"metricx-24"` as new `@qe_scorer.register(...)` functions; same `(backend, source, candidate, **kwargs) → float` signature. |
| `routing.lite_method` | `"mbr-chrf"` | Register `"mbr-comet"` for a stronger but COMET-cost utility, or fall back to `"majority"` for short-string tasks. |
| `routing.recombination` | `"wmt25-aggregate"` | Register `"wmt25-edit"` for a post-edit-style refinement (only edit, never rewrite); or `"synthesize"` for the minimal generic prompt. |
| `routing.update` | `"replace"` | `"accumulate"` to grow the population over loops and dramatically raise the QE cache hit rate (cheaper TASER, larger memory). |
| `routing.fitness` | `"qe"` | Keep `"confidence"` if you ever serve via vLLM with prompt_logprobs (e.g. for self-hosted open-weights MT models). |
| `routing.confidence_percentiles` | `[50.0]` | Multiple percentiles for N-tier routing (e.g. `[33.0, 66.0]` for 3 tiers cheap → mid → expensive). |
| `fitness_backend.reasoning_effort` | `"low"` | `"high"` for TASER-high ablations (per the TASER paper). |

---

## What this flow doesn't do (yet)

- **Reference-free benchmark evaluation.** The 16 non-ref pairs in
  WMT25 (en→de_DE, en→it_IT, etc.) work fine for inference and
  routing but the evaluator returns COMET/chrF = 0. Compare against
  `data/systems/Gemini-2.5-Pro.jsonl` outputs as a baseline if needed.
- **MQM/ESA error-span annotation.** Out of scope; we approximate
  with COMET-22 and TASER-RF.
- **Document segmentation.** Each parquet row is one document
  (whatever the organizers shipped). Long literary docs may hit
  `max_tokens=4096`; bump that or skip literary if you see truncation.
- **Multi-reference scoring.** WMT25 ships single `refA` per row;
  the few rows with `refB` are ignored (we always use `refA`).
- **Heterogeneous-architecture routing.** The default uses
  GPT-5 / GPT-5-mini (same family). NLLB / Tower / mixed-vendor
  routing is an obvious next step but adds tokenization complexity.
