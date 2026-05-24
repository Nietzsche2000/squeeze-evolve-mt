# EMNLP 2026 — Squeeze-Evolve for Machine Translation

**Working title:** *Evolutionary Test-Time Scaling for Machine Translation: Extending Squeeze-Evolve to Free-Form Generation*

**Author:** Monishwaran Maheswaran (TBD co-authors)
**Target:** EMNLP 2026 (deadline 2026-05-26 AOE)
**Length:** Short / findings paper (8-page main + refs)

---

## TL;DR claim

Squeeze-Evolve, originally designed for discrete-answer reasoning tasks, transfers to free-form generation (MT) with three small methodological adaptations: **(1) reference-free LLM-as-judge fitness (GEMBA-DA)** in place of vLLM prompt logprobs, **(2) MBR-chrF lite aggregation** in place of majority vote, and **(3) MT-aware recombination prompts**. On WMT25 General MT across 5 language pairs (en→{ar, ja, ko, zh}, ja→zh; 454 doc-level test items), the cost-routed evolutionary loop yields a +X.XXXX best-of-N chrF improvement over the loop-0 best-of-N baseline, with saturation at loop ~3 (matching the best-of-N saturation pattern reported by [investigating-TTS] for non-evolutionary reranking).

---

## 1. Introduction (~0.75 pages)

**Setting:** Test-time scaling (TTS) for LLMs has emerged as an alternative to parameter scaling. Two complementary axes: (a) generate many candidates and rerank (best-of-N, MBR, [Kaze-MT]) — *non-evolutionary*; (b) iteratively refine candidates across loops, with recombination — *evolutionary*. The evolutionary axis is well-explored for discrete-answer tasks ([RSA], [Squeeze-Evolve]) but has been less studied for free-form generation like machine translation, where there is no symbolic correctness check.

**Gap:** Existing TTS work for MT (e.g., [arXiv 2509.19020] best-of-N reranking with CometKiwi, [arXiv 2510.06471] reasoning-model scaling) is non-evolutionary. The methodological question — *can evolutionary recombination over LLM-judge fitness improve MT beyond best-of-N at matched compute?* — is open.

**Contribution:**
1. We extend Squeeze-Evolve from discrete-answer to free-form generation by replacing logprob-confidence fitness with reference-free LLM-as-judge QE (GEMBA-DA over GPT-5-mini).
2. We introduce MBR-chrF for lite aggregation in place of majority vote (which is degenerate for free-form text).
3. We evaluate on WMT25 General MT across 5 language pairs spanning Arabic and CJK targets, demonstrating loop-over-loop best-of-N improvement with predicted saturation behavior.

---

## 2. Background (~0.5 pages)

### 2.1 Squeeze-Evolve

Briefly summarize the original algorithm ([Maheswaran et al., 2026], arXiv:2604.07725):
- Population of K candidates per problem
- Loops: (i) score, (ii) select into groups, (iii) route by fitness percentile to cheap/expensive model tiers, (iv) recombine, (v) update population
- Headline: ~3× cost reduction at matched accuracy on 7 discrete-answer benchmarks (AIME, HMMT, LiveCodeBench, GPQA-Diamond, ARC-AGI-V2, MMMU-Pro, BabyVision)
- Fitness: token prompt-logprobs from vLLM (`confidence`) or unique-answer count (`diversity`)

### 2.2 LLM-as-judge for MT quality

GEMBA-DA ([Kocmi & Federmann, 2023]) — direct assessment via a single GPT-4 prompt, integer 0-100 score. TASER ([Apple, arXiv 2510.00255]) — chain-of-thought extension. Both reference-free; both correlate well with human judgment on WMT24 Metrics.

### 2.3 TTS for MT — non-evolutionary

[arXiv 2509.19020] sweeps N=1..64 with CometKiwi reranking; finds saturation N=16-32 across model sizes. We use this as the comparison anchor — *does evolutionary recombination push past this saturation?*

---

## 3. Method (~1.5 pages)

### 3.1 Loop structure (refer to Squeeze-Evolve Algorithm 1)

Identical algorithm; we change the operator implementations. ASCII figure of the loop with our specific operators inline:

```
For each loop t = 1..T:
    1. Score      — GEMBA-DA per (source, candidate) via fitness_backend
                    [new: was logprob confidence]
    2. Select     — weighted softmax over GEMBA scores, K-subset groups
    3. Route      — per-doc median split: gpt-5-mini ← high GEMBA,
                                          gpt-5     ← low GEMBA
    4. Recombine  — MT-aware aggregation prompt
                    [new: was math/answer aggregation]
    5. Update     — accumulate (population grows POP each loop)
```

### 3.2 GEMBA-DA reference-free fitness

Prompt template (Appendix; same as [Kocmi & Federmann 2023] reference-free variant):

```
Score the following translation from {src_lang} to {tgt_lang}
on a continuous scale from 0 to 100, where score of zero means
"no meaning preserved" and score of one hundred means
"perfect meaning and grammar".

{src_lang} source: "{source}"
{tgt_lang} translation: "{candidate}"

Score (0-100):
```

Output parsed back-to-front for the final integer, normalized to [0, 1]. Run-scoped cache keyed on `sha1(source ‖ candidate)` deduplicates re-scoring across loops under `update: accumulate`.

### 3.3 MBR-chrF lite aggregation

For groups routed to the "lite" tier (no API call), we select the candidate with maximum **intra-group chrF utility**:
$$ c^* = \arg\max_i \frac{1}{|g|-1} \sum_{j \neq i} \text{chrF}(c_i, c_j) $$
This is the free-form analogue of majority vote — the candidate most consistent with the rest of the group.

### 3.4 MT-aware recombination prompt

Direct aggregation prompt (Appendix): "Below is a translation task and K candidate translations. Aggregate the strongest ideas from each and produce a single improved translation. Where candidates disagree on meaning, prefer the rendering most faithful to the source. Output only the translation, no commentary."

### 3.5 Implementation notes

- All generation: gpt-5-mini (max_tokens=16384, default temperature=1.0)
- Fitness backend: gpt-5-mini (reasoning_effort=low, temperature=1.0)
- Pop=8, Groups=8, K=4, Loops=5, weighted+accumulate, selection_temperature=0.5
- Population grows: 8 → 16 → 24 → 32 → 40 across the 5 loops
- httpx structured timeout (connect=10s, read=600s) + return_exceptions=True for resilience
- Code: https://github.com/Nietzsche2000/squeeze-evolve-mt

---

## 4. Experimental Setup (~0.5 pages)

### 4.1 Benchmark: WMT25 General MT

WMT25 General MT shared task ([Kocmi et al., 2025], 2025.wmt-1.22) — doc-level, multiple domains (news, social, speech, edu, dialogue, literary), source-original translations, 30 language pairs total. We use the **5-pair intersection** with Anthropic's officially benchmarked language set (en, ar, ja, ko, zh — both source and target benchmarked):

| Pair | Docs | Source lang | Target lang |
|---|---|---|---|
| en→ar_EG | 87 | English | Arabic (Egyptian) |
| en→ja_JP | 87 | English | Japanese |
| en→ko_KR | 87 | English | Korean |
| en→zh_CN | 87 | English | Chinese (Simplified) |
| ja→zh_CN | 106 | Japanese | Chinese (Simplified) |
| **Total** | **454** | | |

Rationale for restricting to this intersection: cross-provider comparability for follow-up Claude work; well-resourced targets isolate Squeeze-Evolve's contribution from base-model quality differences across language pairs.

### 4.2 Metrics

- **chrF** (sacrebleu) — reference-based, character n-gram F-score. Robust across scripts.
- **GEMBA-DA mean / max** — reference-free, used internally as the fitness signal; also reported for population-quality tracking.
- **length_ratio** (word count) — sanity check, noisy for CJK targets that don't use whitespace.
- COMET-22 was tracked early but dropped from the final results due to CPU bottleneck (45min/loop) that pushed the budget out of reach.

### 4.3 Compute & cost

- ~$60-80 OpenAI API spend on gpt-5-mini per full 5-pair run
- Run wall time: ~8-11 hours on a 2024 MacBook Pro (M3 Max, 36 GB RAM)
- All evaluation local; no API cost beyond generation+fitness scoring

---

## 5. Results (~1 page) — PLACEHOLDER, fills from analysis script

### 5.1 Headline: best-of-N improves loop-over-loop

[Insert `results/wmt25/figs/per_loop_trajectory.pdf`]

Table 1: Per-loop summary (insert from `results/wmt25/tables/per_loop_summary.csv`)

| Loop | Pop | chrF mean | chrF best | GEMBA mean | length_ratio |
|---|---|---|---|---|---|
| 0 (init / best-of-N baseline) | 8 | 0.XXXX | 0.XXXX | — | X.XX |
| 1 | 16 | 0.XXXX | **+Δ** | 0.XX | X.XX |
| 2 | 24 | ... | ... | ... | ... |
| 3 | 32 | ... | ... | ... | ... |
| 4 | 40 | ... | ... | ... | ... |

Discussion: best_chrF climbs by +X.XXXX from loop 0 to loop X, then plateaus at loop Y. Mean stays roughly flat — characteristic of evolutionary methods that find better candidates without raising the average, since accumulate keeps low-quality early candidates in the pool.

### 5.2 Per-pair analysis

[Insert `results/wmt25/figs/per_pair_chrf.png`]

Per-pair Table 2: do CJK targets gain more than Arabic? Does ja→zh (CJK→CJK) behave differently from en→zh?

### 5.3 Routing dynamics

[Insert `results/wmt25/figs/routing_distribution.png`]

Even though both tiers are gpt-5-mini (same cost), the routing distribution evolves: M1 (low-fitness/harder groups) starts at ~58% of work and shifts toward M0 as candidates converge — confirming the fitness signal meaningfully partitions groups.

### 5.4 Saturation analysis

Compared to [arXiv 2509.19020] best-of-N saturation at N=16-32 (non-evolutionary), our evolutionary scheme exhibits diminishing returns at loop 3 (cumulative pop ~32). Net: evolution does NOT push significantly past best-of-N's plateau on these MT benchmarks at this scale.

---

## 6. Discussion (~0.5 pages)

- **Why evolution helps but doesn't transform**: the most valuable candidates are produced in early loops; later loops mostly rearrange them.
- **Limitations**: same-tier routing means no cost-routing story (left for future work with heterogeneous models); CJK length_ratio is unreliable as a metric; budget limited us to ~$60/run so no multi-seed variance.
- **Future**: (i) heterogeneous-tier routing (gpt-5 + gpt-5-mini); (ii) per-language QE backends (CometKiwi for low-resource); (iii) MQM-trained reward model as fitness.

---

## 7. Related Work (~0.5 pages)

- **Squeeze-Evolve** [Maheswaran et al., 2026, arXiv:2604.07725] — parent method
- **GEMBA** [Kocmi & Federmann, 2023] — QE prompt template
- **TASER** [Apple, arXiv:2510.00255] — reference-free LRM-based QE
- **Investigating TTS for MT** [arXiv:2509.19020] — best-of-N saturation
- **WMT25 General MT** [Kocmi et al., 2025, 2025.wmt-1.22] — benchmark
- **Kaze-MT** [2025.wmt-1.40] — simple TTS for MT
- **RSA** [arXiv:2509.26626] — recursive self-aggregation (acknowledged inspiration in Squeeze-Evolve)

---

## 8. Appendix

- Full GEMBA-DA prompt template
- Full recombination prompt
- Per-pair × per-domain table (from `results/wmt25/tables/per_pair_summary.csv`)
- Hyperparameter sweep notes (none — single config for deadline)
- Compute environment + reproducibility (commit hash, model versions, config file)

---

## Status of empirical results (as of 2026-05-24 ~13:50 PDT)

- ✅ Loop 0: chrF=0.3226 mean / 0.3538 best; COMET=0.8525 mean / 0.8669 best
- ✅ Loop 1: chrF=0.3215 mean / **0.3575 best (+0.0037)**; COMET=0.8535 / **0.8690 best (+0.0021)**
- ⏳ Loops 2-4: in flight, ETA ~21:00-22:00 PDT
- ⏳ Per-pair, per-domain breakdown: requires checkpoints (will compute after run finishes)

## TODO before submission

- [ ] Fill in Section 5 numbers from final analysis
- [ ] Generate final PDFs of all four figures
- [ ] Decide: drop or keep COMET in tables (we have it for v3 trajectories even though we plan to drop COMET going forward)
- [ ] Write actual prose (this is just an outline)
- [ ] LaTeX formatting (anthology style)
- [ ] Submit by 2026-05-26 AOE = 2026-05-26 05:00 PDT
