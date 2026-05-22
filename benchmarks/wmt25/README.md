# WMT25 General MT — Squeeze-Evolve variant

Document-level machine translation with cost-routed evolutionary
inference. Routes each candidate translation through a reference-free
QE signal (**TASER** over GPT-5) and uses fitness percentiles to send
hard groups to **GPT-5** while consensus groups go to **GPT-5-mini** or
fall through to **MBR-chrF** intra-group selection.

> See [`FLOW.md`](FLOW.md) for a stage-by-stage walkthrough of how a
> single WMT25 document moves through the loop (scoring → routing →
> recombination → eval) with code-line references.

## Setup

1. **Install the MT extra:**
   ```bash
   uv sync --dev --extra mt    # installs sacrebleu + unbabel-comet
   ```

2. **Set the OpenAI key in your shell (never commit it):**
   ```bash
   export OPENAI_API_KEY=sk-...
   ```

3. **Download the source data:**
   ```bash
   mkdir -p data/wmt25/raw
   curl -L https://github.com/wmt-conference/wmt25-general-mt/raw/refs/heads/main/data/wmt25-genmt.jsonl \
        -o data/wmt25/raw/wmt25-genmt.jsonl
   ```

4. **Prepare the parquet (filters to pairs with public references):**
   ```bash
   # Full ref-set: 1,662 rows across 15 language pairs
   python scripts/prepare_wmt25.py

   # Smoke test: 5 en→cs_CZ docs
   python scripts/prepare_wmt25.py --lang-pairs en-cs_CZ --n-docs 5 \
       --out data/wmt25/smoke.parquet
   ```

   **Pairs with references in the public release (15 total):**
   `cs→de_DE` (256), `cs→uk_UA` (230), `en→ar_EG`, `en→bho_IN`,
   `en→cs_CZ` (113), `en→et_EE`, `en→is_IS`, `en→ja_JP`, `en→ko_KR`,
   `en→mas_KE`, `en→ru_RU`, `en→sr_Cyrl_RS`, `en→uk_UA`, `en→zh_CN`,
   `ja→zh_CN` (106) — most en→X pairs have 87 rows each.

   **Pairs deliberately excluded** (no public refs in `wmt25-genmt.jsonl`):
   `en→de_DE`, `en→it_IT`, `en→bn_BD`, `en→el_GR`, `en→fa_IR`, `en→hi_IN`,
   `en→id_ID`, `en→kn_IN`, `en→lt_LT`, `en→mr_IN`, `en→ro_RO`,
   `en→sr_Latn_RS`, `en→sv_SE`, `en→th_TH`, `en→tr_TR`, `en→vi_VN`.
   These would need either human MQM/ESA annotation or reference-free
   evaluation only — out of scope for this benchmark.

## Configurations

Two configs ship side-by-side; both share TASER QE fitness, the
gpt-5 / gpt-5-mini tier pair, MBR-chrF lite aggregation, the wmt25
recombination prompt, population=16, loops=5. They differ only in how
groups are formed and whether old candidates persist:

| File | `selection` | `update` | `selection_temperature` | Purpose |
|---|---|---|---|---|
| `configs/example.py` (default) | `weighted` | `accumulate` | `0.5` | **Production.** Fitness-biased group composition (high-TASER candidates appear ~3× more often), best candidates retained across loops, population grows 16→80 over 5 loops. |
| `configs/baseline.py` | `uniform` | `replace` | `1.0` | **Ablation baseline.** Random group composition, population reset each loop. Isolates whether the production config's fitness-weighting + history-retention actually wins. |

## Run

```bash
# Full benchmark, production config
bash benchmarks/wmt25/run.sh

# Smoke test (3 short news docs)
INPUT=data/wmt25/smoke.parquet OUTPUT=results/wmt25/smoke.json \
  bash benchmarks/wmt25/run.sh --n-problems 1

# Baseline ablation (same data, uniform+replace)
CONFIG=benchmarks/wmt25/configs/baseline.py \
INPUT=data/wmt25/smoke.parquet OUTPUT=results/wmt25/base_smoke.json \
  bash benchmarks/wmt25/run.sh --n-problems 1
```

Production artifacts land in `artifacts/wmt25/production/`; baseline
artifacts in `artifacts/wmt25/baseline/`. The directory split prevents
the two configs from overwriting each other's checkpoints / metrics.

## What "qe" fitness does

When `routing.fitness == "qe"`, the orchestrator bypasses the vLLM
prompt-logprob scoring path entirely. For each `(problem, candidate)`
pair it calls the configured `fitness_backend` model with the
registered `qe_scorer` prompt (here, `taser-rf` — a reference-free
TASER approximation). The returned 0-1 score becomes the per-candidate
confidence that drives group fitness and routing.

A run-scoped cache deduplicates calls so candidates that persist across
loops are only scored once.

## Costs (rough, at `population=16, loops=5`)

Estimated against rumored GPT-5 pricing ($1.25/$10 per M for `gpt-5`,
$0.25/$2 for `gpt-5-mini`):

| Slice | Cost (no TASER cache) |
|---|---|
| Smoke (1 small news doc) | < $5 |
| Single language pair (`en→cs_CZ`, 113 docs) | **~$114** |
| Full benchmark (1,662 docs, 15 pairs) | **~$1,479** |
| Full benchmark, skip literary domain (1,636 docs) | ~$1,275 |

Where the money goes (full benchmark, no cache):

- **TASER QE scoring** (gpt-5, low reasoning): ~48% of cost. Dominant line item.
- **Loops 1–4 recombination** (50% gpt-5, 50% gpt-5-mini): ~40%.
- **Loop-0 initialization** (gpt-5 only): ~12%.

Cost scales roughly linearly with `population`: dropping to `population=8`
halves the cost (~$740). The TASER cache can save another 15-25%
of total cost if you use `update: accumulate` (candidates carry over
across loops → higher cache hit rate).

COMET evaluation adds $0 (local model, downloaded on first eval).

## Reference

- Squeeze-Evolve paper: https://arxiv.org/abs/2604.07725
- WMT25 General MT task: https://aclanthology.org/2025.wmt-1.22/
- TASER (Apple, reference-free MT QE): https://arxiv.org/abs/2510.00255
