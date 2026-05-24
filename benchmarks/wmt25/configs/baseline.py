"""WMT25 baseline config — uniform selection, replace update, temperature 1.0.

Companion ablation to `example.py`. Both run TASER QE fitness through
the gpt-5 fitness_backend and both cost-route gpt-5-mini / gpt-5 by
fitness percentile; this config differs ONLY in:

  - selection: uniform random K-subsets (no fitness bias on group composition)
  - update: replace (population reset each loop, history is discarded)
  - selection_temperature: 1.0 (default; would be ~uniform with TASER's [0,1] range anyway)

Use this to test whether the fitness-weighted-selection +
accumulate-update configuration (in `example.py`) actually wins over
random selection + per-loop reset at matched cost and seed.

Run it:
    export OPENAI_API_KEY=sk-...
    CONFIG=benchmarks/wmt25/configs/baseline.py \\
    INPUT=data/wmt25/test.parquet \\
    OUTPUT=results/wmt25/baseline.json \\
    bash benchmarks/wmt25/run.sh
"""

from __future__ import annotations

import os

from squeeze_evolve.core.config import (
    ModelConfig,
    RoutingConfig,
    RunConfig,
)


def _openai(model: str, *, max_tokens: int, temperature: float, top_p: float,
            max_concurrency: int, reasoning_effort: str | None = None) -> ModelConfig:
    return ModelConfig(
        name=model,
        base_url="https://api.openai.com/v1",
        api_key=os.environ["OPENAI_API_KEY"],
        endpoint="chat",
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        max_concurrency=max_concurrency,
        reasoning_effort=reasoning_effort,
    )


config = RunConfig(
    run_name="wmt25_gpt5_taser_baseline",
    routing=RoutingConfig(
        k=4,
        population=16,
        groups=16,
        loops=5,
        confidence_percentiles=[50.0],
        fitness="qe",
        qe_scorer="gemba-da",
        # --- ablation knobs (these are the ONLY differences vs example.py) ---
        selection="uniform",            # vs "weighted"
        update="replace",               # vs "accumulate"
        selection_temperature=1.0,      # vs 0.5
        # ---------------------------------------------------------------------
        lite_fraction=0.0,
        lite_method="mbr-chrf",
        recombination="wmt25-aggregate",
        evaluation="wmt25-multimetric",
        task="wmt25",
        generation_batch_size=8,
        strip_think=True,
        seed=1234,
    ),
    models=[
        # All-mini setup matching example.py — both tiers gpt-5-mini.
        _openai("gpt-5-mini", max_tokens=16384, temperature=1.0, top_p=1.0, max_concurrency=16),
        _openai("gpt-5-mini", max_tokens=16384, temperature=1.0, top_p=1.0, max_concurrency=16),
    ],
    fitness_backend=_openai(
        "gpt-5-mini",
        max_tokens=4096, temperature=1.0, top_p=1.0,
        max_concurrency=16, reasoning_effort="low",
    ),
    checkpoint_dir="./artifacts/wmt25/baseline/checkpoints",
    metrics_path="./artifacts/wmt25/baseline/metrics.json",
)
