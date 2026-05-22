"""WMT25 General MT example config — GPT-5-mini / GPT-5 with TASER routing.

Reads OPENAI_API_KEY from the environment so secrets never live on disk.
Export it before invoking the CLI:

    export OPENAI_API_KEY=sk-...
    squeeze-evolve-client \\
      --config benchmarks/wmt25/configs/example.py \\
      --input data/wmt25/test.parquet \\
      --output results/wmt25/example.json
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
    run_name="wmt25_gpt5_taser_weighted_accumulate",
    routing=RoutingConfig(
        k=4,
        population=16,
        groups=16,
        loops=5,
        confidence_percentiles=[50.0],  # 2 models -> 1 threshold
        fitness="qe",                   # routes via the QE backend, not vLLM logprobs
        qe_scorer="taser-rf",           # registered in benchmarks/wmt25/register.py
        # Fitness-weighted group composition + history retention.
        # TASER scores live in [0, 1]; default temperature=1.0 makes the
        # softmax nearly uniform, so we sharpen to 0.5 (high-TASER candidates
        # appear ~3x more often than low-TASER in groups).
        # `accumulate` keeps the best candidates from every loop in the
        # selection pool — recombination can mix old high-fitness candidates
        # with new ones rather than throwing them away each loop.
        selection="weighted",
        selection_temperature=0.5,
        update="accumulate",
        lite_fraction=0.0,
        lite_method="mbr-chrf",         # registered in benchmarks/wmt25/register.py
        recombination="wmt25-aggregate",
        evaluation="wmt25-multimetric",
        task="wmt25",
        generation_batch_size=8,
        strip_think=True,
        seed=1234,
    ),
    models=[
        # model_0 — cheap tier, handles consensus / easy groups in loops > 0
        _openai("gpt-5-mini", max_tokens=4096, temperature=0.7, top_p=0.9, max_concurrency=16),
        # model_1 — expensive tier, runs loop 0 + hardest groups in loops > 0
        _openai("gpt-5", max_tokens=4096, temperature=0.7, top_p=0.9, max_concurrency=8),
    ],
    fitness_backend=_openai(
        # TASER scoring model — strongest LRM, deterministic, with low reasoning effort.
        # Raise to "high" for ablations against TASER-high in the paper.
        "gpt-5",
        max_tokens=1024,
        temperature=0.0,
        top_p=1.0,
        max_concurrency=16,
        reasoning_effort="low",
    ),
    checkpoint_dir="./artifacts/wmt25/production/checkpoints",
    metrics_path="./artifacts/wmt25/production/metrics.json",
)
