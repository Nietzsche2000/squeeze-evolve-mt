#!/usr/bin/env bash
# Run the WMT25 General MT benchmark with GPT-5-mini / GPT-5 + TASER routing.
#
# Requires:
#   OPENAI_API_KEY in environment, or in a local `.env` file (auto-sourced).
#   uv sync --dev --extra mt    # installs sacrebleu + unbabel-comet
#   python scripts/prepare_wmt25.py  # writes data/wmt25/test.parquet
#
# Overrides:
#   CONFIG=benchmarks/wmt25/configs/baseline.py  bash benchmarks/wmt25/run.sh
#   INPUT=data/wmt25/smoke.parquet               bash benchmarks/wmt25/run.sh
#   OUTPUT=results/wmt25/smoke.json              bash benchmarks/wmt25/run.sh
#   Extra args forwarded to squeeze-evolve-client:
#     bash benchmarks/wmt25/run.sh --n-problems 1

set -euo pipefail

# Auto-source .env if present (only sets vars that aren't already exported).
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is not set (neither in env nor in .env)." >&2
  exit 1
fi

CONFIG="${CONFIG:-benchmarks/wmt25/configs/example.py}"
INPUT="${INPUT:-data/wmt25/test.parquet}"
OUTPUT="${OUTPUT:-results/wmt25/example.json}"

if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: config $CONFIG not found." >&2
  exit 1
fi

if [[ ! -f "$INPUT" ]]; then
  echo "ERROR: $INPUT not found. Run: python scripts/prepare_wmt25.py" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"

# Use `uv run` if available so the project's venv is picked up; otherwise
# fall back to assuming squeeze-evolve-client is on PATH.
if command -v uv >/dev/null 2>&1; then
  RUN=(uv run squeeze-evolve-client)
else
  RUN=(squeeze-evolve-client)
fi

"${RUN[@]}" \
  --config "$CONFIG" \
  --input "$INPUT" \
  --output "$OUTPUT" \
  "$@"
