#!/usr/bin/env python3
"""Analysis + plotting for a Squeeze-Evolve WMT25 run.

Reads:
  - artifacts/wmt25/production/metrics.json   (per-loop aggregate metrics)
  - artifacts/wmt25/production/checkpoints/*  (per-loop full state per doc)

Emits:
  - results/wmt25/figs/per_loop_trajectory.png        chrF & GEMBA trajectories
  - results/wmt25/figs/per_loop_trajectory.pdf        same, vector
  - results/wmt25/figs/routing_distribution.png       M0/M1/Lite per loop (stacked bars)
  - results/wmt25/figs/gemba_distribution.png         GEMBA score density per loop
  - results/wmt25/figs/per_pair_chrf.png              per-pair chrF trajectory
  - results/wmt25/tables/per_loop_summary.csv         loop × metrics table
  - results/wmt25/tables/per_pair_summary.csv         (pair × loop) × metrics
  - results/wmt25/tables/best_of_n_vs_evolved.md      headline comparison

Run:
    uv run python scripts/analyze_wmt25.py
    uv run python scripts/analyze_wmt25.py --run-id <id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Headless matplotlib so this works without a display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Schema helpers — current run uses comet22; future runs use chrf+gemba only
# ---------------------------------------------------------------------------

def detect_metric_keys(rows: list[dict]) -> dict[str, str]:
    """Detect which quality metric keys this run actually has."""
    if not rows:
        return {}
    sample = rows[0]
    keys: dict[str, str] = {}
    if "eval_comet22" in sample:
        keys["primary_mean"] = "eval_comet22"
        keys["primary_best"] = "eval_best_comet22"
        keys["primary_label"] = "COMET-22"
    elif "eval_chrf" in sample:
        keys["primary_mean"] = "eval_chrf"
        keys["primary_best"] = "eval_best_chrf"
        keys["primary_label"] = "chrF"
    keys["chrf_mean"] = "eval_chrf"
    keys["chrf_best"] = "eval_best_chrf"
    keys["gemba_mean"] = "eval_gemba" if "eval_gemba" in sample else "mean_confidence"
    keys["gemba_best"] = "eval_best_gemba" if "eval_best_gemba" in sample else "max_confidence"
    return keys


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_metrics(metrics_path: Path, run_id: str | None) -> tuple[str, list[dict]]:
    with open(metrics_path) as f:
        data = json.load(f)
    if run_id is None:
        run_id = data[-1]["run_id"]
    rows = [d for d in data if d["run_id"] == run_id]
    rows.sort(key=lambda r: r["loop"])
    return run_id, rows


def load_checkpoints(ckpt_dir: Path, run_id: str | None = None,
                     run_name: str | None = None) -> dict[int, dict]:
    """Map loop_idx → checkpoint payload (problems + metrics).

    NOTE on a framework quirk: ``save_checkpoint`` keys files by
    ``cfg.run_name`` (NOT the uuid-suffixed ``run_id``), so different
    runs sharing the same ``run_name`` will overwrite each other's
    checkpoints. This means after a partial/crashed earlier run, the
    checkpoints directory can contain a mix of files from different
    runs at different loops.

    We work around this by globbing all ``*_loop*.json`` files and
    keeping the most recently-modified one per loop_idx. For a still-
    in-flight run that's only completed loop 0, you'll get one valid
    checkpoint (loop 0) plus possibly stale ones from earlier runs.
    Callers should compare ``len(loaded)`` to the metrics row count
    and warn the user if they disagree.
    """
    out: dict[int, dict] = {}
    out_mtime: dict[int, float] = {}
    if not ckpt_dir.is_dir():
        return out
    # Allow run_name-keyed filter or, if not provided, glob everything.
    pattern = f"{run_name}_loop*.json" if run_name else "*_loop*.json"
    for f in sorted(ckpt_dir.glob(pattern)):
        try:
            loop_idx = int(f.stem.split("_loop")[-1])
            mt = f.stat().st_mtime
            # Keep the newest checkpoint per loop_idx
            if loop_idx in out_mtime and out_mtime[loop_idx] >= mt:
                continue
            with open(f) as fp:
                out[loop_idx] = json.load(fp)
                out_mtime[loop_idx] = mt
        except Exception as exc:  # noqa: BLE001
            print(f"  warning: skipped checkpoint {f.name}: {exc}", file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# Per-loop trajectory table
# ---------------------------------------------------------------------------

def build_per_loop_table(rows: list[dict], keys: dict[str, str]) -> pd.DataFrame:
    """One row per loop with the metrics we care about."""
    def get(r: dict, k: str, default: float = 0.0) -> float:
        v = r.get(k, default)
        return float(v) if v is not None else default

    table = []
    for r in rows:
        loop = r["loop"]
        table.append({
            "loop": loop,
            "pop_scored": r.get("num_candidates_scored", 0),
            "M0_count": r.get("model_0_count", 0),
            "M1_count": r.get("model_1_count", 0),
            "lite_count": r.get("lite_count", 0),
            "chrF_mean": get(r, keys.get("chrf_mean", "eval_chrf")),
            "chrF_best": get(r, keys.get("chrf_best", "eval_best_chrf")),
            "COMET_mean": get(r, "eval_comet22"),
            "COMET_best": get(r, "eval_best_comet22"),
            "GEMBA_mean": get(r, keys.get("gemba_mean", "mean_confidence")),
            "GEMBA_max":  get(r, keys.get("gemba_best", "max_confidence")),
            "GEMBA_std":  get(r, "std_confidence"),
            "length_ratio": get(r, "eval_length_ratio"),
            "time_total_s": get(r, "time_total_s"),
            "time_scoring_s": get(r, "time_scoring_s"),
            "time_generation_s": get(r, "time_generation_s"),
        })
    return pd.DataFrame(table)


# ---------------------------------------------------------------------------
# Per-pair breakdown from checkpoints
# ---------------------------------------------------------------------------

def build_per_pair_table(checkpoints: dict[int, dict]) -> pd.DataFrame:
    """(loop × pair) → mean GEMBA, mean chrF, etc.

    Uses checkpoint per-doc state. chrF is re-computed from candidates +
    references; GEMBA comes from the stored candidate_confidences.
    """
    try:
        from sacrebleu import sentence_chrf
    except ImportError:
        sentence_chrf = None

    out_rows: list[dict] = []
    for loop_idx, ck in sorted(checkpoints.items()):
        problems = ck.get("problems", [])
        for p in problems:
            opts = (p.get("options") or {}) or {}
            pair = f"{opts.get('src_lang','?')}-{opts.get('tgt_lang','?')}"
            cands = p.get("candidates") or []
            gt = p.get("gt") or ""
            rd = (p.get("routing_details") or {}) or {}
            confs = (rd.get("candidate_confidences") or {}) or {}
            # confs is dict[str(idx)] -> score (json)
            confs_f = {int(k): float(v) for k, v in confs.items()}

            chrf_per: list[float] = []
            if sentence_chrf is not None and gt:
                for c in cands:
                    try:
                        chrf_per.append(sentence_chrf(c or "", [gt]).score / 100.0)
                    except Exception:
                        chrf_per.append(0.0)

            gemba_per = [confs_f.get(i, 0.0) for i in range(len(cands))]

            out_rows.append({
                "loop": loop_idx,
                "pair": pair,
                "domain": opts.get("domain"),
                "doc_id": opts.get("doc_id"),
                "pop_size": len(cands),
                "chrF_mean": float(np.mean(chrf_per)) if chrf_per else 0.0,
                "chrF_best": float(np.max(chrf_per)) if chrf_per else 0.0,
                "GEMBA_mean": float(np.mean(gemba_per)) if gemba_per else 0.0,
                "GEMBA_best": float(np.max(gemba_per)) if gemba_per else 0.0,
            })
    return pd.DataFrame(out_rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_per_loop_trajectory(df: pd.DataFrame, keys: dict[str, str],
                              out_png: Path, out_pdf: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: chrF (and COMET if present)
    ax1.plot(df["loop"], df["chrF_mean"], "o-", label="chrF mean")
    ax1.plot(df["loop"], df["chrF_best"], "s--", label="chrF best-of-N", color="tab:blue", alpha=0.6)
    if (df["COMET_mean"] > 0).any():
        ax1b = ax1.twinx()
        ax1b.plot(df["loop"], df["COMET_mean"], "o-", color="tab:red", label="COMET mean")
        ax1b.plot(df["loop"], df["COMET_best"], "s--", color="tab:red", alpha=0.6, label="COMET best")
        ax1b.set_ylabel("COMET-22", color="tab:red")
        ax1b.tick_params(axis="y", labelcolor="tab:red")
        ax1b.legend(loc="lower right")
    ax1.set_xlabel("Loop")
    ax1.set_ylabel("chrF (0-1)", color="tab:blue")
    ax1.set_title("Reference-based quality vs loop")
    ax1.legend(loc="lower left")
    ax1.grid(True, alpha=0.3)

    # Right: GEMBA (the fitness signal)
    ax2.plot(df["loop"], df["GEMBA_mean"], "o-", color="tab:green", label="GEMBA mean")
    ax2.plot(df["loop"], df["GEMBA_max"], "s--", color="tab:green", alpha=0.6, label="GEMBA max")
    ax2.fill_between(df["loop"],
                     df["GEMBA_mean"] - df["GEMBA_std"],
                     df["GEMBA_mean"] + df["GEMBA_std"],
                     color="tab:green", alpha=0.15, label="±1 std")
    ax2.set_xlabel("Loop")
    ax2.set_ylabel("GEMBA-DA score (0-1)")
    ax2.set_title("Reference-free fitness signal vs loop")
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"  saved {out_png}")
    print(f"  saved {out_pdf}")


def plot_routing(df: pd.DataFrame, out_png: Path) -> None:
    """Stacked bars showing M0 / M1 / Lite split per loop (loops > 0)."""
    sub = df[df.loop > 0].copy()
    if sub.empty:
        return
    loops = sub.loop.values
    m0 = sub.M0_count.values
    m1 = sub.M1_count.values
    lite = sub.lite_count.values

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(loops, m0, label="M0 (cheap)", color="tab:green")
    ax.bar(loops, m1, bottom=m0, label="M1 (expensive)", color="tab:red")
    ax.bar(loops, lite, bottom=m0 + m1, label="Lite (MBR-chrF)", color="tab:gray")
    ax.set_xlabel("Loop")
    ax.set_ylabel("Groups routed")
    ax.set_title("Cost-routing distribution per loop")
    ax.legend()
    ax.set_xticks(loops)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved {out_png}")


def plot_per_pair_chrf(pair_df: pd.DataFrame, out_png: Path) -> None:
    if pair_df.empty:
        return
    # Aggregate per (pair, loop) — average chrF across the docs in that pair
    agg = pair_df.groupby(["pair", "loop"], as_index=False).agg(
        chrF_mean=("chrF_mean", "mean"),
        chrF_best=("chrF_best", "mean"),
        GEMBA_mean=("GEMBA_mean", "mean"),
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for pair, sub in agg.groupby("pair"):
        ax.plot(sub.loop, sub.chrF_best, "o-", label=pair)
    ax.set_xlabel("Loop")
    ax.set_ylabel("chrF best-of-N (per pair, averaged over docs)")
    ax.set_title("Per-pair best-of-N chrF trajectory")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved {out_png}")


# ---------------------------------------------------------------------------
# Headline best-of-N vs evolved comparison
# ---------------------------------------------------------------------------

def write_headline_table(loop_df: pd.DataFrame, out_md: Path) -> None:
    """Loop 0 = best-of-N=POP baseline (no recombination). Last loop = evolved.

    Delta = the contribution of evolutionary recombination on top of
    initial sampling.
    """
    if len(loop_df) < 2:
        return
    l0 = loop_df.iloc[0]
    ln = loop_df.iloc[-1]
    lines = [
        "# Best-of-N baseline vs Evolved population",
        "",
        f"Loop 0 = best-of-N=POP (no recombination) — `{int(l0.pop_scored if l0.pop_scored else 0)}` candidates per doc",
        f"Loop {int(ln.loop)} = after {int(ln.loop)} evolutionary recombination loops — accumulated `{int(ln.pop_scored or 0)}` candidates per doc",
        "",
        "| Metric | Loop 0 (best-of-N baseline) | Loop final (evolved) | Δ |",
        "|---|---:|---:|---:|",
    ]
    for metric, fmt in [
        ("chrF_mean",  "{:.4f}"),
        ("chrF_best",  "{:.4f}"),
        ("COMET_mean", "{:.4f}"),
        ("COMET_best", "{:.4f}"),
        ("GEMBA_mean", "{:.4f}"),
        ("GEMBA_max",  "{:.4f}"),
        ("length_ratio", "{:.3f}"),
    ]:
        v0 = float(l0[metric]); vn = float(ln[metric])
        # Skip metrics that are all-zero (e.g. COMET if we dropped it)
        if v0 == 0 and vn == 0:
            continue
        delta = vn - v0
        sign = "+" if delta >= 0 else ""
        lines.append(f"| `{metric}` | {fmt.format(v0)} | {fmt.format(vn)} | {sign}{delta:.4f} |")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved {out_md}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="artifacts/wmt25/production/metrics.json")
    ap.add_argument("--checkpoints", default="artifacts/wmt25/production/checkpoints")
    ap.add_argument("--run-id", default=None, help="If unset, uses the latest run_id in metrics.json")
    ap.add_argument("--out-dir", default="results/wmt25")
    args = ap.parse_args()

    metrics_path = Path(args.metrics)
    if not metrics_path.is_file():
        raise SystemExit(f"Missing metrics file: {metrics_path}")

    run_id, rows = load_metrics(metrics_path, args.run_id)
    print(f"Analyzing run: {run_id}")
    print(f"Loops in metrics: {len(rows)}")
    if not rows:
        raise SystemExit("No metrics rows for this run_id")
    keys = detect_metric_keys(rows)
    print(f"Detected primary metric: {keys.get('primary_label', 'chrF')}")

    out_dir = Path(args.out_dir)
    figs_dir = out_dir / "figs"
    tables_dir = out_dir / "tables"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Per-loop summary
    loop_df = build_per_loop_table(rows, keys)
    loop_df.to_csv(tables_dir / "per_loop_summary.csv", index=False)
    print(f"  saved {tables_dir / 'per_loop_summary.csv'}")
    print()
    print(loop_df.to_string(index=False))
    print()

    # Plots
    plot_per_loop_trajectory(loop_df, keys,
                             figs_dir / "per_loop_trajectory.png",
                             figs_dir / "per_loop_trajectory.pdf")
    plot_routing(loop_df, figs_dir / "routing_distribution.png")

    # Per-pair (requires checkpoints)
    print()
    print("Loading checkpoints for per-pair breakdown...")
    ckpts = load_checkpoints(Path(args.checkpoints), run_id)
    print(f"  found {len(ckpts)} checkpoint(s)")
    if ckpts:
        pair_df = build_per_pair_table(ckpts)
        pair_df.to_csv(tables_dir / "per_pair_summary.csv", index=False)
        print(f"  saved {tables_dir / 'per_pair_summary.csv'} ({len(pair_df):,} rows)")
        plot_per_pair_chrf(pair_df, figs_dir / "per_pair_chrf.png")

    # Headline comparison
    write_headline_table(loop_df, tables_dir / "best_of_n_vs_evolved.md")

    print()
    print(f"All outputs in: {out_dir}")


if __name__ == "__main__":
    main()
