#!/usr/bin/env python3
"""Convert WMT25 General MT JSONL into a Squeeze-Evolve parquet input.

Reads the official ``wmt25-genmt.jsonl`` from
https://github.com/wmt-conference/wmt25-general-mt and emits a parquet
with the schema the orchestrator expects:

  - ``prompt``:        organizer-provided ``prompt_instruction`` + the
                       source text. Faithful to the shared-task setup.
  - ``reward_model``:  {"ground_truth": <refA.ref>}
  - ``options``:       {"source_raw": <src_text>, "src_lang": ...,
                        "tgt_lang": ..., "src_lang_name": ...,
                        "tgt_lang_name": ..., "domain": ...,
                        "doc_id": ..., "prompt_instruction": ...,
                        "video": ..., "screenshot": ...}.
                       Forwarded to the evaluator so COMET scores
                       against the raw source.

Usage:
    # Download the dataset first (one-time):
    mkdir -p data/wmt25/raw
    curl -L https://github.com/wmt-conference/wmt25-general-mt/raw/refs/heads/main/data/wmt25-genmt.jsonl \\
        -o data/wmt25/raw/wmt25-genmt.jsonl

    # All pairs with references (1,662 rows):
    python scripts/prepare_wmt25.py

    # Single language pair, smoke set:
    python scripts/prepare_wmt25.py --lang-pairs en-de_DE --n-docs 5

    # Multiple pairs, skip speech domain (long, ASR-noisy):
    python scripts/prepare_wmt25.py --lang-pairs en-de_DE,cs-de_DE --skip-domains speech

Filters cascade: rows must (a) have a reference, (b) match the lang-pair
filter if given, (c) not be in --skip-domains.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


_LANG_NAMES = {
    "ar": "Arabic",
    "bho": "Bhojpuri",
    "bn": "Bengali",
    "cs": "Czech",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fr": "French",
    "hi": "Hindi",
    "id": "Indonesian",
    "is": "Icelandic",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "lt": "Lithuanian",
    "mas": "Maasai",
    "mr": "Marathi",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sr": "Serbian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def _lang_name(code: str) -> str:
    """Map a (possibly locale-tagged) code like 'de_DE' or 'sr_Cyrl_RS' to a name."""
    if not code:
        return ""
    base = code.split("_", 1)[0].lower()
    return _LANG_NAMES.get(base, code)


def _extract_ref(refs: Any) -> str | None:
    """Pull the first available reference text from a row's refs dict."""
    if not isinstance(refs, dict) or not refs:
        return None
    for key in ("refA", "refB"):
        entry = refs.get(key)
        if isinstance(entry, dict):
            text = entry.get("ref")
            if isinstance(text, str) and text.strip():
                return text
        elif isinstance(entry, str) and entry.strip():
            return entry
    # Fallback: any entry that exposes a "ref" key
    for entry in refs.values():
        if isinstance(entry, dict):
            text = entry.get("ref")
            if isinstance(text, str) and text.strip():
                return text
        elif isinstance(entry, str) and entry.strip():
            return entry
    return None


def _build_prompt(src_text: str, prompt_instruction: str | None,
                  src_lang: str, tgt_lang: str) -> str:
    """Concatenate the organizer's instruction with the source text.

    If no organizer instruction is present, fall back to a minimal
    "Translate from X to Y" template.
    """
    if prompt_instruction and prompt_instruction.strip():
        instruction = prompt_instruction.strip()
    else:
        instruction = (
            f"Translate the following {_lang_name(src_lang)} text into "
            f"{_lang_name(tgt_lang)}. Produce only the translation."
        )
    return f"{instruction}\n\n{src_text.strip()}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare WMT25 General MT parquet from the official JSONL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-jsonl",
        default="data/wmt25/raw/wmt25-genmt.jsonl",
        help="Path to the downloaded wmt25-genmt.jsonl",
    )
    parser.add_argument(
        "--out", default="data/wmt25/test.parquet",
        help="Output parquet path",
    )
    parser.add_argument(
        "--lang-pairs", default=None,
        help="Comma-separated pairs like 'en-de_DE,cs-de_DE'. "
             "Empty / unset = all pairs with references.",
    )
    parser.add_argument(
        "--skip-domains", default=None,
        help="Comma-separated domains to drop, e.g. 'speech' "
             "(speech rows are ASR transcripts, often long + noisy).",
    )
    parser.add_argument(
        "--n-docs", type=int, default=None,
        help="Limit number of docs per language pair (smoke test).",
    )
    args = parser.parse_args()

    in_path = Path(args.input_jsonl)
    if not in_path.is_file():
        raise SystemExit(
            f"Input not found: {in_path}\n"
            "Download with:\n"
            "  mkdir -p data/wmt25/raw\n"
            "  curl -L https://github.com/wmt-conference/wmt25-general-mt/"
            "raw/refs/heads/main/data/wmt25-genmt.jsonl -o data/wmt25/raw/wmt25-genmt.jsonl"
        )

    pair_filter: set[str] | None = None
    if args.lang_pairs:
        pair_filter = {p.strip() for p in args.lang_pairs.split(",") if p.strip()}

    skip_domains: set[str] = set()
    if args.skip_domains:
        skip_domains = {d.strip().lower() for d in args.skip_domains.split(",") if d.strip()}

    out_rows: list[dict] = []
    per_pair_kept: Counter = Counter()
    dropped_no_ref = 0
    dropped_lang_filter = 0
    dropped_domain_filter = 0

    print(f"Reading {in_path}...")
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)

            src_lang = row.get("src_lang", "")
            tgt_lang = row.get("tgt_lang", "")
            pair_key = f"{src_lang}-{tgt_lang}"
            if pair_filter is not None and pair_key not in pair_filter:
                dropped_lang_filter += 1
                continue

            domain = (row.get("domain") or "").lower()
            if domain in skip_domains:
                dropped_domain_filter += 1
                continue

            src_text = row.get("src_text") or ""
            reference = _extract_ref(row.get("refs"))
            if not src_text.strip() or not reference:
                dropped_no_ref += 1
                continue

            if args.n_docs is not None and per_pair_kept[pair_key] >= args.n_docs:
                continue

            prompt_instruction = row.get("prompt_instruction") or ""
            prompt = _build_prompt(src_text, prompt_instruction, src_lang, tgt_lang)

            out_rows.append({
                "prompt": prompt,
                "reward_model": {"ground_truth": reference},
                "options": {
                    "source_raw": src_text,
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                    "src_lang_name": _lang_name(src_lang),
                    "tgt_lang_name": _lang_name(tgt_lang),
                    "domain": row.get("domain"),
                    "doc_id": row.get("doc_id"),
                    "prompt_instruction": prompt_instruction,
                    "video": row.get("video"),
                    "screenshot": row.get("screenshot"),
                },
            })
            per_pair_kept[pair_key] += 1

    if not out_rows:
        raise SystemExit(
            f"No rows survived filtering "
            f"(dropped_no_ref={dropped_no_ref}, "
            f"dropped_lang_filter={dropped_lang_filter}, "
            f"dropped_domain_filter={dropped_domain_filter})."
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out_rows)
    df.to_parquet(out_path, index=False)

    print()
    print(f"Wrote {len(df):,} rows to {out_path}")
    print(f"  dropped (no reference):    {dropped_no_ref:,}")
    if pair_filter:
        print(f"  dropped (lang-pair filter): {dropped_lang_filter:,}")
    if skip_domains:
        print(f"  dropped (domain filter):    {dropped_domain_filter:,}")
    print()
    print("Rows per language pair:")
    for pair, n in sorted(per_pair_kept.items()):
        print(f"  {pair}: {n:,}")


if __name__ == "__main__":
    main()
