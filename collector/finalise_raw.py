"""Finalise a raw VOA file: move out non-Khmer and wire articles, cap the count.

Uses the scraper's Khmer-only check (the "VOA Khmer in English" section, or
less than 50% Khmer characters) and its wire check (AP/AFP/Reuters story,
credit line, or agency cited as a source). Articles that fail either are
moved to the --removed file. If more than --keep articles remain, --keep of them are picked
at random with --seed and the rest are moved too. Kept articles stay in their
original order. Nothing is deleted: moved lines are appended to --removed.

Example (run from the repository root):

    python collector/finalise_raw.py data/raw/voa_khmer/voa_khmer_v1.jsonl \\
        --removed ../khmerannotate_archive/data/raw/voa_khmer/voa_khmer_removed.jsonl \\
        --keep 500 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voa_khmer_scraper as voa  # noqa: E402


def split_lines(lines: list[str], keep: int | None, seed: int) -> tuple[list[str], list[str], Counter]:
    """Return (kept lines, removed lines, reasons)."""
    khmer: list[str] = []
    removed: list[str] = []
    reasons: Counter = Counter()
    for line in lines:
        record = json.loads(line)
        text = record.get("text") or ""
        reason = voa.non_khmer_reason(record.get("section") or "", text).split(" (")[0]
        if not reason:
            paragraphs = record.get("paragraphs") or text.split("\n")
            reason = voa.wire_reason(record.get("author") or "", paragraphs)
        if reason:
            removed.append(line)
            reasons[reason] += 1
        else:
            khmer.append(line)
    if keep is not None and len(khmer) > keep:
        picked = set(random.Random(seed).sample(range(len(khmer)), keep))
        removed += [line for i, line in enumerate(khmer) if i not in picked]
        reasons[f"over --keep {keep}"] += len(khmer) - keep
        khmer = [line for i, line in enumerate(khmer) if i in picked]
    return khmer, removed, reasons


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="raw JSONL file (rewritten in place)")
    parser.add_argument("--removed", type=Path, required=True,
                        help="JSONL file that moved articles are appended to")
    parser.add_argument("--keep", type=int, help="keep at most this many Khmer articles")
    parser.add_argument("--seed", type=int, default=42, help="random seed for --keep (default 42)")
    args = parser.parse_args(argv)

    if args.removed.resolve() == args.input.resolve():
        raise SystemExit("--removed must not be the input file")
    with args.input.open(encoding="utf-8") as stream:
        lines = [line if line.endswith("\n") else line + "\n" for line in stream if line.strip()]

    kept, removed, reasons = split_lines(lines, args.keep, args.seed)

    if removed:
        args.removed.parent.mkdir(parents=True, exist_ok=True)
        with args.removed.open("a", encoding="utf-8", newline="") as stream:
            stream.writelines(removed)
    tmp = args.input.with_name(args.input.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        stream.writelines(kept)
    tmp.replace(args.input)

    print(f"{args.input}: {len(lines)} articles -> {len(kept)} kept, {len(removed)} moved to {args.removed}")
    for reason, count in sorted(reasons.items()):
        print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
