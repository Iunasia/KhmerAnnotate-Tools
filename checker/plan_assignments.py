"""Plan who annotates which main file.

Some files are double-labelled (two annotators each, for agreement); the
rest are split evenly, one annotator each. Pairs for the double files are
taken from a round-robin schedule, so no pair repeats and everyone is paired
once before anyone is paired twice. The double files are spread evenly over
the file list. Single files go round the annotators in turn.

Writes assignments.csv (file, annotator, type, partner) and prints a table.
Default output is reports/assignments.csv (gitignored: it holds names).

Example (run from the repository root):

    python checker/plan_assignments.py --annotators Dara Sophea Vanna Kosal Sreyna Piseth
    python checker/plan_assignments.py --annotators A B C D E F --double 4 --out reports/assignments.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


def round_robin_pairs(people: list[str]) -> list[tuple[str, str]]:
    """All pairs, round by round (circle method): each round pairs everyone once."""
    players = list(people) + ([None] if len(people) % 2 else [])
    n = len(players)
    pairs = []
    for _ in range(n - 1):
        for i in range(n // 2):
            a, b = players[i], players[n - 1 - i]
            if a is not None and b is not None:
                pairs.append((a, b))
        players = [players[0], players[-1]] + players[1:-1]
    return pairs


def spread(count: int, total: int) -> list[int]:
    """count positions spread evenly over range(total)."""
    return [int((i + 0.5) * total / count) for i in range(count)]


def plan(files: list[str], annotators: list[str], double: int) -> list[dict]:
    if len(set(annotators)) != len(annotators):
        raise ValueError("annotator names must be different")
    if len(annotators) < 2 and double:
        raise ValueError("double-labelling needs at least 2 annotators")
    pairs = round_robin_pairs(annotators)
    if double > len(pairs):
        raise ValueError(f"{double} double files need {double} different pairs; "
                         f"{len(annotators)} annotators give only {len(pairs)}")
    if double > len(files):
        raise ValueError("more double files than files")
    double_idx = spread(double, len(files)) if double else []
    rows = []
    for (a, b), i in zip(pairs, double_idx):
        rows.append({"file": files[i], "annotator": a, "type": "double", "partner": b})
        rows.append({"file": files[i], "annotator": b, "type": "double", "partner": a})
    singles = [f for i, f in enumerate(files) if i not in double_idx]
    for k, f in enumerate(singles):
        rows.append({"file": f, "annotator": annotators[k % len(annotators)], "type": "single", "partner": ""})
    order = {f: i for i, f in enumerate(files)}
    rows.sort(key=lambda r: (order[r["file"]], r["annotator"]))
    return rows


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # show Khmer as code points instead of crashing
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotators", nargs="+", required=True, help="annotator names (6 in the plan)")
    parser.add_argument("--files", nargs="+", help="file names (default main_01 ... main_NN)")
    parser.add_argument("--n-files", type=int, default=40, help="number of main files when --files is not given")
    parser.add_argument("--double", type=int, default=4, help="files labelled by two annotators (default 4)")
    parser.add_argument("--sentences-per-file", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("reports/assignments.csv"))
    args = parser.parse_args(argv)

    files = args.files or [f"main_{i:02d}" for i in range(1, args.n_files + 1)]
    try:
        rows = plan(files, args.annotators, args.double)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    singles = len(files) - args.double
    if singles % len(args.annotators):
        print(f"note: {singles} single files do not split evenly over {len(args.annotators)} annotators")
    per = defaultdict(lambda: {"single": [], "double": []})
    for r in rows:
        per[r["annotator"]][r["type"]].append(r["file"] + (f" (with {r['partner']})" if r["partner"] else ""))
    width = max(len(a) for a in args.annotators) + 2
    print(f"{'annotator':<{width}}{'single':>7}{'double':>7}{'files':>7}{'sentences':>11}  double files")
    for a in args.annotators:
        s, d = per[a]["single"], per[a]["double"]
        print(f"{a:<{width}}{len(s):>7}{len(d):>7}{len(s) + len(d):>7}"
              f"{(len(s) + len(d)) * args.sentences_per_file:>11}  {', '.join(d)}")
    print("Double files: " + "; ".join(f"{r['file']} = {r['annotator']} + {r['partner']}"
                                         for r in rows if r["type"] == "double" and r["annotator"] < r["partner"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, ["file", "annotator", "type", "partner"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
