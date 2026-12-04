"""List saved VOA articles that the wire check would skip (read-only).

Uses the same check as the VOA scraper: a wire story (agency name in the
author or the start of the text), a credit line naming AP/AFP/Reuters in the
last paragraphs, or an agency cited as a source anywhere in the text.
Nothing is changed or deleted.

Example (run from the repository root):

    python collector/check_wire_credits.py data/raw/voa_khmer/voa_khmer_v1.jsonl
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voa_khmer_scraper as voa  # noqa: E402


def find_wire_articles(records: list[dict]) -> list[tuple[dict, str]]:
    hits = []
    for record in records:
        paragraphs = record.get("paragraphs") or [
            p for p in (record.get("text") or "").split("\n") if p
        ]
        reason = voa.wire_reason(record.get("author") or "", paragraphs)
        if reason:
            hits.append((record, reason))
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", type=Path, nargs="+", help="VOA JSONL files to check")
    args = parser.parse_args(argv)
    for path in args.files:
        if not path.is_file():
            print(f"{path}: not found", file=sys.stderr)
            return 1
        records = voa.read_records(path)
        hits = find_wire_articles(records)
        reasons = Counter(reason for _record, reason in hits)
        print(f"{path}: {len(hits)} of {len(records)} articles would be skipped as wire content")
        for reason, count in reasons.most_common():
            print(f"  {reason}: {count}")
        for record, reason in hits:
            tag = "end" if "credit at end" in reason else "source" if "cited" in reason else "start"
            print(f"  [{tag}] {record.get('url')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
