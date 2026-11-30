"""Review lists for the cleaned sentences file (read-only).

Lists:
    a  sentences without a proper end mark (។ ៕ ៚ ? !, a closing quote or
       bracket after it is allowed)
    b  sentences ending with ៖
    c  sentences under 20 Khmer characters
    d  sentences over 400 characters (may contain glued headings)
    e  sentence text that appears 3+ times (likely boilerplate)
    f  sentences more than 30% Latin letters

Example (run from the repository root):

    python tools/lists.py               # counts only
    python tools/lists.py --show a      # also print list a
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cleaner"))
import clean_text as cleaner  # noqa: E402

SENTENCES = ROOT / "data/processed/voa_khmer_v1_sentences.jsonl"
_LATIN_RE = re.compile("[A-Za-z]")

NAMES = {
    "a": "Sentences without a proper end mark",
    "b": "Sentences ending with ៖",
    "c": "Sentences under 20 Khmer characters",
    "d": "Sentences over 400 characters",
    "e": "Sentence text that appears 3+ times",
    "f": "Sentences more than 30% Latin letters",
}


def latin_share(text: str) -> float:
    visible = len(re.sub(r"\s", "", text)) or 1
    return len(_LATIN_RE.findall(text)) / visible


def review_lists(sentences: list[str]) -> dict[str, list[str]]:
    """Each list a-f as a list of sentence texts (e is unique texts)."""
    repeats = Counter(sentences)
    return {
        "a": [s for s in sentences if not cleaner._ends_sentence(s)],
        "b": [s for s in sentences if s.rstrip(cleaner._CLOSERS + " ").endswith(cleaner.COLON)],
        "c": [s for s in sentences if cleaner.khmer_chars(s) < 20],
        "d": [s for s in sentences if len(s) > 400],
        "e": sorted(s for s, n in repeats.items() if n >= 3),
        "f": [s for s in sentences if latin_share(s) > 0.30],
    }


def read_sentences(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=SENTENCES)
    parser.add_argument("--show", choices=sorted(NAMES), help="print the sentences of one list")
    args = parser.parse_args(argv)

    sentences = [r["text"] for r in read_sentences(args.input)]
    lists = review_lists(sentences)
    print(f"{args.input}: {len(sentences)} sentences")
    for key, name in NAMES.items():
        print(f"  {key}. {name}: {len(lists[key])} ({len(lists[key]) / len(sentences):.2%})")
    if args.show:
        for text in lists[args.show]:
            print("   |", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
