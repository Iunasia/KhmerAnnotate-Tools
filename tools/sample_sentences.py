"""Pick the sentences to annotate: a pilot set and a main set.

Only sentences of 20-400 characters are used. Sentences are taken round by
round: in each round one sentence is taken from every article that still has
one (articles and sentences in a fixed random order), until --total are
picked. So every article gives about the same number (about 4 for 2,060
sentences from 484 articles).

The pilot set has --pilot sentences, each from a different article (one
article's first pick). The rest is the main set. The two sets do not overlap.
Each output line keeps the sentence id, text, article id, URL, title,
publish date and section.

Example (run from the repository root):

    python tools/sample_sentences.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = ROOT / "data/processed/voa_khmer_v1_sentences.jsonl"
RAW = ROOT / "data/raw/voa_khmer/voa_khmer_v1.jsonl"
OUT_DIR = ROOT / "data/samples"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sample(
    sentences: list[dict],
    total: int,
    pilot_size: int,
    seed: int,
    min_chars: int = 20,
    max_chars: int = 400,
) -> tuple[list[dict], list[dict]]:
    """Return (pilot, main) lists of sentence records."""
    rng = random.Random(seed)
    by_article: dict[str, list[dict]] = defaultdict(list)
    for s in sentences:
        if min_chars <= len(s["text"]) <= max_chars:
            by_article[s["doc_id"]].append(s)
    articles = sorted(by_article)
    rng.shuffle(articles)
    for doc in articles:
        rng.shuffle(by_article[doc])

    picked: list[dict] = []
    first_pick: dict[str, dict] = {}
    round_number = 0
    while len(picked) < total:
        added = False
        for doc in articles:
            if round_number < len(by_article[doc]) and len(picked) < total:
                sentence = by_article[doc][round_number]
                picked.append(sentence)
                first_pick.setdefault(doc, sentence)
                added = True
        if not added:
            raise ValueError(f"only {len(picked)} sentences available, --total is {total}")
        round_number += 1

    pilot_articles = rng.sample(sorted(first_pick), pilot_size)
    pilot = [first_pick[doc] for doc in pilot_articles]
    pilot_ids = {s["id"] for s in pilot}
    main = [s for s in picked if s["id"] not in pilot_ids]
    return pilot, main


def output_record(sentence: dict, article: dict) -> dict:
    return {
        "id": sentence["id"],
        "text": sentence["text"],
        "doc_id": sentence["doc_id"],
        "url": sentence.get("url") or article.get("url", ""),
        "title": sentence.get("title") or article.get("title", ""),
        "date": (article.get("publication_date") or "")[:10],
        "section": article.get("section") or "",
    }


def table(title: str, pilot: list[dict], main_set: list[dict], key) -> str:
    """Counts per value of key(row) for pilot and main, as aligned text."""
    p = Counter(key(r) for r in pilot)
    m = Counter(key(r) for r in main_set)
    values = sorted(set(p) | set(m), key=lambda v: (-(p[v] + m[v]), v)) if title == "section" else sorted(set(p) | set(m))
    lines = [f"{title:<30} {'pilot':>6} {'main':>6}"]
    lines += [f"{v:<30} {p[v]:>6} {m[v]:>6}" for v in values]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=SENTENCES)
    parser.add_argument("--raw", type=Path, default=RAW, help="raw articles (for date and section)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--total", type=int, default=2060, help="pilot + main (default 2060)")
    parser.add_argument("--pilot", type=int, default=60, help="pilot size, one per article (default 60)")
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    articles = {str(a["id"]): a for a in read_jsonl(args.raw)}
    pilot, main_set = sample(read_jsonl(args.input), args.total, args.pilot, args.seed,
                             args.min_chars, args.max_chars)
    pilot = [output_record(s, articles.get(s["doc_id"], {})) for s in pilot]
    main_set = [output_record(s, articles.get(s["doc_id"], {})) for s in main_set]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pilot", pilot), ("main", main_set)):
        path = args.out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        per_article = Counter(r["doc_id"] for r in rows)
        print(f"{path}: {len(rows)} sentences from {len(per_article)} articles "
              f"(per article: min {min(per_article.values())}, max {max(per_article.values())})")
    print()
    print(table("year", pilot, main_set, lambda r: r["date"][:4] or "(none)"))
    print()
    print(table("section", pilot, main_set, lambda r: r["section"] or "(none)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
