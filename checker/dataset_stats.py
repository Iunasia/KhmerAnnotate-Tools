"""Dataset statistics for the report: sentences, tokens, entities per label,
average span length (in tokens).

Run it on one annotation per sentence (the final or adjudicated files): if
you pass two annotators' copies of the same file, those sentences count twice.

Examples (run from the repository root):

    python checker/dataset_stats.py exports/final
    python checker/dataset_stats.py exports/final --by-file --json reports/dataset_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker.iob import LABELS  # noqa: E402
from checker.ner_io import ExportError, FORMATS, Document, export_files, read_export  # noqa: E402


def stats(docs: list[Document], labels=LABELS) -> dict:
    sentences = [s for d in docs for s in d.sentences]
    count, length = Counter(), Counter()
    with_entity = 0
    for s in sentences:
        spans = s.spans
        with_entity += bool(spans)
        for span in spans:
            count[span.label] += 1
            length[span.label] += span.end - span.start
    tokens = sum(len(s.tokens) for s in sentences)
    total = sum(count.values())
    per_label = {
        lab: {"entities": count[lab], "share": count[lab] / total if total else 0.0,
              "avg_span_tokens": length[lab] / count[lab] if count[lab] else 0.0}
        for lab in list(labels) + sorted(set(count) - set(labels))
    }
    return {
        "files": len(docs),
        "sentences": len(sentences),
        "tokens": tokens,
        "avg_tokens_per_sentence": tokens / len(sentences) if sentences else 0.0,
        "sentences_with_entities": with_entity,
        "entities": total,
        "entity_tokens": sum(length.values()),
        "avg_span_tokens": sum(length.values()) / total if total else 0.0,
        "labels": per_label,
    }


def print_stats(title: str, s: dict) -> None:
    print(f"{title}: {s['files']} file(s), {s['sentences']} sentences, {s['tokens']} tokens "
          f"({s['avg_tokens_per_sentence']:.1f} per sentence)")
    print(f"  sentences with at least one entity: {s['sentences_with_entities']}")
    print(f"  {'label':8}{'entities':>9}{'share':>8}{'avg tokens':>12}")
    for lab, v in s["labels"].items():
        print(f"  {lab:8}{v['entities']:>9}{v['share']:>8.1%}{v['avg_span_tokens']:>12.2f}")
    print(f"  {'total':8}{s['entities']:>9}{'':>8}{s['avg_span_tokens']:>12.2f}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # show Khmer as code points instead of crashing
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="export files or folders")
    parser.add_argument("--format", default="auto", choices=("auto",) + FORMATS)
    parser.add_argument("--labels", nargs="+", default=list(LABELS))
    parser.add_argument("--by-file", action="store_true", help="also print numbers for each file")
    parser.add_argument("--json", type=Path, help="also write the numbers to this JSON file")
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)

    try:
        docs = [read_export(p, args.format, allow_empty=args.allow_empty) for p in export_files(args.paths)]
    except ExportError as error:
        print("ERROR: " + str(error).encode("ascii", "backslashreplace").decode(), file=sys.stderr)
        return 2
    if not docs:
        print("ERROR: no files found", file=sys.stderr)
        return 2
    result = stats(docs, tuple(args.labels))
    if args.by_file:
        for d in docs:
            print_stats(d.name, stats([d], tuple(args.labels)))
    print_stats("All files", result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
