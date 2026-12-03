"""Compare an INCEpTION export with the source .conllu file it was made from.

Reports: sentences missing from the export, extra sentences, sentences whose
tokens differ from the source, broken IOB2 (I- without B-, I-X after B-Y,
tags that are not IOB2), labels outside PER/LOC/ORG, and problems found while
reading (stacked or overlapping entities, sub-token annotations).

The terminal shows counts and sentence ids (Khmer as code points); the full
list, with Khmer text, goes to the CSV file. Exit code 1 if anything is wrong.

Examples (run from the repository root):

    python checker/validate_export.py exports/ann1/main_01.tsv --source data/samples/inception/main_01.conllu
    python checker/validate_export.py exports/ann1/main_01.conll --source data/samples/inception/main_01.conllu --csv reports/validate_main_01.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker.iob import LABELS, iob2_problems  # noqa: E402
from checker.ner_io import ExportError, FORMATS, Document, match_to_source, read_export, read_source  # noqa: E402


@dataclass
class Issue:
    kind: str       # missing / extra / tokens / iob2 / label / read
    sent_id: str
    position: str   # 1-based token number, or ""
    detail: str


def validate(export: Document, source: Document, labels=LABELS) -> tuple[list[Issue], str]:
    """All issues, and how sentences were matched."""
    issues = [Issue("read", "", "", p) for p in export.problems]
    match = match_to_source(export, source)
    for src, exp in match.pairs:
        sid = src.sent_id or f"#{src.index + 1}"
        if exp is None:
            issues.append(Issue("missing", sid, "", "sentence is in the source but not in the export"))
            continue
        if exp.tokens != src.tokens:
            first = next((i for i, (a, b) in enumerate(zip(src.tokens, exp.tokens)) if a != b),
                         min(len(src.tokens), len(exp.tokens)))
            a = src.tokens[first] if first < len(src.tokens) else "(end)"
            b = exp.tokens[first] if first < len(exp.tokens) else "(end)"
            issues.append(Issue("tokens", sid, str(first + 1),
                                f"source has {len(src.tokens)} tokens, export {len(exp.tokens)}; "
                                f"first difference: source {a!r}, export {b!r}"))
        for pos, message in iob2_problems(exp.tags, labels):
            kind = "label" if message.startswith("label outside") else "iob2"
            issues.append(Issue(kind, sid, str(pos + 1), message))
    for exp in match.extra:
        issues.append(Issue("extra", exp.sent_id or f"#{exp.index + 1}", "",
                            f"sentence {exp.index + 1} of the export is not in the source: {exp.display_text()}"))
    return issues, match.method


def term(text: str) -> str:
    """Terminals cannot show Khmer: print it as code points."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # show Khmer as code points instead of crashing
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, help="exported file (TSV 3, CoNLL 2002 or CoNLL-U with NER)")
    parser.add_argument("--source", type=Path, required=True, help="the .conllu file that was imported")
    parser.add_argument("--format", default="auto", choices=("auto",) + FORMATS)
    parser.add_argument("--labels", nargs="+", default=list(LABELS))
    parser.add_argument("--csv", type=Path, help="write every issue to this CSV file")
    parser.add_argument("--allow-empty", action="store_true", help="accept an export with no entities")
    args = parser.parse_args(argv)

    try:
        export = read_export(args.export, args.format, allow_empty=args.allow_empty)
    except ExportError as error:
        print(f"ERROR: {term(str(error))}", file=sys.stderr)
        return 2
    source = read_source(args.source)
    issues, method = validate(export, source, tuple(args.labels))

    print(f"{args.export} ({export.format}): {len(export.sentences)} sentences; "
          f"source {args.source}: {len(source.sentences)} sentences; matched by {method}")
    counts = Counter(i.kind for i in issues)
    for kind in ("missing", "extra", "tokens", "iob2", "label", "read"):
        print(f"  {kind:8} {counts[kind]}")
    for issue in issues[:20]:
        where = f" token {issue.position}" if issue.position else ""
        print(f"  - {issue.kind}: {issue.sent_id}{where}: {term(issue.detail)}")
    if len(issues) > 20:
        print(f"  ... {len(issues) - 20} more (use --csv)")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["type", "sent_id", "token", "detail"])
            writer.writerows([i.kind, i.sent_id, i.position, i.detail] for i in issues)
        print(f"Wrote {args.csv}")
    print("OK: no issues" if not issues else f"{len(issues)} issue(s)")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
