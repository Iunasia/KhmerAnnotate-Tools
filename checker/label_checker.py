"""Flag likely guideline violations in annotated exports (CSV report).

Checks (word lists in checker/label_rules.toml, editable):

    title          PER span starts with a title or honorific (guideline 4.1)
    location_type  LOC span starts with a location type word such as khaet
                   (province), except listed exceptions such as Tonle Sap (4.2)
    org_type       the word just before an ORG span is an organization type
                   word such as krasuong (ministry), which belongs inside (4.3)
    punctuation    span starts or ends with a quote or punctuation mark (3.2)
    inconsistent   the same string has different labels across the files
                   (for review only: 5.1 allows LOC/ORG to differ by role)

Words are normalised like the cleaner does (typing order, subscript da/ta)
before comparing, so different ways of typing the same word still match.
A token that starts with a title or type word glued to more text (e.g. the
title lok written together with a name) is flagged too.

Examples (run from the repository root):

    python checker/label_checker.py exports/ann1/main_01.tsv
    python checker/label_checker.py exports/ann1 exports/ann2 --out reports/label_check.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import tomllib
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker.ner_io import ExportError, FORMATS, Document, attach_source, export_files, read_export  # noqa: E402
from cleaner.clean_text import normalise_khmer  # noqa: E402

CONFIG = Path(__file__).resolve().parent / "label_rules.toml"
KEYS = ("labels", "titles", "location_type_words", "location_exceptions", "org_type_words", "edge_punctuation")
_MARK_RE = re.compile("[\u17b6-\u17d3\u17dd]")  # continues the same syllable
CHECKS = ("title", "location_type", "org_type", "punctuation", "inconsistent")


def norm(text: str) -> str:
    return normalise_khmer(unicodedata.normalize("NFC", text))


def load_rules(path: Path = CONFIG) -> dict:
    with path.open("rb") as stream:
        rules = tomllib.load(stream)
    missing = [k for k in KEYS if k not in rules]
    if missing:
        raise SystemExit(f"{path}: missing keys: {', '.join(missing)}")
    for key in KEYS:
        rules[key] = [norm(w) for w in rules[key]] if key != "labels" else list(rules[key])
    return rules


def starts_with_word(token: str, words: list[str]) -> str | None:
    """The word that the token is, or starts with (glued to more text)."""
    t = norm(token)
    for w in sorted(words, key=len, reverse=True):
        if t == w or (t.startswith(w) and not _MARK_RE.match(t[len(w)])):
            return w
    return None


def check_documents(docs: list[Document], rules: dict) -> list[dict]:
    rows = []
    by_string: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    first_text: dict[str, str] = {}
    for doc in docs:
        for sentence in doc.sentences:
            tokens = sentence.tokens
            sid = sentence.sent_id or f"{doc.name}#{sentence.index + 1}"

            def add(check, span, detail):
                rows.append({"check": check, "file": doc.name, "sent_id": sid, "label": span.label,
                             "span": span.text(tokens), "detail": detail, "sentence": sentence.display_text()})

            for span in sentence.spans:
                first, last = tokens[span.start], tokens[span.end - 1]
                if span.label == "PER":
                    word = starts_with_word(first, rules["titles"])
                    if word:
                        add("title", span, f"PER span starts with the title {word}")
                if span.label == "LOC":
                    word = starts_with_word(first, rules["location_type_words"])
                    joined = norm("".join(tokens[span.start:span.end]))
                    if word and not any(joined.startswith(e) for e in rules["location_exceptions"]):
                        add("location_type", span, f"LOC span starts with the type word {word}")
                if span.label == "ORG" and span.start > 0:
                    before = norm(tokens[span.start - 1])
                    if before in rules["org_type_words"]:
                        add("org_type", span, f"type word {before} is just before the ORG span; it belongs inside")
                edge = [c for c in (first[:1], last[-1:]) if c in rules["edge_punctuation"]]
                if edge:
                    add("punctuation", span, "span starts or ends with " + " ".join(dict.fromkeys(edge)))
                key = norm("".join(tokens[span.start:span.end]))
                by_string[key][span.label] += 1
                if len(examples[key]) < 5:
                    examples[key].append(f"{sid}:{span.label}")
                first_text.setdefault(key, span.text(tokens))
    for key, labels in sorted(by_string.items()):
        if len(labels) > 1:
            counts = ", ".join(f"{lab} x{n}" for lab, n in labels.most_common())
            rows.append({"check": "inconsistent", "file": "", "sent_id": "", "label": "/".join(sorted(labels)),
                         "span": first_text[key], "detail": f"{counts}; e.g. {', '.join(examples[key])}",
                         "sentence": ""})
    return rows


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # show Khmer as code points instead of crashing
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="export files or folders")
    parser.add_argument("--config", type=Path, default=CONFIG, help="word lists (default checker/label_rules.toml)")
    parser.add_argument("--format", default="auto", choices=("auto",) + FORMATS)
    parser.add_argument("--source", type=Path, help="source .conllu file or folder (gives sentence ids)")
    parser.add_argument("--out", type=Path, default=Path("reports/label_check.csv"))
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)

    rules = load_rules(args.config)
    try:
        docs = [read_export(p, args.format, allow_empty=args.allow_empty) for p in export_files(args.paths)]
    except ExportError as error:
        print("ERROR: " + str(error).encode("ascii", "backslashreplace").decode(), file=sys.stderr)
        return 2
    for doc in docs:
        note = attach_source(doc, args.source)
        if note:
            print("note: " + note)
    rows = check_documents(docs, rules)
    counts = Counter(r["check"] for r in rows)
    spans = sum(len(s.spans) for d in docs for s in d.sentences)
    print(f"{len(docs)} file(s), {sum(len(d.sentences) for d in docs)} sentences, {spans} spans")
    for check in CHECKS:
        print(f"  {check:14} {counts[check]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, ["check", "file", "sent_id", "label", "span", "detail", "sentence"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
