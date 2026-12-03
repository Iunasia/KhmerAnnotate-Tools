"""Inter-annotator agreement for two annotators on the same file(s).

Annotator A is the reference. Reports:

- span level: exact-match precision, recall and F1 per label and overall
  (a span matches only with the same first token, last token and label);
- token level: Cohen's kappa over the IOB2 tags of all tokens;
- disagreements.csv for the guideline lead: one row per disagreement with
  sent_id, sentence, both annotators' spans and a type:
    missed    A has a span that B has nothing for
    extra     B has a span where A has nothing
    boundary  the spans overlap but start or end at different tokens
    label     same tokens, different label

A and B can be single files or folders; folders are paired by file name up to
the first dot (main_01.conllu.tsv pairs with main_01.tsv). Sentences are paired
by sent_id, or by order when a format has no ids (pass --source to give them ids).

Examples (run from the repository root):

    python checker/agreement.py exports/ann1/main_06.tsv exports/ann2/main_06.tsv --names Dara Sophea
    python checker/agreement.py exports/ann1 exports/ann2 --source data/samples/inception --out reports/disagreements.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker.iob import LABELS, Span  # noqa: E402
from checker.ner_io import (ExportError, FORMATS, Document, Sentence, attach_source,  # noqa: E402
                            export_files, read_export)

TYPES = ("missed", "extra", "boundary", "label")


def cohen_kappa(tags_a: list[str], tags_b: list[str]) -> float:
    """Cohen's kappa for two equal-length label sequences."""
    if len(tags_a) != len(tags_b) or not tags_a:
        raise ValueError("need two non-empty sequences of equal length")
    n = len(tags_a)
    observed = sum(a == b for a, b in zip(tags_a, tags_b)) / n
    ca, cb = Counter(tags_a), Counter(tags_b)
    expected = sum(ca[t] * cb[t] for t in ca) / (n * n)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def prf(tp: int, n_a: int, n_b: int) -> tuple[float, float, float]:
    """Precision, recall, F1 with A as reference (B as prediction)."""
    p = tp / n_b if n_b else 0.0
    r = tp / n_a if n_a else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def fmt_spans(spans: list[Span], tokens: list[str]) -> str:
    return "; ".join(f"[{s.text(tokens)}]{s.label}" for s in spans)


def classify(a_spans: list[Span], b_spans: list[Span]) -> list[tuple[str, list[Span], list[Span]]]:
    """(type, A spans involved, B spans involved) for each disagreement."""
    a_rest = [s for s in a_spans if s not in b_spans]
    b_rest = [s for s in b_spans if s not in a_spans]
    used: set[Span] = set()
    out = []
    for a in a_rest:
        same = [b for b in b_rest if (b.start, b.end) == (a.start, a.end)]
        if same:
            out.append(("label", [a], same))
            used.update(same)
            continue
        overlap = [b for b in b_rest if b.start < a.end and a.start < b.end]
        if overlap:
            out.append(("boundary", [a], overlap))
            used.update(overlap)
        else:
            out.append(("missed", [a], []))
    for b in b_rest:
        if b not in used:
            out.append(("extra", [], [b]))
    return out


def pair_sentences(a: Document, b: Document) -> tuple[list[tuple[str, Sentence, Sentence]], list[str]]:
    """Paired sentences (key, A, B) and notes about sentences that could not be paired."""
    notes = []
    if all(s.sent_id for s in a.sentences) and all(s.sent_id for s in b.sentences):
        b_by_id = {s.sent_id: s for s in b.sentences}
        pairs = [(s.sent_id, s, b_by_id[s.sent_id]) for s in a.sentences if s.sent_id in b_by_id]
        only_a = [s.sent_id for s in a.sentences if s.sent_id not in b_by_id]
        only_b = sorted(set(b_by_id) - {s.sent_id for s in a.sentences})
        if only_a:
            notes.append(f"{a.name}: {len(only_a)} sentence(s) only in A: {', '.join(only_a[:5])}")
        if only_b:
            notes.append(f"{a.name}: {len(only_b)} sentence(s) only in B: {', '.join(only_b[:5])}")
    else:
        if len(a.sentences) != len(b.sentences):
            notes.append(f"{a.name}: A has {len(a.sentences)} sentences, B {len(b.sentences)}; paired by order")
        pairs = [(sa.sent_id or sb.sent_id or f"{a.name}#{i + 1}", sa, sb)
                 for i, (sa, sb) in enumerate(zip(a.sentences, b.sentences))]
    kept = []
    for key, sa, sb in pairs:
        if sa.tokens != sb.tokens:
            notes.append(f"{key}: tokens differ between A and B; sentence skipped")
        else:
            kept.append((key, sa, sb))
    return kept, notes


def compare(doc_pairs: list[tuple[Document, Document]], labels=LABELS) -> dict:
    """Agreement numbers and disagreement rows for paired documents."""
    counts = {lab: Counter() for lab in labels}
    tags_a, tags_b, rows, notes = [], [], [], []
    per_file = []
    for a, b in doc_pairs:
        pairs, file_notes = pair_sentences(a, b)
        notes += file_notes
        file_counts = Counter()
        for key, sa, sb in pairs:
            tags_a += sa.tags
            tags_b += sb.tags
            spans_a, spans_b = sa.spans, sb.spans
            for lab in labels:
                ta = {s for s in spans_a if s.label == lab}
                tb = {s for s in spans_b if s.label == lab}
                counts[lab].update(a=len(ta), b=len(tb), tp=len(ta & tb))
            file_counts.update(a=len(spans_a), b=len(spans_b), tp=len(set(spans_a) & set(spans_b)))
            text = sa.text or sb.text or " ".join(sa.tokens)
            for kind, in_a, in_b in classify(spans_a, spans_b):
                rows.append({
                    "file": a.name, "sent_id": key, "sentence": text,
                    "a_spans": fmt_spans(spans_a, sa.tokens), "b_spans": fmt_spans(spans_b, sb.tokens),
                    "type": kind, "a_span": fmt_spans(in_a, sa.tokens), "b_span": fmt_spans(in_b, sb.tokens),
                })
        per_file.append((a.name, len(pairs), *prf(file_counts["tp"], file_counts["a"], file_counts["b"])))
    total = Counter()
    for c in counts.values():
        total.update(c)
    return {
        "labels": {lab: (c["a"], c["b"], c["tp"], *prf(c["tp"], c["a"], c["b"])) for lab, c in counts.items()},
        "overall": (total["a"], total["b"], total["tp"], *prf(total["tp"], total["a"], total["b"])),
        "kappa": cohen_kappa(tags_a, tags_b) if tags_a else float("nan"),
        "tokens": len(tags_a),
        "rows": rows,
        "notes": notes,
        "per_file": per_file,
    }


def load_pairs(path_a: Path, path_b: Path, fmt: str, source: Path | None, allow_empty: bool):
    files_a = {f.name.split(".")[0]: f for f in export_files([path_a])}
    files_b = {f.name.split(".")[0]: f for f in export_files([path_b])}
    if path_a.is_file() and path_b.is_file():
        names = [(next(iter(files_a)), next(iter(files_a)), next(iter(files_b)))]
    else:
        names = [(n, n, n) for n in sorted(set(files_a) & set(files_b))]
        for n in sorted(set(files_a) ^ set(files_b)):
            print(f"note: {n} is only in {'A' if n in files_a else 'B'}; skipped")
    pairs = []
    for name, na, nb in names:
        da = read_export(files_a[na], fmt, allow_empty=allow_empty)
        db = read_export(files_b[nb], fmt, allow_empty=allow_empty)
        for doc in (da, db):
            note = attach_source(doc, source)
            if note:
                print("note: " + note)
        pairs.append((da, db))
    return pairs


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # show Khmer as code points instead of crashing
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path, help="annotator A: export file or folder (the reference)")
    parser.add_argument("b", type=Path, help="annotator B: export file or folder")
    parser.add_argument("--names", nargs=2, default=["A", "B"], metavar=("NAME_A", "NAME_B"))
    parser.add_argument("--source", type=Path, help="source .conllu file or folder (gives sentence ids)")
    parser.add_argument("--format", default="auto", choices=("auto",) + FORMATS)
    parser.add_argument("--labels", nargs="+", default=list(LABELS))
    parser.add_argument("--out", type=Path, default=Path("reports/disagreements.csv"))
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)

    try:
        doc_pairs = load_pairs(args.a, args.b, args.format, args.source, args.allow_empty)
    except ExportError as error:
        print("ERROR: " + str(error).encode("ascii", "backslashreplace").decode(), file=sys.stderr)
        return 2
    if not doc_pairs:
        print("ERROR: no files to compare", file=sys.stderr)
        return 2
    result = compare(doc_pairs, tuple(args.labels))
    name_a, name_b = args.names

    print(f"{len(doc_pairs)} file(s), {result['tokens']} tokens; reference = {name_a}")
    print(f"{'label':8}{name_a + ' spans':>12}{name_b + ' spans':>12}{'matched':>9}{'P':>7}{'R':>7}{'F1':>7}")
    for lab, (na, nb, tp, p, r, f) in list(result["labels"].items()) + [("overall", result["overall"])]:
        print(f"{lab:8}{na:>12}{nb:>12}{tp:>9}{p:>7.3f}{r:>7.3f}{f:>7.3f}")
    print(f"Token-level Cohen's kappa (IOB2 tags): {result['kappa']:.3f}")
    if len(result["per_file"]) > 1:
        for name, n, p, r, f in result["per_file"]:
            print(f"  {name}: {n} sentences, span F1 {f:.3f}")
    types = Counter(row["type"] for row in result["rows"])
    print("Disagreements: " + ", ".join(f"{t} {types[t]}" for t in TYPES))
    for note in result["notes"]:
        print("note: " + note)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "sent_id", "sentence", f"{name_a} spans", f"{name_b} spans", "type",
                         f"{name_a} span", f"{name_b} span"])
        for row in result["rows"]:
            writer.writerow([row["file"], row["sent_id"], row["sentence"], row["a_spans"], row["b_spans"],
                             row["type"], row["a_span"], row["b_span"]])
    print(f"Wrote {args.out} ({len(result['rows'])} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
