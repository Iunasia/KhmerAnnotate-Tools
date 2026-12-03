"""Read INCEpTION exports and source files into one common shape.

Every reader returns a Document: a list of Sentence objects, each with
sent_id (or None), tokens and IOB2 tags (one per token). Supported formats:

    tsv3       WebAnno TSV 3.x, INCEpTION's own format. Keeps "#Sentence.id",
               so sentence ids survive. Recommended export format.
    conll2002  one "token TAG" line per token (space or tab), blank line
               between sentences. No sentence ids: matched to the source.
    conllu     CoNLL-U with the tag in MISC ("NER=B-PER", also Entity=, NE=)
               or in an 11th column. INCEpTION's own CoNLL-U export has no
               named entities at all, so this is only for converted files.

Readers fail loudly (ExportError) when the NER labels are missing.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from checker.iob import Span, spans

FORMATS = ("tsv3", "conll2002", "conllu")
MISC_KEYS = ("NER", "Entity", "NE", "ner")


class ExportError(ValueError):
    """The file cannot be used (wrong format, or no NER labels)."""


@dataclass
class Sentence:
    tokens: list[str]
    tags: list[str]
    sent_id: str | None = None
    text: str | None = None
    index: int = 0  # position in its file, 0-based

    @property
    def spans(self) -> list[Span]:
        return spans(self.tags)

    def display_text(self) -> str:
        return self.text if self.text is not None else " ".join(self.tokens)


@dataclass
class Document:
    path: Path
    format: str
    sentences: list[Sentence]
    problems: list[str] = field(default_factory=list)  # content problems found while reading

    @property
    def name(self) -> str:
        """File name up to the first dot: main_01.conllu.tsv -> main_01."""
        return self.path.name.split(".")[0]


# ---------------------------------------------------------------- detection

def detect_format(path: Path) -> str:
    lines = [l.rstrip("\r\n") for l in path.read_text(encoding="utf-8-sig").splitlines()[:200]]
    if any(l.startswith("#FORMAT=WebAnno TSV 3") for l in lines[:3]):
        return "tsv3"
    for line in lines:
        if not line.strip() or line.startswith("#") or line.startswith("-DOCSTART-"):
            continue
        cols = line.split("\t")
        if len(cols) >= 10 and re.fullmatch(r"\d+([.-]\d+)?", cols[0]):
            return "conllu"
        return "conll2002"
    raise ExportError(f"{path}: empty file")


# ---------------------------------------------------------------- TSV 3

_TSV_ESCAPES = {"t": "\t", "n": "\n", "r": "\r"}


def _tsv_unescape(value: str) -> str:
    """Undo TSV escaping of reserved characters (\\, [, ], |, _, ->, ;, *, tab,
    newline, CR). INCEpTION 42.x actually writes tokens and #Text unescaped, so
    any other backslash is kept as it is."""
    def repl(m: re.Match) -> str:
        s = m.group(1)
        return _TSV_ESCAPES.get(s, s)
    return re.sub(r"\\(->|[\\\[\]|_;*tnr])", repl, value)


def _tsv_split(value: str, sep: str) -> list[str]:
    """Split at sep characters that are not escaped with a backslash."""
    parts, cur, i = [], "", 0
    while i < len(value):
        c = value[i]
        if c == "\\" and i + 1 < len(value):
            cur += value[i:i + 2]
            i += 2
            continue
        if c == sep:
            parts.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    parts.append(cur)
    return parts


def _tsv_ner_column(header: list[str], layer: str | None, feature: str) -> int:
    col = 3
    found = None
    for line in header:
        kind, _, spec = line.partition("=")
        if kind not in ("#T_SP", "#T_CH", "#T_RL"):
            continue
        parts = spec.split("|")
        type_name, features = parts[0], parts[1:]
        is_ner = (type_name == layer) if layer else type_name.endswith(".NamedEntity")
        if is_ner and kind == "#T_SP" and found is None:
            if feature not in features:
                raise ExportError(f"layer {type_name} has no feature {feature!r} (features: {features})")
            found = col + features.index(feature)
        col += len(features)
    if found is None:
        what = f"layer {layer!r}" if layer else "named-entity layer (…NamedEntity)"
        raise ExportError(f"no {what} in the TSV header, so the file has no NER labels")
    return found


def read_tsv3(path: Path, layer: str | None = None, feature: str = "value") -> Document:
    lines = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").split("\n")
    header = [l for l in lines if l.startswith("#T_")]
    column = _tsv_ner_column(header, layer, feature)
    doc = Document(path, "tsv3", [])
    sent_id, texts, rows = None, [], []

    def finish():
        nonlocal sent_id, texts, rows
        if rows:
            doc.sentences.append(_tsv_sentence(path, doc, rows, sent_id, "\n".join(texts), len(doc.sentences)))
        sent_id, texts, rows = None, [], []

    for number, line in enumerate(lines, 1):
        if line.startswith("#Sentence.id="):
            finish()
            sent_id = _tsv_unescape(line[len("#Sentence.id="):])
        elif line.startswith("#Text="):
            if rows:
                finish()
            texts.append(_tsv_unescape(line[len("#Text="):]))
        elif line.startswith("#") or not line.strip():
            if not line.strip():
                finish()
        else:
            cols = line.split("\t")
            if "." in cols[0]:
                doc.problems.append(f"line {number}: sub-token row {cols[0]} (an annotation does not "
                                    f"start or end at a token boundary); ignored")
                continue
            if len(cols) <= column:
                raise ExportError(f"{path}:{number}: row has {len(cols)} columns, NER column is {column + 1}")
            rows.append((number, _tsv_unescape(cols[2]), cols[column]))
    finish()
    return doc


def _tsv_sentence(path, doc, rows, sent_id, text, index) -> Sentence:
    tokens = [r[1] for r in rows]
    members: dict[str, list[int]] = defaultdict(list)
    labels: dict[str, str] = {}
    singles: list[tuple[int, str]] = []
    for pos, (number, _, cell) in enumerate(rows):
        if cell in ("_", ""):
            continue
        entries = _tsv_split(cell, "|")
        if len(entries) > 1:
            doc.problems.append(f"line {number}: {len(entries)} stacked/overlapping entities on one token "
                                f"({cell}); only the first is used")
        m = re.fullmatch(r"(.*?)(?:\[(\d+)\])?", entries[0])
        label, ident = _tsv_unescape(m.group(1)), m.group(2)
        if label in ("*", ""):
            raise ExportError(f"{path}:{number}: an entity has no label ({cell}): NER labels are missing")
        if ident is None:
            singles.append((pos, label))
        else:
            members[ident].append(pos)
            labels[ident] = label
    tags = ["O"] * len(tokens)
    spans_found = [(p, p, lab) for p, lab in singles]
    for ident, positions in members.items():
        if positions != list(range(positions[0], positions[-1] + 1)):
            doc.problems.append(f"sentence {sent_id or index + 1}: entity [{ident}] is not continuous")
        spans_found.append((positions[0], positions[-1], labels[ident]))
    for start, end, label in sorted(spans_found):
        if any(t != "O" for t in tags[start:end + 1]):
            doc.problems.append(f"sentence {sent_id or index + 1}: overlapping entities at token {start + 1}")
            continue
        tags[start] = f"B-{label}"
        for i in range(start + 1, end + 1):
            tags[i] = f"I-{label}"
    return Sentence(tokens, tags, sent_id, text or None, index)


# ---------------------------------------------------------------- CoNLL 2002

def read_conll2002(path: Path) -> Document:
    doc = Document(path, "conll2002", [])
    tokens, tags, sent_id = [], [], None

    def finish():
        nonlocal tokens, tags, sent_id
        if tokens:
            doc.sentences.append(Sentence(tokens, tags, sent_id, None, len(doc.sentences)))
        tokens, tags, sent_id = [], [], None

    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), 1):
        line = raw.rstrip("\r")
        if not line.strip():
            finish()
            continue
        if line.startswith("# sent_id = "):
            sent_id = line[len("# sent_id = "):].strip()
            continue
        if line.startswith("#") or line.startswith("-DOCSTART-"):
            continue
        cols = line.split("\t") if "\t" in line else line.split()
        if len(cols) < 2:
            raise ExportError(f"{path}:{number}: only one column ({line!r}): NER labels are missing")
        tokens.append(cols[0])
        tags.append(cols[-1])
    finish()
    return doc


# ---------------------------------------------------------------- CoNLL-U

def read_conllu(path: Path, require_ner: bool = True, column: int | None = None) -> Document:
    """CoNLL-U. With require_ner=False (source files) every tag is "O"."""
    doc = Document(path, "conllu", [])
    tokens, tags, sent_id, text = [], [], None, None
    found_ner = False

    def finish():
        nonlocal tokens, tags, sent_id, text
        if tokens:
            doc.sentences.append(Sentence(tokens, tags, sent_id, text, len(doc.sentences)))
        tokens, tags, sent_id, text = [], [], None, None

    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), 1):
        line = raw.rstrip("\r")
        if not line.strip():
            finish()
            continue
        if line.startswith("#"):
            key, _, value = line[1:].partition("=")
            if key.strip() == "sent_id":
                sent_id = value.strip()
            elif key.strip() == "text":
                text = value.strip()
            continue
        cols = line.split("\t")
        if not re.fullmatch(r"\d+", cols[0]):
            continue  # multi-word token ranges and empty nodes
        if len(cols) < 10:
            raise ExportError(f"{path}:{number}: CoNLL-U row needs 10 columns, has {len(cols)}")
        tag = None
        if column is not None:
            tag = cols[column - 1] if len(cols) >= column else None
        elif len(cols) > 10:
            tag = cols[10]
        else:
            for item in cols[9].split("|"):
                key, _, value = item.partition("=")
                if key in MISC_KEYS:
                    tag = value
        if tag is not None:
            found_ner = True
        tokens.append(cols[1])
        tags.append(tag if tag is not None else "O")
    finish()
    if require_ner and not found_ner:
        raise ExportError(
            f"{path}: no NER labels (no NER=/Entity= in MISC and no 11th column). INCEpTION's own CoNLL-U "
            f"export does not include named entities; export as WebAnno TSV 3 or CoNLL 2002 instead.")
    return doc


# ---------------------------------------------------------------- any file

def read_export(path, fmt: str = "auto", allow_empty: bool = False, **options) -> Document:
    """Read an annotated export. Fails if it has no NER labels at all."""
    path = Path(path)
    fmt = detect_format(path) if fmt == "auto" else fmt
    if fmt == "tsv3":
        doc = read_tsv3(path, options.get("layer"), options.get("feature", "value"))
    elif fmt == "conll2002":
        doc = read_conll2002(path)
    elif fmt == "conllu":
        doc = read_conllu(path, True, options.get("column"))
    else:
        raise ExportError(f"unknown format {fmt!r} (use one of {', '.join(FORMATS)})")
    if not doc.sentences:
        raise ExportError(f"{path}: no sentences found")
    if not allow_empty and not any(t != "O" for s in doc.sentences for t in s.tags):
        raise ExportError(f"{path}: no entity is labelled anywhere. If that is really so, use --allow-empty.")
    return doc


def read_source(path) -> Document:
    """The source CoNLL-U given to INCEpTION (no NER)."""
    return read_conllu(Path(path), require_ner=False)


def export_files(paths, pattern=("*.tsv", "*.conll", "*.conllu", "*.txt")) -> list[Path]:
    """Expand directories into their export files (sorted)."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted({f for pat in pattern for f in p.glob(pat)})
            out.extend(found)
        else:
            out.append(p)
    return out


# ---------------------------------------------------------------- matching

@dataclass
class Match:
    pairs: list[tuple[Sentence, Sentence | None]]  # (source sentence, export sentence or None)
    extra: list[Sentence]                          # export sentences not in the source
    method: str


def _key(tokens: list[str]) -> str:
    return "".join(tokens)


def match_to_source(export: Document, source: Document) -> Match:
    """Pair export sentences with source sentences.

    By sent_id when the export has ids; otherwise by order when the token
    sequences agree, else by the text of the tokens. Matched export sentences
    get the source's sent_id and text when they have none.
    """
    exp = export.sentences
    if exp and all(s.sent_id for s in exp):
        by_id = {}
        extra = []
        for s in exp:
            (extra.append(s) if s.sent_id in by_id else by_id.__setitem__(s.sent_id, s))
        pairs = [(src, by_id.pop(src.sent_id, None)) for src in source.sentences]
        extra += list(by_id.values())
        method = "sent_id"
    elif len(exp) == len(source.sentences) and all(
            _key(e.tokens) == _key(s.tokens) for e, s in zip(exp, source.sentences)):
        pairs, extra, method = list(zip(source.sentences, exp)), [], "order"
    else:
        queues: dict[str, deque] = defaultdict(deque)
        for s in exp:
            queues[_key(s.tokens)].append(s)
        pairs = [(src, queues[_key(src.tokens)].popleft() if queues[_key(src.tokens)] else None)
                 for src in source.sentences]
        extra = [s for q in queues.values() for s in q]
        method = "text"
    for src, e in pairs:
        if e is not None:
            e.sent_id = e.sent_id or src.sent_id
            e.text = e.text or src.text
    return Match(pairs, extra, method)


def attach_source(doc: Document, source: Path | None) -> str | None:
    """Give doc's sentences ids and text from its source .conllu.

    source is a .conllu file, or a folder holding <document name>.conllu.
    Returns a note if no source file was found, else None.
    """
    if source is None:
        return None
    source = Path(source)
    src_file = source if source.is_file() else source / f"{doc.name}.conllu"
    if not src_file.is_file():
        return f"no source file {src_file}; {doc.name} keeps its own sentence ids"
    match_to_source(doc, read_source(src_file))
    return None
