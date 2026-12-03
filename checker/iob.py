"""IOB2 helpers: turn tags into spans and find broken tag sequences."""

from __future__ import annotations

from dataclasses import dataclass

LABELS = ("PER", "LOC", "ORG")


@dataclass(frozen=True)
class Span:
    """Tokens start..end-1 of one sentence carry this label."""

    start: int
    end: int
    label: str

    def text(self, tokens: list[str], sep: str = " ") -> str:
        return sep.join(tokens[self.start:self.end])


def split_tag(tag: str) -> tuple[str, str]:
    """('B'|'I'|'O'|'?', label). '?' means the tag is not IOB at all."""
    if tag == "O":
        return "O", ""
    if len(tag) > 2 and tag[1] == "-" and tag[0] in "BI":
        return tag[0], tag[2:]
    return "?", tag


def spans(tags: list[str]) -> list[Span]:
    """Spans from IOB2 tags. Lenient: an I- tag that does not continue a span
    of the same label starts a new span (validate with iob2_problems)."""
    out: list[Span] = []
    start, label = None, None
    for i, tag in enumerate(tags + ["O"]):
        prefix, lab = split_tag(tag)
        continues = prefix == "I" and label == lab and start is not None
        if start is not None and not continues:
            out.append(Span(start, i, label))
            start, label = None, None
        if prefix in ("B", "I") and not continues:
            start, label = i, lab
    return out


def iob2_problems(tags: list[str], labels=LABELS) -> list[tuple[int, str]]:
    """(token position, message) for every broken tag."""
    problems = []
    previous = "O"
    for i, tag in enumerate(tags):
        prefix, lab = split_tag(tag)
        if prefix == "?":
            problems.append((i, f"not an IOB2 tag: {tag!r}"))
        elif prefix != "O" and lab not in labels:
            problems.append((i, f"label outside {'/'.join(labels)}: {lab!r}"))
        if prefix == "I":
            p_prefix, p_lab = split_tag(previous)
            if p_prefix not in ("B", "I"):
                problems.append((i, f"I-{lab} without B-{lab} before it"))
            elif p_lab != lab:
                problems.append((i, f"I-{lab} follows {previous}"))
        previous = tag
    return problems
