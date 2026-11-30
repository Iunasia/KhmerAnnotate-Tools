"""Split sample sentences into words with khmercut (neural model).

Reads data/samples/pilot.jsonl and main.jsonl and writes pilot_tokens.jsonl
and main_tokens.jsonl next to them. Every input field is kept; two are added:

    tokens       the words, without spaces
    space_after  for each word, true if a space follows it in the text

After khmercut, two fixes are applied: the punctuation marks ។ ៕ ? ! « » " ( )
៖ are always their own token (split off any word they are glued to), and
digit tokens that follow each other with no space are joined (០០ + ៣ -> ០០៣).

The original text must come back exactly from
"".join(t + (" " if s else "") for t, s in zip(tokens, space_after)).
Sentences where it does not are reported and the script exits with code 1.

Run it with the segmentation environment (.venv-seg, see README), in UTF-8
mode, from the repository root:

    $env:PYTHONUTF8 = "1"
    .venv-seg\\Scripts\\python.exe tools/segment.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data/samples"


def align(text: str, words: list[str]) -> tuple[list[str], list[bool]] | None:
    """Words without spaces and their space_after flags, or None if they do
    not rebuild the text exactly (only single spaces may sit between words)."""
    tokens: list[str] = []
    space_after: list[bool] = []
    pos = 0
    for word in words:
        if not word.strip():
            continue
        if word != word.strip() or not text.startswith(word, pos):
            return None
        tokens.append(word)
        pos += len(word)
        if text.startswith(" ", pos):
            space_after.append(True)
            pos += 1
        else:
            space_after.append(False)
    if pos != len(text) or (space_after and space_after[-1] and pos == len(text)):
        return None
    return tokens, space_after


# Punctuation that is always its own token (each mark separately).
PUNCTUATION = set("។៕?!«»\"()៖")  # ។ ៕ ? ! « » " ( ) ៖
_DIGITS_RE = re.compile("[0-9០-៩]+")  # ASCII and Khmer digits


def split_punctuation(tokens: list[str], space_after: list[bool]) -> tuple[list[str], list[bool], int]:
    """Split every punctuation mark off the token it is glued to.

    Returns the new tokens and flags, and how many tokens were split.
    """
    out_tokens: list[str] = []
    out_space: list[bool] = []
    changed = 0
    for token, space in zip(tokens, space_after):
        pieces: list[str] = []
        for char in token:
            if char in PUNCTUATION or not pieces or pieces[-1][-1] in PUNCTUATION:
                pieces.append(char)
            else:
                pieces[-1] += char
        if len(pieces) > 1:
            changed += 1
        out_tokens += pieces
        out_space += [False] * (len(pieces) - 1) + [space]
    return out_tokens, out_space, changed


def join_digits(tokens: list[str], space_after: list[bool]) -> tuple[list[str], list[bool], int]:
    """Join digit tokens that follow each other with no space (០០ + ៣ -> ០០៣).

    Returns the new tokens and flags, and how many joins were made.
    """
    out_tokens: list[str] = []
    out_space: list[bool] = []
    joined = 0
    for token, space in zip(tokens, space_after):
        if (out_tokens and not out_space[-1] and _DIGITS_RE.fullmatch(out_tokens[-1])
                and _DIGITS_RE.fullmatch(token)):
            out_tokens[-1] += token
            out_space[-1] = space
            joined += 1
        else:
            out_tokens.append(token)
            out_space.append(space)
    return out_tokens, out_space, joined


def rebuild(tokens: list[str], space_after: list[bool]) -> str:
    return "".join(t + (" " if s else "") for t, s in zip(tokens, space_after))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=["pilot", "main"],
                        help="sample names in data/samples (default: pilot main)")
    parser.add_argument("--dir", type=Path, default=SAMPLES)
    args = parser.parse_args(argv)

    if sys.flags.utf8_mode == 0:
        print("Run with PYTHONUTF8=1 (khmercut.nn crashes on Windows otherwise).", file=sys.stderr)
        return 2
    import khmercut
    import khmercut.nn

    print(f"khmercut {getattr(khmercut, '__version__', '0.2.0')} (neural model)")
    failed = 0
    for name in args.names:
        source = args.dir / f"{name}.jsonl"
        target = args.dir / f"{name}_tokens.jsonl"
        rows = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
        start = time.perf_counter()
        counts: list[int] = []
        bad: list[str] = []
        split_total = joined_total = 0
        with target.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                result = align(row["text"], khmercut.nn.tokenize(row["text"]))
                if result is None:
                    bad.append(row["id"])
                    continue
                tokens, space_after, split = split_punctuation(*result)
                tokens, space_after, joined = join_digits(tokens, space_after)
                if rebuild(tokens, space_after) != row["text"]:
                    bad.append(row["id"])
                    continue
                split_total += split
                joined_total += joined
                row["tokens"], row["space_after"] = tokens, space_after
                counts.append(len(row["tokens"]))
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        seconds = time.perf_counter() - start
        failed += len(bad)
        print(f"{target}: {len(counts)} of {len(rows)} sentences in {seconds:.1f} s; tokens per sentence: "
              f"mean {statistics.mean(counts):.1f}, median {statistics.median(counts):g}, "
              f"min {min(counts)}, max {max(counts)}; not rebuilt exactly: {len(bad)}")
        print(f"  punctuation split off {split_total} tokens; {joined_total} digit tokens joined")
        for sentence_id in bad:
            print(f"  NOT REBUILT: {sentence_id}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
