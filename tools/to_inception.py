"""Write segmented sample sentences as CoNLL-U files for INCEpTION.

Reads data/samples/pilot_tokens.jsonl and main_tokens.jsonl (made by
tools/segment.py) and writes data/samples/inception/:

    pilot.conllu                    all pilot sentences in one document
    main_01.conllu ... main_40.conllu  50 main sentences per document
    manifest.jsonl                  one line per sentence: file, position,
                                    sentence id, article id, URL, date, section

Why CoNLL-U: INCEpTION imports it with DKPro Core's ConllUReader, which keeps
our tokens exactly (one token per line, no re-tokenising), honours
SpaceAfter=No (so no spaces are inserted into Khmer text) and reads
"# sent_id" into the sentence id; its ConllUWriter writes the id back on
export. The manifest is a second way back to each sentence if an id is lost.

Each sentence block:

    # sent_id = voa_khmer_v1-<article id>-<sentence number>
    # text = <the sentence>
    1<TAB><token><TAB>_<TAB>...<TAB>SpaceAfter=No

The last token of a sentence has no SpaceAfter=No, so sentences are separated
by a space in the document text.

Example (run from the repository root):

    python tools/to_inception.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data/samples"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sentence_block(row: dict) -> str:
    tokens, space_after = row["tokens"], row["space_after"]
    if any(c in t for t in tokens for c in "\t\n\r") or not all(tokens):
        raise ValueError(f"{row['id']}: a token is empty or contains a tab or newline")
    if "\n" in row["text"]:
        raise ValueError(f"{row['id']}: text contains a newline")
    lines = [f"# sent_id = {row['id']}", f"# text = {row['text']}"]
    last = len(tokens) - 1
    for i, (token, space) in enumerate(zip(tokens, space_after)):
        misc = "_" if space or i == last else "SpaceAfter=No"
        lines.append("\t".join([str(i + 1), token, "_", "_", "_", "_", "_", "_", "_", misc]))
    return "\n".join(lines) + "\n\n"


def read_conllu(path: Path) -> list[tuple[str, str]]:
    """(sent_id, text rebuilt from FORM and SpaceAfter) for each sentence."""
    out, sent_id, parts = [], None, []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith("# sent_id = "):
            sent_id = line[len("# sent_id = "):]
        elif line and not line.startswith("#"):
            cols = line.split("\t")
            parts.append(cols[1] + ("" if "SpaceAfter=No" in cols[9] else " "))
        elif not line and parts:
            out.append((sent_id, "".join(parts).rstrip(" ")))
            sent_id, parts = None, []
    return out


def write_document(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(sentence_block(row))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=SAMPLES)
    parser.add_argument("--per-document", type=int, default=50, help="main sentences per document (default 50)")
    args = parser.parse_args(argv)

    out_dir = args.dir / "inception"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.conllu"):
        old.unlink()
    documents: list[tuple[str, list[dict]]] = [("pilot.conllu", read_jsonl(args.dir / "pilot_tokens.jsonl"))]
    main_rows = read_jsonl(args.dir / "main_tokens.jsonl")
    size = args.per_document
    count = (len(main_rows) + size - 1) // size
    width = max(2, len(str(count)))
    for n in range(count):
        documents.append((f"main_{n + 1:0{width}d}.conllu", main_rows[n * size:(n + 1) * size]))

    manifest = []
    for name, rows in documents:
        path = out_dir / name
        write_document(path, rows)
        back = read_conllu(path)
        expected = [(r["id"], r["text"]) for r in rows]
        if back != expected:
            raise SystemExit(f"{path}: sentences do not read back exactly")
        for position, row in enumerate(rows, 1):
            manifest.append({"file": name, "position": position, "id": row["id"], "doc_id": row["doc_id"],
                             "url": row["url"], "date": row["date"], "section": row["section"]})
        print(f"{path.name}: {len(rows)} sentences, {sum(len(r['tokens']) for r in rows)} tokens")

    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for entry in manifest:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    ids = [m["id"] for m in manifest]
    print(f"{len(documents)} documents, {len(ids)} sentences ({len(set(ids))} unique ids); "
          f"every sentence read back exactly; manifest: {out_dir / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
