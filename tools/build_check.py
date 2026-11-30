"""Build reports/cleaner_check.html: review lists a-g for the cleaned sentences.

Lists a-f are described in tools/lists.py. List g is 30 random sentences
(seed 42) from 2010-2013 and 30 from 2020-2025. Each item shows its
article's publish date and a link to the VOA page. The page embeds the Noto
Sans Khmer font when it is installed, so Khmer displays correctly.

Example (run from the repository root):

    python tools/build_check.py
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lists import NAMES, ROOT, SENTENCES, read_sentences, review_lists  # noqa: E402

RAW = ROOT / "data/raw/voa_khmer/voa_khmer_v1.jsonl"
OUT = ROOT / "reports/cleaner_check.html"
TARGETS = {"a": 0.005, "b": 0.005}  # share of sentences
NOTES = {
    "a": "Last mark is not ។ ៕ ៚ ? ! (a closing quote or bracket after it is allowed).",
    "d": "May contain glued headings.",
    "e": "Likely boilerplate.",
    "f": "Share of A-Z letters among non-space characters.",
}
FONT_NAMES = ("NotoSansKhmer-Regular.ttf",)
FONT_DIRS = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts",
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path.home() / ".local/share/fonts",
    Path("/usr/share/fonts/truetype/noto"),
    Path("/Library/Fonts"),
)


def font_face() -> str:
    """@font-face rule with Noto Sans Khmer embedded, or "" if not installed."""
    for folder in FONT_DIRS:
        for name in FONT_NAMES:
            path = folder / name
            if path.is_file():
                data = base64.b64encode(path.read_bytes()).decode()
                return ('@font-face { font-family: "Noto Sans Khmer"; '
                        f'src: url(data:font/ttf;base64,{data}) format("truetype"); }}')
    return ""


def build(sentences_path: Path, raw_path: Path) -> tuple[str, dict[str, int]]:
    articles = {}
    with raw_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                articles[str(record["id"])] = record
    rows = read_sentences(sentences_path)
    texts = [r["text"] for r in rows]
    first_use = {}  # text -> (article id, date, url)
    for r in rows:
        article = articles.get(r["doc_id"], {})
        first_use.setdefault(r["text"], (
            r["doc_id"], (article.get("publication_date") or "")[:10], article.get("url", ""),
        ))
    lists = review_lists(texts)
    repeats = Counter(texts)
    total = len(texts)

    def year(r: dict) -> str:
        return (articles.get(r["doc_id"], {}).get("publication_date") or "")[:4]

    old = [r for r in rows if "2010" <= year(r) <= "2013"]
    new = [r for r in rows if "2020" <= year(r) <= "2025"]
    g_old = [r["text"] for r in random.Random(42).sample(old, min(30, len(old)))]
    g_new = [r["text"] for r in random.Random(42).sample(new, min(30, len(new)))]

    e = html.escape

    def items(found: list[str], show_count: bool = False) -> str:
        if not found:
            return '<p class="m">None.</p>'
        out = []
        for text in found:
            doc, date, url = first_use[text]
            extra = f' · <b>×{repeats[text]}</b>' if show_count else ""
            out.append(
                f'<li><div>{e(text)}</div><div class="m">{date} · '
                f'<a href="{e(url)}" target="_blank" rel="noopener">{e(doc)}</a> · '
                f'{len(text)} chars{extra}</div></li>'
            )
        return "<ol>" + "".join(out) + "</ol>"

    summary, blocks = [], []
    for key, name in NAMES.items():
        found = lists[key]
        if key == "d":
            found = sorted(found, key=len, reverse=True)
        share = len(found) / total
        target = ""
        if key in TARGETS:
            met = "met" if share < TARGETS[key] else "<b>not met</b>"
            target = f"target &lt; {TARGETS[key]:.1%}: {met}"
        summary.append(
            f'<tr><td>{key}</td><td>{e(name)}</td><td class="num">{len(found):,}</td>'
            f'<td class="num">{share:.2%}</td><td>{target}</td></tr>'
        )
        note = f'<p class="m">{e(NOTES[key])}</p>' if key in NOTES else ""
        blocks.append(
            f'<section id="{key}"><h2>{key}. {e(name)} <span class="m">{len(found):,}</span></h2>{note}'
            f'<details{" open" if len(found) <= 120 else ""}><summary>Show list</summary>'
            f'{items(found, key == "e")}</details></section>'
        )

    page = f"""<!DOCTYPE html>
<html lang="km"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cleaner check</title>
<style>
{font_face()}
:root {{ --page:#f9f9f9; --surface:#fff; --ink:#191919; --ink-2:#666; --line:#e7e7e7; --link:#1b64be; }}
@media (prefers-color-scheme: dark) {{ :root {{ --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink-2:#9c9c9c; --line:#303030; --link:#6aabf1; }} }}
body {{ margin:0; background:var(--page); color:var(--ink); font-family:"Noto Sans Khmer",system-ui,sans-serif; line-height:1.8; }}
main {{ max-width:1100px; margin:0 auto; padding:24px 16px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:17px; margin:0 0 4px; }}
section {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:16px 20px; margin:16px 0; }}
table {{ border-collapse:collapse; width:100%; background:var(--surface); }}
td, th {{ text-align:left; padding:4px 10px; border-bottom:1px solid var(--line); }}
.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.m {{ color:var(--ink-2); font-size:13px; font-weight:400; }}
ol {{ padding-left:32px; margin:8px 0 0; }} li {{ margin-bottom:10px; }}
a {{ color:var(--link); }} summary {{ cursor:pointer; color:var(--ink-2); font-size:13px; }}
</style></head><body><main>
<h1>Cleaner check</h1>
<p class="m">{total:,} sentences in {e(sentences_path.name)}, from {len(articles)} articles.
Each item shows the publish date and the article (links to VOA).</p>
<table><tr><th></th><th>List</th><th class="num">Count</th><th class="num">Share</th><th></th></tr>{"".join(summary)}</table>
{"".join(blocks)}
<section id="g"><h2>g. 30 random sentences (seed 42) from 2010–2013 <span class="m">of {len(old):,}</span></h2>{items(g_old)}</section>
<section><h2>g. 30 random sentences (seed 42) from 2020–2025 <span class="m">of {len(new):,}</span></h2>{items(g_new)}</section>
</main></body></html>"""
    return page, {key: len(found) for key, found in lists.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=SENTENCES)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    page, counts = build(args.input, args.raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"{args.out}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
