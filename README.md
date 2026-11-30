# KhmerAnnotate-Tools

Tools for building a Khmer named-entity recognition (NER) dataset with the
labels `PER` (person), `LOC` (location), and `ORG` (organisation).

The planned pipeline is:

```text
collector/ -> cleaner/ -> annotate -> checker/ -> baseline/
raw text      Unicode      label       QA and     XLM-R NER
              cleanup      entities    agreement  model
```

## Project status

| Folder | Purpose | Status |
|---|---|---|
| `collector/` | Collect Khmer news text from VOA Khmer | Ready (500 raw articles collected) |
| `cleaner/` | Clean hidden characters, fix Khmer typing order and vowel encoding, split sentences | In progress (word splitting not done yet) |
| `guidelines/` | Khmer annotation rulebook | Planned |
| `checker/` | Flag annotation mistakes and measure agreement | Planned |
| `baseline/` | Baseline XLM-RoBERTa model | Planned |
| `data/` | Local raw and processed data (not committed) | Shared on Hugging Face |

## Data source

All text comes from **VOA Khmer** (khmer.voanews.com). Text produced by VOA
is in the public domain; credit "VOA Khmer". Stories from wire services (AP,
Reuters, AFP) are not public domain and are skipped by the collector.

## How we annotate

Each article is split into sentences, and each sentence is annotated word by
word with `PER`, `LOC`, `ORG` or no label. Khmer is written without spaces
between words, so the text must also be split into words before annotation.
That step is not built yet.

`CLAUDE.md` holds the current state of the project (what is done and what is
still open) and is updated after each piece of work.

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Optionally set a contact address used in collector user agents:

```text
KHMERANNOTATE_CONTACT_EMAIL=your-team@example.com
```

## Get the shared raw data (team members)

The raw articles live in a private Hugging Face dataset,
[`KhmerAnnotate/khmer-ner-raw`](https://huggingface.co/datasets/KhmerAnnotate/khmer-ner-raw).
Ask the project lead for an invite to the `KhmerAnnotate` organisation, then:

```powershell
pip install huggingface_hub
hf auth login        # choose "Log in with your browser" and grant access to KhmerAnnotate
hf download KhmerAnnotate/khmer-ner-raw --repo-type dataset --include "voa_khmer/*" --local-dir data/raw
hf download KhmerAnnotate/khmer-ner-raw --repo-type dataset --include "processed/*" --local-dir data
```

This puts the files where the scripts expect them:

| File | Contents |
|---|---|
| `data/raw/voa_khmer/voa_khmer_500.jsonl` | 500 VOA Khmer news articles (2010–2025) |
| `data/processed/voa_khmer_500_sentences.jsonl` | The same articles cleaned and split into 11,263 sentences |

To upload new or updated files (needs write access):

```powershell
hf upload KhmerAnnotate/khmer-ner-raw data/raw/voa_khmer voa_khmer --repo-type dataset --include "*.jsonl"
hf upload KhmerAnnotate/khmer-ner-raw data/processed processed --repo-type dataset --include "*.jsonl"
```

**MSYS2 Python note:** `pip install huggingface_hub` fails there because its
optional `hf-xet` dependency cannot be built. Install it without that part:

```powershell
pip install --no-deps huggingface_hub
pip install click filelock fsspec httpx2 packaging pyyaml tqdm typing-extensions
```

On MSYS2 the `hf` command is in `.venv\bin\hf.exe`.

## Collect VOA Khmer news

The VOA collector checks `robots.txt`, waits between requests, and appends
only URLs that are not already saved. It skips AP/Reuters/AFP material: a
wire story (agency name in the author or the start of the text), or an
article whose last paragraphs name AP, AFP or Reuters (for example "some
information in this report is from AP and Reuters"). It also skips articles
that are not in Khmer: the "VOA Khmer in English" section, and any article
whose text is less than 50% Khmer characters. Each saved article has a
`section` field (for example politics or health), taken from the page.

VOA Khmer stopped publishing on 15 March 2025, so category pages only show a
limited set of old articles. Use `--source sitemap` to collect more.

```bash
# Articles from category pages
python collector/voa_khmer_scraper.py --max 50

# A larger collection using sitemaps (recommended)
python collector/voa_khmer_scraper.py --source sitemap --max 500 --delay 3

# Replace the existing JSONL instead of resuming it
python collector/voa_khmer_scraper.py --overwrite --max 50
```

Output: `data/raw/voa_khmer/voa_khmer_500.jsonl` (change it with `--out`).

### Spread articles across years and sections

`--spread` reads all of VOA Khmer's archive sitemaps (about 72,000 articles,
2002–2025) and picks articles spread evenly over time, in a fixed random
order set by `--seed`. These limits decide what is saved:

| Option | Meaning |
|---|---|
| `--min-year 2010` | Skip articles published before 2010 |
| `--max-per-year 40` | Save at most 40 articles per year |
| `--max-per-section 80` | Save at most 80 articles per section |
| `--exclude FILE ...` | Do not save URLs that are already in these files |
| `--favour-economy` | Try economy/business links (found by words in the URL, such as "trade" or "garment") more often: about 25% of tried links (`--favour-share`) |

```powershell
python collector/voa_khmer_scraper.py --spread --max 500 --min-year 2010 `
  --max-per-year 40 --max-per-section 80 --seed 42 `
  --out data/raw/voa_khmer/voa_khmer_500.jsonl
```

Articles already in the `--out` file count towards the limits, so a stopped
run can be started again with the same command. Saved articles that are not
in Khmer do not count. `--max` is the number of new articles to save in this
run.

To list saved articles that the wire check would now skip (nothing is
changed):

```powershell
python collector/check_wire_credits.py data/raw/voa_khmer/voa_khmer_500.jsonl
```

VOA-produced text is public domain, but third-party wire material is not. The
automatic filter is a safeguard, not a legal guarantee; review records before
publishing a dataset.

## Clean the text and split it into sentences

`cleaner/clean_text.py` reads the raw article files and writes one sentence
per line, ready for annotation.

```bash
# Clean every data/raw/*/*.jsonl file
python cleaner/clean_text.py

# Clean one file
python cleaner/clean_text.py --input data/raw/voa_khmer/voa_khmer_500.jsonl

# Keep zero-width spaces as word-boundary hints
python cleaner/clean_text.py --keep-zwsp
```

Output: `data/processed/<name>_sentences.jsonl`, for example
`data/processed/voa_khmer_500_sentences.jsonl`.

What it does:

1. Applies Unicode NFC normalisation.
2. Removes hidden characters: zero-width spaces, byte-order marks, soft
   hyphens, direction marks and control characters. Zero-width joiners and
   non-joiners are kept only between two Khmer characters, where they change
   how the text is drawn.
3. Turns unusual spaces (no-break, thin, tabs, ...) into a normal space and
   collapses repeated spaces.
4. Fixes Khmer vowel encoding: a vowel typed as two parts (`េ` + `ី` for
   `ើ`, `េ` + `ា` for `ោ`) becomes the single correct character, and
   deprecated characters are replaced.
5. Fixes Khmer typing order: the marks of each syllable are put in the
   standard order (subscripts, register shifter, vowel, final signs), and a
   mark typed twice in a row is kept once. Subscript `ដ` and subscript `ត`
   look identical, so they are stored as `្ត`, except after `ណ` (`ណ្ដ`).
   After this, words that look the same are stored the same way.
6. Splits each paragraph into sentences at `។`, `៕`, `៚`, `?` and `!`. The
   abbreviation `។ល។` and Latin full stops do not end a sentence.
7. Drops sentences with fewer than 10 Khmer characters (`--min-khmer`), such
   as English-only lines.

The script prints how many of each fix it made.

Each output line has `id` (`<file>-<article id>-<sentence number>`), `doc_id`,
`sentence_index`, `text`, the article's `source`, `url`, `title`, `licence`
and `attribution` (when present), and `changed: true`.

Not done yet:

- Splitting sentences into words. Zero-width spaces in the raw text can mark
  word boundaries, so use `--keep-zwsp` if you need them.
- The output still contains some lines that are not sentences (headings, date
  lines, "source:" captions) and some repeated sentences.
- The subscript `ដ`/`ត` rule has not been checked against a reference yet.
  Review it before relying on the output.

Run the tests with `python -m unittest discover -s tests -t .`.

## How the v1 data was made

These are the exact steps behind `voa_khmer_500.jsonl` (500 articles) and
`voa_khmer_500_sentences.jsonl` (11,263 sentences). Run them from the
repository root. The old 200-article file `voa_khmer.jsonl` is used only as
an `--exclude` list; it now lives in `../khmerannotate_archive/`.

```powershell
$env:PYTHONIOENCODING = "utf-8"
$old = "../khmerannotate_archive/data/raw/voa_khmer/voa_khmer.jsonl"

# 1. First run: 500 articles (seed 42)
.venv\Scripts\python.exe collector/voa_khmer_scraper.py --spread --max 500 --min-year 2010 `
  --max-per-year 40 --max-per-section 80 --seed 42 `
  --exclude $old --out data/raw/voa_khmer/voa_khmer_500.jsonl

# 2. Top-up: 82 more articles (seed 43, favour economy stories)
.venv\Scripts\python.exe collector/voa_khmer_scraper.py --spread --favour-economy --max 82 `
  --min-year 2010 --max-per-year 40 --max-per-section 80 --seed 43 `
  --exclude $old --out data/raw/voa_khmer/voa_khmer_500.jsonl

# 3. Move non-Khmer articles out; keep at most 500 (582 -> 500)
.venv\Scripts\python.exe collector/finalise_raw.py data/raw/voa_khmer/voa_khmer_500.jsonl `
  --removed ../khmerannotate_archive/data/raw/voa_khmer/voa_khmer_500_non_khmer.jsonl `
  --keep 500 --seed 42

# 4. Clean and split into sentences
.venv\Scripts\python.exe cleaner/clean_text.py --input data/raw/voa_khmer/voa_khmer_500.jsonl
```

Notes:

- Step 1 ran before the scraper had its Khmer-only check, so it saved 80
  articles from "VOA Khmer in English" and 2 that are under 50% Khmer. The
  scraper now skips these, so a new run of steps 1-2 saves only Khmer
  articles and step 3 has nothing to move (it is kept as a safety check).
- `finalise_raw.py` never deletes: moved articles are appended to the
  `--removed` file. If more than `--keep` Khmer articles remain, it picks
  them at random with `--seed` and keeps their original order.
- A new run depends on the VOA website staying the same. The files on
  Hugging Face are the reference copy.

## JSONL format

Each line is one UTF-8 JSON object. Core fields are:

```json
{
  "source": "VOA Khmer",
  "id": "123456",
  "url": "https://example.org/article",
  "title": "...",
  "text": "...",
  "publication_date": "...",
  "licence": "...",
  "access_date": "2026-11-11"
}
```

Source-specific records may also contain `paragraphs` or `author`.

## Licence

The code is MIT-licensed (see `LICENSE`). Collected text keeps the licence and
rights of its original publisher and is not covered by the repository's MIT
licence. The `data/` directory is therefore excluded from Git.
