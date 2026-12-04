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
| `collector/` | Collect Khmer news text from VOA Khmer | Ready (484 raw articles collected) |
| `cleaner/` | Clean hidden characters, fix Khmer typing order and vowel encoding, split sentences | Ready (words are split by `tools/segment.py`) |
| `guidelines/` | Khmer annotation rulebook | v2 is current (`annotation_guideline_v2.md`); v1 is kept only as the pre-pilot history |
| `checker/` | Flag annotation mistakes and measure agreement | Ready (see "Check annotations") |
| `baseline/` | Baseline XLM-RoBERTa NER model (TSV 3 / CoNLL-2002 train, eval, charts, HTML report) | Ready (see "Baseline XLM-R model") |
| `data/` | Local raw and processed data (not committed) | Shared on Hugging Face |

## Data source

All text comes from **VOA Khmer** (khmer.voanews.com). Text produced by VOA
is in the public domain; credit "VOA Khmer". Stories from wire services (AP,
Reuters, AFP) are not public domain and are skipped by the collector.

## How we annotate

Each article is split into sentences, and each sentence is annotated word by
word with `PER`, `LOC`, `ORG` or no label. Khmer is written without spaces
between words, so the sentences are first split into words with
`tools/segment.py` (see "Pick sentences and prepare them for INCEpTION").

Follow the current guideline, `guidelines/annotation_guideline_v2.md`. The
older `annotation_guideline_v1.md` is kept only as a record of the rules used
before the pilot.

`CLAUDE.md` holds the current state of the project (what is done and what is
still open) and is updated after each piece of work.

## Annotation plan

### Pilot (done)

Thearith and Rathana each labelled the same 60 pilot sentences. Span-level F1
was 0.64 (PER 0.86, LOC 0.58, ORG 0.51) and token-level Cohen's kappa was
0.76. Their disagreements led to guideline v2.

### Main set

2,000 sentences in 40 files of 50 sentences (`main_01` … `main_40`).
36 files are labelled by one person. Files 37–40 are labelled by two people
each, so that agreement can be measured.

| Annotator | Own files | Double-labelled files |
|---|---|---|
| Thearith | main_01–06 | 37, 40 |
| Darren | main_07–12 | 38, 39 |
| Rathana | main_13–18 | 39 |
| Sivming | main_19–24 | 38 |
| Sousdey | main_25–30 | 40 |
| Meas | main_31–36 | 37 |

This split was made by hand. It is not the default split from
`checker/plan_assignments.py`.

### Steps

1. **Warm-up.** Label the first 10 sentences of your first file. The lead
   checks them before you go on.
2. **Main labelling** in INCEpTION.
3. **Export** each finished file as **WebAnno TSV 3**. (INCEpTION's CoNLL-U
   export has no named-entity labels, so do not use it.)
4. **Label checker** on all files (`checker/label_checker.py`).
5. **Agreement** on the double-labelled files 37–40 (`checker/agreement.py`).
6. **Curation** of the disagreements by the guideline lead.
7. **Freeze dataset v1**, split 80/10/10 by article.
8. **XLM-R baseline** (`baseline/`, trained on Google Colab).

When you are not sure about a label, make your best guess and move on.
Quality is checked after export (steps 4–6).

### Tool

INCEpTION 42.5 runs on the team's cloud server, which you reach over
Tailscale. The server address is shared privately in the team chat.

### Dates

| Date | What |
|---|---|
| Mon 7 Dec 2026 | Labelling deadline |
| Fri 11 Dec 2026 | Documents due |
| Wed 16 Dec 2026 | Final presentation |

`data/`, `reports/` and `exports/` are not committed (see `.gitignore`).
They hold real sentences and annotations, so keep them out of Git.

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

Word segmentation uses a second environment, `.venv-seg`; see
"Pick sentences and prepare them for INCEpTION" below.

Before you collect, set the team's contact address. The collector sends it
in its user agent so that site owners can reach us. Without it, the
placeholder `khmerannotate-research@example.com` is sent. Do not write a real
address into the code; this repository is public.

```powershell
# Windows PowerShell (this session only)
$env:KHMERANNOTATE_CONTACT_EMAIL = "your-team@example.com"
```

```bash
# macOS / Linux
export KHMERANNOTATE_CONTACT_EMAIL=your-team@example.com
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

### Data versions

Each data version is tagged with the same name on Hugging Face and on GitHub
(the code that made it).

| Version | Change |
|---|---|
| `data-v1.1` (current) | Fixes 3 typos in the sentences file: a space after the subscript sign `្` that split a syllable in two. Same 484 articles and 10,476 sentences. |
| `data-v1` | 484 articles, 10,476 sentences. |

The commands above get the latest files. To get one fixed version, add
`--revision` with its tag:

```powershell
hf download KhmerAnnotate/khmer-ner-raw --repo-type dataset --revision data-v1.1 --include "voa_khmer/*" --local-dir data/raw
hf download KhmerAnnotate/khmer-ner-raw --repo-type dataset --revision data-v1.1 --include "processed/*" --local-dir data
```

This puts the files where the scripts expect them:

| File | Contents |
|---|---|
| `data/raw/voa_khmer/voa_khmer_v1.jsonl` | 484 VOA Khmer news articles (2010–2025) |
| `data/processed/voa_khmer_v1_sentences.jsonl` | The same articles cleaned and split into 10,476 sentences |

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
wire story (agency name in the author or the start of the text), an
article whose last paragraphs name AP, AFP or Reuters (for example "some
information in this report is from AP and Reuters"), or an article that
cites one of them as a source anywhere in the text (for example "according
to the AP report", "told the Associated Press" or "Reuters reported"). A
bare mention of the name is not enough. It also skips articles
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

Output: `data/raw/voa_khmer/voa_khmer_v1.jsonl` (change it with `--out`).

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
  --out data/raw/voa_khmer/voa_khmer_v1.jsonl
```

Articles already in the `--out` file count towards the limits, so a stopped
run can be started again with the same command. Saved articles that are not
in Khmer do not count. `--max` is the number of new articles to save in this
run.

To list saved articles that the wire check would now skip (nothing is
changed):

```powershell
python collector/check_wire_credits.py data/raw/voa_khmer/voa_khmer_v1.jsonl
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
python cleaner/clean_text.py --input data/raw/voa_khmer/voa_khmer_v1.jsonl

# Keep zero-width spaces as word-boundary hints
python cleaner/clean_text.py --keep-zwsp
```

Output: `data/processed/<name>_sentences.jsonl`, for example
`data/processed/voa_khmer_v1_sentences.jsonl`.

What it does:

1. Applies Unicode NFC normalisation.
2. Removes hidden characters: zero-width spaces, zero-width joiners,
   byte-order marks, soft hyphens, direction marks and control characters.
   Zero-width non-joiners are kept only between two Khmer characters, where
   they change how the text is drawn.
3. Turns unusual spaces (no-break, thin, tabs, ...) into a normal space and
   collapses repeated spaces.
4. Fixes Khmer vowel encoding: a vowel typed as two parts (`េ` + `ី` for
   `ើ`, `េ` + `ា` for `ោ`) becomes the single correct character, and
   deprecated characters are replaced.
5. Fixes Khmer typing order: a space right after the subscript sign `្` is
   removed (it splits one syllable in two), and the marks of each syllable
   are put in the standard order (subscripts, register shifter, vowel, final signs), and a
   mark typed twice in a row is kept once. Subscript `ដ` and subscript `ត`
   look identical, so they are stored as `្ត`, except after `ណ` (`ណ្ដ`).
   After this, words that look the same are stored the same way.
6. Removes VOA boilerplate: the call-in advert (phone, Facebook, e-mail),
   "No media source currently available", "listen to the full programme…៖"
   notices, translator credits (`ប្រែសម្រួលដោយ…`), bracketed bylines such as
   "(name, Hello VOA, city, date)", "I <name> report as follows:", and
   reporter sign-offs at the end of an article ("from <city>", "I <name>
   VOA", "audio", "ស.រ.អា.", "<name> reported additionally"). A last
   sentence ending with `៖` ("…as follows:") is dropped, because the audio
   or video it introduced is not in the text.
7. Joins lines that do not end a sentence: a line that does not end with
   `។ ៕ ៚ ? !` is joined to the next one, so a sentence broken over two
   lines, or "he said:" (`៖`) before a quote, stays whole. A short line
   (under 40 Khmer characters) that starts a paragraph is a heading and is
   not joined. In a hard-wrapped article (more than half of its lines do not
   end a sentence), every such line is joined.
8. Splits each paragraph into sentences at `។`, `៕`, `៚`, `?` and `!`. The
   abbreviation `។ល។` and Latin full stops do not end a sentence, and `?`
   or `!` inside a `«»` quote do not end it either (the sentence ends at the
   closing `»` and the next end mark). A sentence may end with a closing
   quote after its end mark, as in `។»`, `។”`, `?»` or `!»`.
9. Drops sentences with fewer than 10 Khmer characters (`--min-khmer`), such
   as English-only lines, and pieces that do not end with `។ ៕ ៚ ? !`
   (headings, captions, photo-gallery links). Every output line is a
   sentence.

The script prints how many of each fix it made.

Each output line has `id` (`<file>-<article id>-<sentence number>`), `doc_id`,
`sentence_index`, `text`, the article's `source`, `url`, `title`, `licence`
and `attribution` (when present), and `changed: true`.

Not done yet:

- The cleaner does not split sentences into words; `tools/segment.py` does
  that later (see below). Zero-width spaces in the raw text can mark word
  boundaries, so use `--keep-zwsp` if you need them.
- `។` inside a `«»` quote still ends a sentence, so a long quote becomes
  several sentences (for example `«…។` and `…»។`).
- The subscript `ដ`/`ត` rule has not been checked against a reference yet.
  Review it before relying on the output.

Run the tests with `python -m unittest discover -s tests -t .`.

### Check the cleaned output

`tools/lists.py` counts sentences that may need a look: no end mark,
ending with `៖`, under 20 Khmer characters, over 400 characters, repeated 3
or more times, and more than 30% Latin letters. `tools/build_check.py` puts
these lists, plus 30 random sentences from 2010–2013 and 30 from 2020–2025,
into `reports/cleaner_check.html` (not committed) so they can be read with
the Khmer font.

```powershell
python tools/lists.py              # counts
python tools/lists.py --show a     # print one list
python tools/build_check.py        # write reports/cleaner_check.html
```

## Pick sentences and prepare them for INCEpTION

These steps turn the cleaned sentences into files for the annotation tool
INCEpTION. All output goes to `data/samples/` (not committed).

### 1. Pick the sentences

```powershell
python tools/sample_sentences.py
```

It takes sentences of 20–400 characters, about 4 from every article (seed
42), 2,060 in all, and splits them into `pilot.jsonl` (60 sentences, each
from a different article) and `main.jsonl` (2,000). It prints the counts per
year and per section.

### 2. Split the sentences into words

Words are split with **khmercut**, neural model (Apache-2.0). It needs its own
environment, `.venv-seg`, made with the standard Windows Python (from
python.org or the Python install manager), not MSYS2 Python, because
onnxruntime only ships ready-made Windows packages. The versions are pinned in
`requirements-seg.txt`.

```powershell
# once: create the environment (use your standard Windows python.exe)
py -3.14 -m venv .venv-seg
.venv-seg\Scripts\python.exe -m pip install -r requirements-seg.txt

# every time: khmercut's neural model needs Python's UTF-8 mode on Windows
$env:PYTHONUTF8 = "1"
.venv-seg\Scripts\python.exe tools/segment.py
```

This writes `pilot_tokens.jsonl` and `main_tokens.jsonl`: every field is
kept, and two are added, `tokens` (the words) and `space_after` (true when a
space follows the word in the text). After khmercut it makes two fixes: the
punctuation marks `។ ៕ ? ! « » " ( ) ៖` are always their own token, and
digits written together are one token (`០០` + `៣` → `០០៣`). The script checks
that the words give back the original sentence exactly, and stops with an
error if one does not.

### 3. Make the INCEpTION files

```powershell
python tools/to_inception.py
```

This writes `data/samples/inception/`: `pilot.conllu` (all 60 pilot
sentences), `main_01.conllu` … `main_40.conllu` (50 sentences each) and
`manifest.jsonl` (file, position, sentence id, article, URL, date and
section for every sentence).

The files are in **CoNLL-U** format. In INCEpTION, import them with the
format "CoNLL-U". INCEpTION then keeps our words exactly (one word per line,
no new splitting), does not add spaces inside Khmer text (`SpaceAfter=No`),
and keeps each sentence's id (`# sent_id = voa_khmer_v1-…`). This was tested
with INCEpTION 42.1's own CoNLL-U reader, and the pilot was labelled this way
in INCEpTION 42.5. The plain-text "pretokenized" format was not used: it puts
a space between every two words and cannot carry a sentence id.

CoNLL-U is only the **import** format. Export the labelled files as **WebAnno
TSV 3**: INCEpTION's CoNLL-U export has no named-entity labels.

## Check annotations (checker/)

Tools for the annotation round in INCEpTION. Run them from the repository
root with `.venv\Scripts\python.exe` (shown as `python` below). Each tool
has `--help`. Reports go to `reports/` (not committed); the terminal shows
Khmer as code points, so read the CSV files for the Khmer text.

**Which export format.** In INCEpTION, export the annotated documents as
**WebAnno TSV 3** only. It keeps each sentence's id. Do not use CoNLL-U:
INCEpTION's CoNLL-U export does not contain named entities (checked with
INCEpTION's own exporter). For files made some other way, the tools can also
read CoNLL 2002 (no ids; sentences are matched to the source file by order or
text) and CoNLL-U files that have the tag in MISC (`NER=B-PER`) or in an 11th
column. Every tool stops with an error if a file has no NER labels.

All tools read single files or folders. In a folder, files are matched by
name up to the first dot, so `main_01.conllu.tsv` belongs to
`data/samples/inception/main_01.conllu`.

### Validate an export

Compares an export with the `.conllu` file that was imported: missing or
extra sentences, token differences, broken IOB2 (`I-` without `B-`) and
labels other than PER, LOC, ORG. Exit code 1 if anything is wrong.

```powershell
python checker/validate_export.py exports/ann1/main_01.tsv --source data/samples/inception/main_01.conllu --csv reports/validate_main_01.csv
```

### Agreement between two annotators

Span-level precision, recall and F1 per label (exact match, annotator A as
reference) and token-level Cohen's kappa. Writes `disagreements.csv` for the
guideline lead: one row per disagreement with the sentence, both
annotators' spans and a type (missed, extra, boundary, label).

```powershell
python checker/agreement.py exports/ann1/main_06.tsv exports/ann2/main_06.tsv --names Dara Sophea
python checker/agreement.py exports/ann1 exports/ann2 --source data/samples/inception --out reports/disagreements.csv
```

### Check labels against the guideline

Flags PER spans that start with a title (លោក, ឯកឧត្តម, …), LOC spans that
start with a location type word (ខេត្ត, ប្រទេស, …; except ទន្លេសាប), ORG
spans with an organization type word (ក្រសួង, គណបក្ស, …) just outside, spans
with quotes or punctuation at their edges, and strings labelled differently
in different places (for review only). The word lists are in
`checker/label_rules.toml`; the guideline lead can edit them.

```powershell
python checker/label_checker.py exports/ann1 exports/ann2 --source data/samples/inception --out reports/label_check.csv
```

### Plan the assignments

Splits `main_01` … `main_40` over the annotators: 4 files are labelled by
two annotators (each with a different pair), the other 36 by one annotator
each (6 per person with 6 annotators). Writes `reports/assignments.csv` and
prints a table.

The team did **not** use this script's default split for the main set. The
split was made by hand; see "Annotation plan" above for the one in use.

```powershell
python checker/plan_assignments.py --annotators Dara Sophea Vanna Kosal Sreyna Piseth
```

### Dataset statistics

Sentences, tokens, entities per label and average span length (in tokens),
for the report. Run it on one annotation per sentence (the final files).

```powershell
python checker/dataset_stats.py exports/final --by-file --json reports/dataset_stats.json
```

The tests use small synthetic files in `tests/fixtures/checker/` (made with
INCEpTION's own exporters; no real data).

## Baseline XLM-R model (baseline/)

Fine-tunes `xlm-roberta-base` (or `microsoft/mdeberta-v3-base`) on the frozen
dataset v1: the curated WebAnno TSV 3 exports, split 80/10/10 by article.
Training runs on Google Colab. The scripts read **WebAnno TSV 3** (`.tsv`, the
team's export format), and also **CoNLL-2002** (`.conll`, with
`--source data/samples/inception` to keep article IDs), **CoNLL-U** with NER
tags, or **JSONL** for files made some other way, as single files or whole
folders.

```powershell
# 1. Validate labels and build leak-free 80/10/10 article splits locally (no PyTorch needed)
python baseline/train_xlmr.py --input exports/final --output-dir outputs/xlmr_baseline --dry-run

# 2. Train on a GPU (e.g. Google Colab T4)
pip install -r baseline/requirements-baseline.txt
python baseline/train_xlmr.py --input exports/final --output-dir outputs/xlmr_baseline --epochs 8 --seed 42

# 3. Generate metrics.json, UTF-8 Khmer error_report.html, and 4x 300-DPI PNG charts
python baseline/evaluate.py --predictions outputs/xlmr_baseline/test_predictions.conll --history outputs/xlmr_baseline/training_history.json --output-dir outputs/xlmr_baseline/eval
```

See `baseline/README.md` for all options (`--model-name`, `--source`,
`predict.py`).

## How the v1 data was made

These are the exact steps behind `voa_khmer_v1.jsonl` (484 articles) and
`voa_khmer_v1_sentences.jsonl` (10,476 sentences). Run them from the
repository root. The old 200-article file `voa_khmer.jsonl` is used only as
an `--exclude` list; it now lives in `../khmerannotate_archive/`.

```powershell
$env:PYTHONIOENCODING = "utf-8"
$old = "../khmerannotate_archive/data/raw/voa_khmer/voa_khmer.jsonl"

# 1. First run: 500 articles (seed 42)
.venv\Scripts\python.exe collector/voa_khmer_scraper.py --spread --max 500 --min-year 2010 `
  --max-per-year 40 --max-per-section 80 --seed 42 `
  --exclude $old --out data/raw/voa_khmer/voa_khmer_v1.jsonl

# 2. Top-up: 82 more articles (seed 43, favour economy stories)
.venv\Scripts\python.exe collector/voa_khmer_scraper.py --spread --favour-economy --max 82 `
  --min-year 2010 --max-per-year 40 --max-per-section 80 --seed 43 `
  --exclude $old --out data/raw/voa_khmer/voa_khmer_v1.jsonl

# 3. Move non-Khmer and wire articles out; keep at most 500 (582 -> 484)
.venv\Scripts\python.exe collector/finalise_raw.py data/raw/voa_khmer/voa_khmer_v1.jsonl `
  --removed ../khmerannotate_archive/data/raw/voa_khmer/voa_khmer_removed.jsonl `
  --keep 500 --seed 42

# 4. Clean and split into sentences
.venv\Scripts\python.exe cleaner/clean_text.py --input data/raw/voa_khmer/voa_khmer_v1.jsonl
```

Notes:

- Step 1 ran before the scraper had its Khmer-only check, so it saved 80
  articles from "VOA Khmer in English" and 2 that are under 50% Khmer.
  Steps 1-2 also ran before the check for agencies cited as a source, so
  they saved 16 articles that cite AP, AFP or Reuters. Step 3 moved all 98
  to the `--removed` file. The scraper now skips both kinds while
  collecting, so a new run of steps 1-2 would save other articles in their
  place and give a different set.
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
