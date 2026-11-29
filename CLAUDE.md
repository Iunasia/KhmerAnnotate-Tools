# KhmerAnnotate-Tools

Tools for building a Khmer NER dataset (labels `PER`, `LOC`, `ORG`).
Pipeline: `collector/` -> `cleaner/` -> annotate -> `checker/` -> `baseline/`.
See `README.md` for usage of each script.

## How annotation works (decided by the team)

- Articles are split into sentences; annotation is done sentence by sentence.
- Within a sentence, labels are applied word by word. Khmer has no spaces
  between words, so a word-segmentation step is required (not built yet).

## Commands

- Python: use the venv directly, `.venv\Scripts\python.exe` (Python 3.14).
- Tests: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`
- Clean all raw data: `.venv\Scripts\python.exe cleaner/clean_text.py`
- Set `PYTHONIOENCODING=utf-8` when a script prints Khmer.

## Conventions

- `data/` is never committed (publisher licences). Raw data is shared through
  the private Hugging Face dataset `KhmerAnnotate/khmer-ner-raw`.
- RFA is not a source: its terms forbid automated collection. Do not re-add it.
- In source code, write invisible and combining-only characters as `\uXXXX`
  escapes, never as literal characters.
- Terminals cannot render Khmer correctly. Put Khmer output that a person
  must read into a file or HTML page, and show code points in the terminal.
- Write the README in plain, simple English.

## Current state (update this section after each piece of work)

Last updated: 2026-11-29

v1 uses VOA only. Wikipedia and ODC scrapers are kept on branch
future/other-sources (not used in v1).

Done:
- VOA collector (`collector/voa_khmer_scraper.py`). The Wikipedia and ODC
  collectors and their tests were removed from `main` (see above).
- VOA collector options: `--spread` (all archive sitemaps, articles spread
  over time by id, `--seed`), `--min-year`, `--max-per-year`,
  `--max-per-section`, `--exclude`. Saves a `section` field (JSON-LD
  `articleSection`). Wire check now also skips articles whose last 2
  paragraphs name AP/AFP/Reuters. Khmer-only check: skips the section
  "VOA Khmer in English" and articles with less than 50% Khmer characters
  (on resume, such saved articles do not count towards the limits).
  `--favour-economy` (+ `--favour-share`, default 0.25) tries URLs whose
  slug has economy words more often.
- Economy check (2026-11-29): the economy section (សេដ្ឋកិច្ច) is small, 6 of
  418 Khmer articles in the sample (about 1.4%). Economy/business stories are
  mostly filed under Cambodia/International/America. 3,177 of 71,916 archive
  URLs have an economy word in the slug; about 24 of 26 such sample articles
  were real economy/business stories.
- `collector/check_wire_credits.py` (read-only): 20 of the 200 articles in
  `voa_khmer.jsonl` fail the new wire check (none deleted).
- `cleaner/clean_text.py`: removes hidden characters, normalises spaces,
  fixes Khmer typing order and vowel encoding, removes repeated marks, stores
  subscript ដ/ត one way (`្ត`, except `្ដ` after `ណ`), splits sentences at
  `។ ៕ ៚ ? !`, drops sentences with fewer than 10 Khmer characters.
- Tests: `tests/test_collectors.py` (VOA), `tests/test_cleaner.py`
  (44 tests pass).
- Cleaner run on VOA: 200 articles -> 3,055 sentences.
  (Earlier runs on ODC and Wikipedia are not part of v1.)
- `huggingface_hub` installed in the venv; VOA and Wikipedia raw files
  downloaded from the Hugging Face dataset into `data/raw/`.

Open:
- The Hugging Face dataset also still holds the Wikipedia file (not v1).
- VOA wire check: the 20 articles in `voa_khmer.jsonl` that fail the new
  check are still in the file (team decides whether to drop them). About 16
  more mention an agency only in the middle of the text; not checked.
- Spread run done (`voa_khmer_500.jsonl`, 500 articles, 2010-2025, 32
  sections) and cleaned (`data/processed/voa_khmer_500_sentences.jsonl`,
  9,105 sentences). 80 articles are from the English-language section
  "VOA Khmer in English" and give 0 sentences (2 more Khmer-section pages
  are junk, under 50% Khmer). The scraper now skips these; a top-up run to
  ~500 Khmer articles is pending. 2010, 2011 and 2013 have few articles
  (5, 2, 5).
- Splitter: it splits at `?` and `!` even inside «» quotes, so the rest of
  the sentence becomes a separate fragment (30 sentences in
  `voa_khmer_500_sentences.jsonl` end in `?`/`!` with a `«` still open).
  Not fixed yet.
- The subscript ដ/ត rule was written from memory of SIL's `khnormal` and is
  unverified (it made 1,401 changes on ODC text). The team must decide
  whether to keep it.
- Word segmentation for word-by-word annotation (candidate: `khmer-nltk`;
  zero-width spaces can mark word boundaries and are currently removed
  unless `--keep-zwsp` is used).
- Output still contains headings, date lines and source captions (about 9%),
  46 duplicate sentences and a few very long sentences.
- The spaced `។ ល។` variant is split wrongly.
