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

Last updated: 2026-11-30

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
- `collector/finalise_raw.py`: moves articles that fail the Khmer-only check
  to a `--removed` file (appends, never deletes) and caps the count with
  `--keep`/`--seed`. The exact commands behind the v1 data are in README
  "How the v1 data was made".
- `collector/check_wire_credits.py` (read-only): 0 of the 500 articles in
  `voa_khmer_500.jsonl` fail the wire check.
- `cleaner/clean_text.py`: removes hidden characters, normalises spaces,
  fixes Khmer typing order and vowel encoding, removes repeated marks, stores
  subscript ដ/ត one way (`្ត`, except `្ដ` after `ណ`), splits sentences at
  `។ ៕ ៚ ? !`, drops sentences with fewer than 10 Khmer characters.
- Tests: `tests/test_collectors.py` (VOA), `tests/test_cleaner.py`
  (44 tests pass).
- v1 data (2026-11-30): `data/raw/voa_khmer/voa_khmer_500.jsonl` (500 Khmer
  articles, 2010-2025, 33 sections, top-up run with seed 43) and
  `data/processed/voa_khmer_500_sentences.jsonl` (11,263 sentences). The 82
  non-Khmer articles (80 "VOA Khmer in English", 2 under 50% Khmer), the old
  200-article file and the local Wikipedia data were moved to
  `../khmerannotate_archive/` (outside the repo, nothing deleted).
- `huggingface_hub` installed in the venv.
- Hugging Face dataset (2026-11-30): now holds only
  `voa_khmer/voa_khmer_500.jsonl` and `processed/voa_khmer_500_sentences.jsonl`
  with a new data card (old 200-article and Wikipedia files removed).
- Empty planned folders (`baseline/`, `checker/`, `guidelines/`) hold a
  `.gitkeep` so they exist on GitHub.

Open:
- Wire check looks only at the author, the start and the last 2 paragraphs;
  agencies named in the middle of the text are not checked.
- 2010, 2011, 2013 and 2025 have few articles (7, 11, 3, 8).
- Splitter: it splits at `?` and `!` even inside «» quotes, so the rest of
  the sentence becomes a separate fragment (30 sentences in the earlier
  9,105-sentence output ended in `?`/`!` with a `«` still open).
  Not fixed yet.
- The subscript ដ/ត rule was written from memory of SIL's `khnormal` and is
  unverified (it made 1,401 changes on ODC text). The team must decide
  whether to keep it.
- Word segmentation for word-by-word annotation (candidate: `khmer-nltk`;
  zero-width spaces can mark word boundaries and are currently removed
  unless `--keep-zwsp` is used).
- Output still contains headings, date lines and source captions, duplicate
  sentences and a few very long sentences (not re-counted on the final
  11,263-sentence output).
- The spaced `។ ល។` variant is split wrongly.
