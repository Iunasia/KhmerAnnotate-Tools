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
- `cleaner/clean_text.py`: removes hidden characters, normalises spaces,
  fixes Khmer typing order and vowel encoding, removes repeated marks, stores
  subscript ដ/ត one way (`្ត`, except `្ដ` after `ណ`), splits sentences at
  `។ ៕ ៚ ? !`, drops sentences with fewer than 10 Khmer characters.
- Tests: `tests/test_collectors.py` (VOA), `tests/test_cleaner.py`
  (19 tests pass).
- Cleaner run on VOA: 200 articles -> 3,055 sentences.
  (Earlier runs on ODC and Wikipedia are not part of v1.)
- `huggingface_hub` installed in the venv; VOA and Wikipedia raw files
  downloaded from the Hugging Face dataset into `data/raw/`.

Open:
- The Hugging Face dataset also still holds the Wikipedia file (not v1).
- VOA wire check: 36 of the 200 raw VOA articles mention AP/AFP/Reuters; about
  20 end with a "some information from AP/AFP/Reuters" credit line. The
  scraper's wire filter only checks the first 1,000 characters. Team decision
  needed.
- The subscript ដ/ត rule was written from memory of SIL's `khnormal` and is
  unverified (it made 1,401 changes on ODC text). The team must decide
  whether to keep it.
- Word segmentation for word-by-word annotation (candidate: `khmer-nltk`;
  zero-width spaces can mark word boundaries and are currently removed
  unless `--keep-zwsp` is used).
- Output still contains headings, date lines and source captions (about 9%),
  46 duplicate sentences and a few very long sentences.
- The spaced `។ ល។` variant is split wrongly.
