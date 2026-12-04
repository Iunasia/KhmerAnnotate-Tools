# KhmerAnnotate-Tools

Tools for building a Khmer NER dataset (labels `PER`, `LOC`, `ORG`).
Pipeline: `collector/` -> `cleaner/` -> annotate -> `checker/` -> `baseline/`.
See `README.md` for usage of each script.

## How annotation works (decided by the team)

- Articles are split into sentences; annotation is done sentence by sentence.
- Within a sentence, labels are applied word by word. Khmer has no spaces
  between words, so a word-segmentation step is required (built:
  `tools/segment.py`, khmercut neural).

## Commands

- Python: use the venv directly, `.venv\Scripts\python.exe` (Python 3.14).
- Tests: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`
- Clean all raw data: `.venv\Scripts\python.exe cleaner/clean_text.py`
- Set `PYTHONIOENCODING=utf-8` when a script prints Khmer.
- Word segmentation: `.venv-seg\Scripts\python.exe` (standard Windows
  Python 3.14, not MSYS2; pinned in `requirements-seg.txt`:
  khmercut[nn]==0.2.0, onnxruntime==1.32.0, numpy==2.5.5). Always set
  `PYTHONUTF8=1` (khmercut.nn reads its vocab with the default encoding).

## Conventions

- `data/`, `reports/` and `exports/` are never committed (publisher licences,
  real sentences and annotations); keep them in `.gitignore`. Raw data is
  shared through the private Hugging Face dataset `KhmerAnnotate/khmer-ner-raw`.
- The repo is public: never write IP addresses, server passwords, emails,
  tokens, invite links or real VOA sentences into any file. For the INCEpTION
  server, write "address shared privately in the team chat".
- RFA is not a source: its terms forbid automated collection. Do not re-add it.
- In source code, write invisible and combining-only characters as `\uXXXX`
  escapes, never as literal characters.
- Terminals cannot render Khmer correctly. Put Khmer output that a person
  must read into a file or HTML page, and show code points in the terminal.
- Write the README in plain, simple English.

## Current state (update this section after each piece of work)

Last updated: 2026-12-04

v1 uses VOA only. Wikipedia and ODC scrapers are kept on branch
future/other-sources (not used in v1).

Current plan (main labelling):
- Guideline: `guidelines/annotation_guideline_v2.md` is current; v1 is kept
  only as the pre-pilot history.
- Pilot (done): 60 sentences, labelled by Thearith and Rathana. Span F1 0.64
  (PER 0.86, LOC 0.58, ORG 0.51), token kappa 0.76; this led to v2.
- Main set: 2,000 sentences in 40 files of 50 (main_01-main_40); 36 files
  single-labelled, files 37-40 double-labelled for agreement. Thearith
  01-06 + 37, 40; Darren 07-12 + 38, 39; Rathana 13-18 + 39; Sivming
  19-24 + 38; Sousdey 25-30 + 40; Meas 31-36 + 37. This split was made by
  hand; `checker/plan_assignments.py`'s default split was NOT used.
- Workflow: 10-sentence warm-up (checked by the lead) -> main labelling in
  INCEpTION -> export -> label checker on all files -> agreement on 37-40 ->
  curation by the guideline lead -> freeze dataset v1 (80/10/10 by article)
  -> XLM-R baseline (`baseline/`, trained on Colab).
- Uncertain labels: best guess and move on; quality is checked after export.
- Tool: INCEpTION 42.5 on the team's cloud server, reached over Tailscale
  (address shared privately in the team chat). Export format: WebAnno TSV 3
  only (CoNLL-U export has no NE labels).
- Dates: labelling deadline Mon 7 Dec 2026; documents due Fri 11 Dec;
  final presentation Wed 16 Dec.

Done:
- VOA collector (`collector/voa_khmer_scraper.py`). The Wikipedia and ODC
  collectors and their tests were removed from `main` (see above).
- VOA collector options: `--spread` (all archive sitemaps, articles spread
  over time by id, `--seed`), `--min-year`, `--max-per-year`,
  `--max-per-section`, `--exclude`. Saves a `section` field (JSON-LD
  `articleSection`). Khmer-only check: skips the section
  "VOA Khmer in English" and articles with less than 50% Khmer characters
  (on resume, such saved articles do not count towards the limits).
  `--favour-economy` (+ `--favour-share`, default 0.25) tries URLs whose
  slug has economy words more often.
- Wire check (`wire_reason`): agency name in the author or the first 1,000
  characters; AP/AFP/Reuters in the last 2 paragraphs; and (2026-11-30) an
  agency cited as a source anywhere (`WIRE_SOURCE_RE`: "ទីភ្នាក់ងារ…",
  "សារព័ត៌មាន…", "យោងតាម/បើតាម", "ប្រាប់" before the name, or
  "រាយការណ៍/ទទួលបាន/ឱ្យដឹង" right after it; a bare mention is not enough).
  It flagged 16 of the 500 articles (all of the articles that mention an
  agency at all). No Khmer spellings of the agency names were found.
- Economy check (2026-11-29): the economy section (សេដ្ឋកិច្ច) is small, 6 of
  418 Khmer articles in the sample (about 1.4%). Economy/business stories are
  mostly filed under Cambodia/International/America. 3,177 of 71,916 archive
  URLs have an economy word in the slug; about 24 of 26 such sample articles
  were real economy/business stories.
- `collector/finalise_raw.py`: moves articles that fail the Khmer-only check
  or the wire check to a `--removed` file (appends, never deletes) and caps
  the count with `--keep`/`--seed`. The exact commands behind the v1 data
  are in README "How the v1 data was made".
- `collector/check_wire_credits.py` (read-only): 0 of the 484 articles in
  `voa_khmer_v1.jsonl` fail the wire check.
- `cleaner/clean_text.py`: removes hidden characters (incl. U+200D),
  normalises spaces, removes a space or ZWSP right after coeng (្),
  fixes Khmer typing order and vowel encoding, removes
  repeated marks, stores subscript ដ/ត one way (`្ត`, except `្ដ` after
  `ណ`); removes VOA boilerplate (call-in advert, media placeholder, "listen
  to…៖" notices, translator credits, bracketed byline, reporter intro and
  end-of-article sign-offs, a final "…as follows៖" sentence); joins lines
  that do not end a sentence (short paragraph-starting lines are headings
  and are not joined, except in hard-wrapped articles where over half the
  lines are unterminated); splits at `។ ៕ ៚ ? !` but not at `? !` inside
  «» quotes; drops pieces under 10 Khmer characters and pieces without an
  end mark (headings, captions, gallery links).
- `tools/lists.py` and `tools/build_check.py`: review lists a-f (no end
  mark, ends with ៖, under 20 Khmer characters, over 400 characters, text
  repeated 3+ times, over 30% Latin) and `reports/cleaner_check.html`
  (gitignored) with list g (30 random sentences from 2010-2013 and 30 from
  2020-2025, seed 42).
- Tests: `tests/test_collectors.py` (VOA), `tests/test_cleaner.py`,
  `tests/test_checker.py`, `tests/test_baseline.py`.
- v1 data (2026-11-30): `data/raw/voa_khmer/voa_khmer_v1.jsonl` (484 Khmer
  articles, 2010-2025, 33 sections, top-up run with seed 43; renamed from
  `voa_khmer_500.jsonl`) and `data/processed/voa_khmer_v1_sentences.jsonl`
  (10,476 sentences). Review lists: a 0, b 0, c 70 (real short sentences,
  kept; no target), d 108, e 0, f 37. The 82 non-Khmer articles (80 "VOA
  Khmer in English", 2 under 50% Khmer) and the 16 wire-cited articles are
  in `../khmerannotate_archive/data/raw/voa_khmer/voa_khmer_removed.jsonl`;
  the old 200-article file and the local Wikipedia data are in
  `../khmerannotate_archive/` too (outside the repo, nothing deleted).
- `huggingface_hub` installed in the venv.
- Hugging Face dataset (2026-11-30): holds only
  `voa_khmer/voa_khmer_v1.jsonl` (484 articles) and
  `processed/voa_khmer_v1_sentences.jsonl` (10,476 sentences) with a data
  card; commit `dfdeba89`, tagged `data-v1`. The code for this data is
  tagged `data-v1` on GitHub.
- data-v1.1 (2026-11-30): the cleaner removes a space right after coeng
  (3 cases); 3 sentences changed, still 10,476 sentences with the same ids,
  raw file unchanged. Hugging Face: processed file and card updated, tagged
  `data-v1.1`.
- Collector contact address (2026-11-30): the User-Agent address comes from
  `KHMERANNOTATE_CONTACT_EMAIL`; the default is the placeholder
  `khmerannotate-research@example.com` (the repo is public, so never put a
  real address in code). The old personal address is still in git history
  (not rewritten, by decision).
- README has a "Data versions" note (data-v1, data-v1.1) with
  `--revision` download commands.
- Annotation samples (2026-11-30): `tools/sample_sentences.py` (seed 42,
  20-400 characters, round-robin over all 484 articles) ->
  `data/samples/pilot.jsonl` (60 sentences, 60 articles) and `main.jsonl`
  (2,000; 325 articles give 4, 148 give 5, 11 give fewer).
- Segmenter chosen (2026-11-30): khmercut neural (Apache-2.0), after comparing
  9 variants on 30 pilot sentences (`reports/segmenter_compare.html`):
  khmercut CRF/neural, khmer-nltk, khmer-segmenter (com/mor),
  khmer-viterbi-segmenter (dictionary non-commercial), ICU (breaks unknown
  names into syllables), khmersm (no licence, numpy<2 pin), khmer-nlp-kcc
  (breaks Latin names into letters). `tools/segment.py` adds `tokens` and
  `space_after`; after khmercut it splits punctuation (។ ៕ ? ! « » " ( ) ៖)
  into its own token and joins adjacent digit tokens (samples-v1.1: 274
  tokens split, 140 digit joins, 320 of 2,060 sentences changed; pilot 35.3,
  main 32.3 tokens per sentence; all rebuild the original text exactly).
- INCEpTION files (2026-11-30): `tools/to_inception.py` writes CoNLL-U to
  `data/samples/inception/` (pilot.conllu, main_01..main_40.conllu, 50
  sentences each, plus manifest.jsonl). `# sent_id` carries the sentence id;
  SpaceAfter=No keeps the text. Tested with INCEpTION 42.1's own DKPro
  ConllUReader/Writer (from the jar): ids, sentence text and token counts kept
  60/60, document text = sentences one per line. CoNLL-U is the import
  format only; the pilot was labelled this way in INCEpTION 42.5 and exported
  as WebAnno TSV 3.
- Hugging Face samples (2026-11-30): `samples/` (pilot.jsonl, main.jsonl,
  *_tokens.jsonl, inception/*.conllu, inception/manifest.jsonl; 46 files)
  uploaded in commit `5205eaf2`, tagged `samples-v1`; data card has an
  "Annotation samples" section. samples-v1.1 (commit `c322116c`): new
  token files and CoNLL-U files after the punctuation/digit fixes (43 files
  changed). Download only the INCEpTION files with
  `hf download KhmerAnnotate/khmer-ner-raw --repo-type dataset --revision
  samples-v1.1 --include "samples/inception/*" --local-dir data`.
- Guideline v1: `guidelines/annotation_guideline_v1.md` (PER/LOC/ORG,
  flat word-level IOB2, UNER-based; titles and location type words outside
  spans, org type words inside). Pre-pilot; kept only as history.
- Guideline v2 (2026-12-04): `guidelines/annotation_guideline_v2.md`, the
  current version. Written after the pilot: places are always LOC (label by
  type, not role), a longer never-label list, name + translation/acronym =
  two spans, a warm-up check, best guess and move on when unsure. Its examples
  were cut so that none matches a real VOA sentence.
- `checker/` (2026-12-03): `ner_io.py` reads INCEpTION exports into
  sentences (sent_id, tokens, IOB2 tags): WebAnno TSV 3 (keeps
  `#Sentence.id`), CoNLL 2002 (space-separated, no ids; matched to the source
  by order or text) and CoNLL-U with NER in MISC or an 11th column; fails if
  there are no NER labels. INCEpTION 42.1's CoNLL-U exporter writes no NER
  (checked in the jar), so the team exports WebAnno TSV 3 only (CoNLL 2002 is
  still read, for files made elsewhere). Tools:
  `validate_export.py`, `agreement.py` (span P/R/F1, token kappa,
  disagreements.csv), `label_checker.py` (word lists in
  `checker/label_rules.toml`), `plan_assignments.py` (round-robin pairs, 4
  double files spread evenly), `dataset_stats.py`. Tests:
  `tests/test_checker.py` with synthetic fixtures in `tests/fixtures/checker/`
  made by INCEpTION 42.1's real exporters (`.gitattributes` keeps their bytes).
- Checker stress test (2026-12-03): synthetic TSV 3
  exports of all 41 real source files in the exact layout of a real 42.5
  export (2 fake annotators, 3,414 spans, 385 planted changes) -> every tool
  matched the planted results; all CLIs run in under 1 s. Real 42.5 pilot
  export validated clean (sent_ids kept). INCEpTION writes TSV tokens and
  #Text unescaped ([ ] | * -> raw), so the reader now unescapes only
  reserved characters. Data issue found: 2 sample tokens still contain HTML
  entities (&laquo; / &raquo;); the cleaner does not decode HTML entities.
- Assignment plan for main_01..40 (6 annotators): made by hand (see "Current
  plan" above). The default split from `checker/plan_assignments.py` was not
  used.
- Pilot agreement (2026-12-04): Thearith vs Rathana on pilot.conllu, span F1
  0.64, token kappa 0.76, 63 disagreements (missed 24, extra 8, boundary 17,
  label 14). Reports in `reports/` (gitignored).
- `exports/` added to `.gitignore` (2026-12-04).
- `baseline/` (2026-12-04, merged to main): XLM-RoBERTa NER pipeline
  (`data.py`, `metrics.py`, `train_xlmr.py`, `evaluate.py`, `predict.py`,
  `requirements-baseline.txt`, `README.md`). Reads WebAnno TSV 3, CoNLL-2002
  (with optional `--source` `.conllu`), CoNLL-U, JSONL, or folders directly
  via `checker/ner_io.py`, derives article `doc_id` from `#Sentence.id` for
  leak-free 80/10/10 splitting, aligns word IOB2 labels to subwords, computes
  exact span P/R/F1 + error categories + UTF-8 HTML error report + 4x 300-DPI
  charts, and supports local `--dry-run` without PyTorch. Tests in
  `tests/test_baseline.py` (incl. real INCEpTION fixtures).

Open:
- 2010, 2011, 2013 and 2025 have few articles (7, 11, 3, 8).
- `។` inside «» quotes still ends a sentence, so a long quote becomes
  several sentences (`«…។`, `…»។`); most of the 70 short sentences in list c
  are such quote pieces or short quoted speech.
- The subscript ដ/ត rule was written from memory of SIL's `khnormal` and is
  unverified (it made 1,401 changes on ODC text). The team must decide
  whether to keep it.
- The script that builds `reports/data_viewer.html` is not in the repo yet.
- The spaced `។ ល។` variant is split wrongly.
