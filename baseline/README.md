# Baseline XLM-RoBERTa NER (`baseline/`)

Training, evaluation, error analysis, and prediction scripts for Khmer NER
with flat whole-word IOB2 labels (`O`, `B-PER`, `I-PER`, `B-LOC`, `I-LOC`,
`B-ORG`, `I-ORG`).

## Supported input formats (single file or folder)

The baseline is trained on the frozen dataset v1: the curated main-set files,
exported from INCEpTION as **WebAnno TSV 3** (the team's only export format)
and split 80/10/10 by article. INCEpTION's CoNLL-U export has no NE labels, so
it cannot be used. Formats 2–4 below are for files made some other way.

1. **WebAnno TSV 3 (`.tsv`, the team's format):** Reads INCEpTION's native TSV 3
   exports via `checker/ner_io.py` and keeps `#Sentence.id` (e.g.
   `voa_khmer_v1-7956321-0003`), automatically extracting the article ID so
   sentences from the same news story never leak across train/dev/test.
2. **CoNLL-2002 (`.conll`, `.bio`, `.txt`):** One `word<TAB>TAG` per line.
   Pass `--source data/samples/inception` to match sentences back to their
   source `.conllu` files and recover article IDs before splitting.
3. **CoNLL-U with NER (`.conllu`):** Tags in `MISC` (`NER=B-PER`) or column 11.
4. **Pre-tokenized JSONL (`.jsonl`):** `{"tokens": [...], "tags": [...], "doc_id": "..."}`.

Both single files and folders (e.g. `exports/final/` containing `main_01.tsv`
through `main_40.tsv`) are accepted. `exports/` and `outputs/` are gitignored:
they hold real sentences, so never commit them.

## 1. Validate & create leak-free splits locally (no GPU or PyTorch required)

From a folder of curated WebAnno TSV 3 exports:

```bash
python baseline/train_xlmr.py \
  --input exports/final \
  --output-dir outputs/xlmr_baseline \
  --dry-run
```

Or from CoNLL-2002 exports (attaching sentence/article IDs from the source
`.conllu` folder):

```bash
python baseline/train_xlmr.py \
  --input exports/final \
  --source data/samples/inception \
  --output-dir outputs/xlmr_baseline \
  --dry-run
```

This validates IOB2 sequences, splits `80/10/10` grouped by article ID
(`--seed 42`), checks for zero document leakage, and writes reproducible
CoNLL-2002 splits to `outputs/xlmr_baseline/splits/` (`train.conll`,
`dev.conll`, `test.conll`).

## 2. Train on a GPU (recommended: Google Colab free T4)

`xlm-roberta-base` has 278M parameters and trains in a few minutes on a T4 GPU:

```bash
pip install -r baseline/requirements-baseline.txt

python baseline/train_xlmr.py \
  --train outputs/xlmr_baseline/splits/train.conll \
  --dev outputs/xlmr_baseline/splits/dev.conll \
  --test outputs/xlmr_baseline/splits/test.conll \
  --output-dir outputs/xlmr_baseline \
  --epochs 8 \
  --batch-size 16 \
  --learning-rate 3e-5 \
  --seed 42
```

Or train directly from a folder of curated `.tsv` exports in one command:

```bash
python baseline/train_xlmr.py \
  --input exports/final \
  --output-dir outputs/xlmr_baseline \
  --epochs 8 --batch-size 16 --learning-rate 3e-5 --seed 42
```

To compare against `microsoft/mdeberta-v3-base`, change only `--model-name`:

```bash
python baseline/train_xlmr.py \
  --model-name microsoft/mdeberta-v3-base \
  --train outputs/xlmr_baseline/splits/train.conll \
  --dev outputs/xlmr_baseline/splits/dev.conll \
  --test outputs/xlmr_baseline/splits/test.conll \
  --output-dir outputs/mdeberta_baseline
```

Training saves:

- `outputs/xlmr_baseline/best_model/` — best checkpoint by dev span F1
- `outputs/xlmr_baseline/training_history.json` — per-epoch train/dev loss & F1
- `outputs/xlmr_baseline/run_summary.json` — exact config, counts, leakage & metrics
- `outputs/xlmr_baseline/dev_predictions.conll` and `test_predictions.conll`
- `outputs/xlmr_baseline/dev_error_report.html` and `test_error_report.html`

## 3. Evaluate & generate 300-DPI charts

From a saved checkpoint:

```bash
python baseline/evaluate.py \
  --model-dir outputs/xlmr_baseline/best_model \
  --data outputs/xlmr_baseline/splits/test.conll \
  --history outputs/xlmr_baseline/training_history.json \
  --output-dir outputs/xlmr_baseline/eval
```

Or locally without PyTorch/GPU from a saved 3-column `test_predictions.conll`:

```bash
python baseline/evaluate.py \
  --predictions outputs/xlmr_baseline/test_predictions.conll \
  --history outputs/xlmr_baseline/training_history.json \
  --output-dir outputs/xlmr_baseline/eval
```

Outputs `metrics.json`, `error_report.html` (open in a browser to read Khmer
spans properly), and 4 PNG charts (`per_entity_prf1.png`,
`entity_confusion_matrix.png`, `error_breakdown.png`, `training_curves.png`).

## 4. Tag new Khmer sentences (`predict.py`)

```bash
python baseline/predict.py \
  --model-dir outputs/xlmr_baseline/best_model \
  --input data/samples/pilot_tokens.jsonl \
  --output outputs/predictions.jsonl
```

JSONL output includes extracted entity spans plus `least_confidence` and
`mean_entropy` per sentence for Active Learning selection.

## Tests

```bash
python -m unittest discover -s tests -t .
```
