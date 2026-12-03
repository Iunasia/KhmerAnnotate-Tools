"""Tests for checker/: readers, validation, agreement, label checks, planning, stats.

Fixtures in tests/fixtures/checker/ are synthetic sentences built from the
guideline's examples (no VOA data). annotator_A.tsv/.conll and
annotator_B.tsv/.conll were written by INCEpTION 42.1's own exporters
(WebAnno TSV 3 and CoNLL 2002), and inception_export_no_ner.conllu by its
CoNLL-U exporter, from source.conllu with spans added. Annotator A follows the
guideline; annotator B makes one mistake of each kind.
"""

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from checker import agreement, dataset_stats, label_checker, plan_assignments, validate_export
from checker.iob import Span, iob2_problems, spans
from checker.ner_io import (ExportError, detect_format, match_to_source, read_export, read_source)

F = Path(__file__).parent / "fixtures" / "checker"
A_TAGS = [
    ["O", "B-PER", "I-PER", "O", "O", "O", "B-ORG", "I-ORG", "O"],
    ["O", "O", "O", "O", "O", "B-LOC", "O", "O", "B-LOC", "O"],
    ["O", "B-LOC", "O", "O", "O", "O", "B-LOC", "O"],
    ["B-PER", "I-PER", "O", "O", "B-LOC", "O", "B-ORG", "O"],
]
IDS = ["fx-0001", "fx-0002", "fx-0003", "fx-0004"]
TSV_HEAD = "#FORMAT=WebAnno TSV 3.3\n#T_SP=de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity|identifier|value\n\n\n"


def quiet():
    """Hide what the command-line tools print."""
    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return stack


def write(folder: str, name: str, text: str) -> Path:
    path = Path(folder) / name
    path.write_bytes(text.encode("utf-8"))  # exact bytes: no newline translation on Windows
    return path


class ReaderTests(unittest.TestCase):
    def test_all_formats_give_the_same_tags(self):
        for name in ("annotator_A.tsv", "annotator_A.conll", "annotator_A_misc.conllu", "annotator_A_col11.conllu"):
            doc = read_export(F / name)
            self.assertEqual([s.tags for s in doc.sentences], A_TAGS, name)
            self.assertEqual(doc.problems, [], name)

    def test_formats_detected(self):
        self.assertEqual(detect_format(F / "annotator_A.tsv"), "tsv3")
        self.assertEqual(detect_format(F / "annotator_A.conll"), "conll2002")
        self.assertEqual(detect_format(F / "annotator_A_misc.conllu"), "conllu")

    def test_ids_and_text(self):
        tsv = read_export(F / "annotator_A.tsv")
        self.assertEqual([s.sent_id for s in tsv.sentences], IDS)
        source = read_source(F / "source.conllu")
        self.assertEqual([s.text for s in tsv.sentences], [s.text for s in source.sentences])
        self.assertEqual([s.tokens for s in tsv.sentences], [s.tokens for s in source.sentences])
        conll = read_export(F / "annotator_A.conll")
        self.assertEqual([s.sent_id for s in conll.sentences], [None] * 4)

    def test_inception_conllu_export_has_no_ner(self):
        with self.assertRaises(ExportError) as ctx:
            read_export(F / "inception_export_no_ner.conllu")
        self.assertIn("INCEpTION", str(ctx.exception))

    def test_tsv_without_ner_layer_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "x.tsv", "#FORMAT=WebAnno TSV 3.3\n#T_SP=webanno.custom.Other|value\n\n\n"
                                  "#Text=ក ខ\n1-1\t0-1\tក\tX\t\n1-2\t2-3\tខ\t_\t\n")
            with self.assertRaises(ExportError):
                read_export(p)

    def test_tsv_entity_without_label_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "x.tsv", TSV_HEAD + "#Text=ក ខ\n1-1\t0-1\tក\t*\t*\t\n1-2\t2-3\tខ\t_\t_\t\n")
            with self.assertRaises(ExportError) as ctx:
                read_export(p)
            self.assertIn("missing", str(ctx.exception))

    def test_tsv_stacked_escaped_and_subtoken(self):
        body = ("#Sentence.id=s1\n#Text=a\\_b ក ខ\n"
                "1-1\t0-3\ta\\_b\t*[1]|*\tPER[1]|LOC\t\n"
                "1-2\t4-5\tក\t*[1]\tPER[1]\t\n"
                "1-2.1\t4-5\tក\t_\t_\t\n"
                "1-3\t6-7\tខ\t*\tORG\t\n")
        with tempfile.TemporaryDirectory() as d:
            doc = read_export(write(d, "x.tsv", TSV_HEAD + body))
        s = doc.sentences[0]
        self.assertEqual(s.sent_id, "s1")
        self.assertEqual(s.tokens, ["a_b", "ក", "ខ"])
        self.assertEqual(s.tags, ["B-PER", "I-PER", "B-ORG"])
        self.assertTrue(any("stacked" in p for p in doc.problems))
        self.assertTrue(any("sub-token" in p for p in doc.problems))

    def test_tsv_raw_reserved_characters(self):
        # INCEpTION 42.x writes tokens unescaped: [ ] | * ; -> and backslashes appear as they are.
        body = ("#Sentence.id=s1\n#Text=ក[x] p|q u\\v។\n"
                "1-1\t0-2\tក[\t*[1]\tLOC[1]\t\n"
                "1-2\t2-3\tx\t*[1]\tLOC[1]\t\n"
                "1-3\t3-4\t]\t*[1]\tLOC[1]\t\n"
                "1-4\t5-8\tp|q\t*\tORG\t\n"
                "1-5\t9-12\tu\\v\t_\t_\t\n"
                "1-6\t12-13\t។\t_\t_\t")
        with tempfile.TemporaryDirectory() as d:
            doc = read_export(write(d, "x.tsv", TSV_HEAD + body))
        s = doc.sentences[0]
        self.assertEqual(s.tokens, ["ក[", "x", "]", "p|q", "u\\v", "។"])
        self.assertEqual(s.tags, ["B-LOC", "I-LOC", "I-LOC", "B-ORG", "O", "O"])
        self.assertEqual(s.text, "ក[x] p|q u\\v។")

    def test_tsv_adjacent_spans_same_label(self):
        # Two one-token LOC spans have no [n]; a multi-token span has one id.
        body = ("#Text=ក ខ គ ឃ ង\n"
                "1-1\t0-1\tក\t*\tLOC\t\n1-2\t2-3\tខ\t*\tLOC\t\n"
                "1-3\t4-5\tគ\t*[7]\tPER[7]\t\n1-4\t6-7\tឃ\t*[7]\tPER[7]\t\n"
                "1-5\t8-9\tង\t*[8]\tPER[8]\t\n1-6\t9-10\tច\t*[8]\tPER[8]\t")
        with tempfile.TemporaryDirectory() as d:
            doc = read_export(write(d, "x.tsv", TSV_HEAD + body))
        self.assertEqual(doc.sentences[0].tags, ["B-LOC", "B-LOC", "B-PER", "I-PER", "B-PER", "I-PER"])

    def test_tsv_multiline_text(self):
        body = "#Text=ក\n#Text=ខ\n1-1\t0-1\tក\t*\tLOC\t\n1-2\t2-3\tខ\t_\t_\t\n"
        with tempfile.TemporaryDirectory() as d:
            doc = read_export(write(d, "x.tsv", TSV_HEAD + body))
        self.assertEqual(doc.sentences[0].text, "ក\nខ")

    def test_no_entities_fails_unless_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "x.conll", "ក O\nខ O\n")
            with self.assertRaises(ExportError):
                read_export(p)
            self.assertEqual(len(read_export(p, allow_empty=True).sentences), 1)

    def test_conll2002_tab_and_one_column(self):
        with tempfile.TemporaryDirectory() as d:
            doc = read_export(write(d, "x.conll", "# sent_id = s9\nក\tB-LOC\r\nខ\tO\r\n\r\nគ O\n"))
            self.assertEqual([s.tags for s in doc.sentences], [["B-LOC", "O"], ["O"]])
            self.assertEqual(doc.sentences[0].sent_id, "s9")
            with self.assertRaises(ExportError):
                read_export(write(d, "y.conll", "ក\nខ\n"), fmt="conll2002")


class MatchTests(unittest.TestCase):
    def test_conll2002_gets_ids_by_order(self):
        doc = read_export(F / "annotator_B.conll")
        m = match_to_source(doc, read_source(F / "source.conllu"))
        self.assertEqual(m.method, "order")
        self.assertEqual([e.sent_id for _, e in m.pairs], IDS)

    def test_missing_and_reordered_sentences_matched_by_text(self):
        doc = read_export(F / "annotator_A.conll")
        doc.sentences = [doc.sentences[2], doc.sentences[0]]
        m = match_to_source(doc, read_source(F / "source.conllu"))
        self.assertEqual(m.method, "text")
        self.assertEqual([e.sent_id if e else None for _, e in m.pairs], ["fx-0001", None, "fx-0003", None])


class IobTests(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(spans(["B-PER", "I-PER", "O", "I-LOC", "B-ORG"]),
                         [Span(0, 2, "PER"), Span(3, 4, "LOC"), Span(4, 5, "ORG")])

    def test_problems(self):
        problems = dict(iob2_problems(["I-PER", "B-PER", "I-LOC", "B-MISC", "X"]))
        self.assertIn("without B-PER", problems[0])
        self.assertIn("I-LOC follows B-PER", problems[2])
        self.assertIn("label outside", problems[3])
        self.assertIn("not an IOB2 tag", problems[4])
        self.assertEqual(iob2_problems(A_TAGS[0]), [])


class ValidateTests(unittest.TestCase):
    def test_clean_exports(self):
        source = read_source(F / "source.conllu")
        for name in ("annotator_A.tsv", "annotator_B.conll"):
            issues, _ = validate_export.validate(read_export(F / name), source)
            self.assertEqual(issues, [], name)

    def test_issues_found(self):
        source = read_source(F / "source.conllu")
        doc = read_export(F / "annotator_A.tsv")
        doc.sentences[0].tokens[1] = "X"              # token mismatch
        doc.sentences[1].tags[5] = "I-LOC"            # I- without B-
        doc.sentences[3].tags[6] = "B-MISC"           # label outside
        doc.sentences[2].sent_id = "not-in-source"    # missing fx-0003 + extra
        issues, method = validate_export.validate(doc, source)
        kinds = sorted(i.kind for i in issues)
        self.assertEqual(method, "sent_id")
        self.assertEqual(kinds, ["extra", "iob2", "label", "missing", "tokens"])

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            with quiet():
                ok = validate_export.main([str(F / "annotator_A.tsv"), "--source", str(F / "source.conllu"),
                                           "--csv", str(Path(d) / "v.csv")])
                bad = validate_export.main([str(F / "inception_export_no_ner.conllu"),
                                            "--source", str(F / "source.conllu")])
        self.assertEqual((ok, bad), (0, 2))


class AgreementTests(unittest.TestCase):
    def test_kappa_and_prf(self):
        self.assertAlmostEqual(agreement.cohen_kappa(["O", "O", "B", "B"], ["O", "B", "B", "B"]), 0.5)
        self.assertEqual(agreement.cohen_kappa(["O", "B"], ["O", "B"]), 1.0)
        self.assertEqual(agreement.prf(3, 4, 6), (0.5, 0.75, 0.6))

    def test_a_versus_b(self):
        result = agreement.compare([(read_export(F / "annotator_A.tsv"), read_export(F / "annotator_B.tsv"))])
        self.assertEqual(result["overall"][:3], (9, 9, 3))
        self.assertEqual(result["labels"]["PER"][:3], (2, 2, 1))
        types = sorted(r["type"] for r in result["rows"])
        self.assertEqual(types, ["boundary"] * 4 + ["extra", "label", "missed"])
        self.assertEqual(result["tokens"], 35)

    def test_mixed_formats_with_source_and_csv(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "dis.csv"
            with quiet():
                code = agreement.main([str(F / "annotator_A.tsv"), str(F / "annotator_B.conll"),
                                       "--source", str(F / "source.conllu"), "--names", "Ann1", "Ann2",
                                       "--out", str(out)])
            rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
        self.assertEqual(code, 0)
        self.assertEqual(len(rows), 7)
        self.assertEqual({r["sent_id"] for r in rows}, {"fx-0001", "fx-0002", "fx-0003"})
        self.assertIn("Ann1 spans", rows[0])
        label = next(r for r in rows if r["type"] == "label")
        self.assertTrue(label["Ann1 span"].endswith("]LOC") and label["Ann2 span"].endswith("]ORG"))


class LabelCheckerTests(unittest.TestCase):
    rules = label_checker.load_rules()

    def test_guideline_correct_file_has_no_flags(self):
        self.assertEqual(label_checker.check_documents([read_export(F / "annotator_A.tsv")], self.rules), [])

    def test_each_mistake_flagged_once(self):
        docs = [read_export(F / "annotator_B.tsv"), read_export(F / "annotator_A.tsv")]
        rows = label_checker.check_documents(docs, self.rules)
        self.assertEqual(sorted(r["check"] for r in rows),
                         ["inconsistent", "location_type", "org_type", "punctuation", "title"])
        self.assertFalse(any("ទន្លេសាប" in r["span"] for r in rows))  # listed exception

    def test_glued_and_differently_typed_words(self):
        self.assertEqual(label_checker.starts_with_word("លោកកឹម", self.rules["titles"]), "លោក")
        self.assertIsNone(label_checker.starts_with_word("លោកា", self.rules["titles"]))  # same letters, other word
        rules = dict(self.rules, titles=[label_checker.norm("សម្ដេច")])  # typed with subscript DA
        self.assertIsNotNone(label_checker.starts_with_word("សម្តេច", rules["titles"]))


class PlanTests(unittest.TestCase):
    names = ["A", "B", "C", "D", "E", "F"]

    def test_six_annotators_forty_files(self):
        files = [f"main_{i:02d}" for i in range(1, 41)]
        rows = plan_assignments.plan(files, self.names, 4)
        self.assertEqual(len(rows), 44)
        doubles = [r for r in rows if r["type"] == "double"]
        pairs = {frozenset((r["annotator"], r["partner"])) for r in doubles}
        self.assertEqual(len(pairs), 4)
        self.assertEqual({r["file"] for r in rows}, set(files))
        for name in self.names:
            mine = [r for r in rows if r["annotator"] == name]
            self.assertEqual(sum(r["type"] == "single" for r in mine), 6)
            self.assertGreaterEqual(sum(r["type"] == "double" for r in mine), 1)
        for f in {r["file"] for r in doubles}:
            self.assertEqual(len({r["annotator"] for r in doubles if r["file"] == f}), 2)

    def test_round_robin_has_no_repeats(self):
        pairs = plan_assignments.round_robin_pairs(self.names)
        self.assertEqual(len(pairs), 15)
        self.assertEqual(len({frozenset(p) for p in pairs}), 15)
        self.assertEqual(len(plan_assignments.round_robin_pairs(["A", "B", "C"])), 3)

    def test_too_many_double_files(self):
        with self.assertRaises(ValueError):
            plan_assignments.plan(["f1", "f2", "f3", "f4"], ["A", "B", "C"], 4)


class StatsTests(unittest.TestCase):
    def test_counts(self):
        s = dataset_stats.stats([read_export(F / "annotator_A.tsv")])
        self.assertEqual((s["sentences"], s["tokens"], s["entities"]), (4, 35, 9))
        self.assertEqual({k: v["entities"] for k, v in s["labels"].items()}, {"PER": 2, "LOC": 5, "ORG": 2})
        self.assertAlmostEqual(s["labels"]["ORG"]["avg_span_tokens"], 1.5)
        self.assertAlmostEqual(s["avg_span_tokens"], 12 / 9)


if __name__ == "__main__":
    unittest.main()
