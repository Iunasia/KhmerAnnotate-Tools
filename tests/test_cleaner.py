import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from cleaner import clean_text as cleaner


class CleanTextTests(unittest.TestCase):
    def test_removes_hidden_characters(self):
        raw = "\ufeffខ្មែរ\u200bជា\u200b\u200bភាសា\u00ad\u200e។"
        counts = Counter()
        self.assertEqual(cleaner.clean_text(raw, counts=counts), "ខ្មែរជាភាសា។")
        self.assertEqual(counts["\u200b"], 3)
        self.assertEqual(counts["\ufeff"], 1)

    def test_keep_zwsp(self):
        raw = "ខ្មែរ\u200b\u200bជា\u200b ភាសា\u200b"
        self.assertEqual(cleaner.clean_text(raw, keep_zwsp=True), "ខ្មែរ\u200bជា ភាសា")

    def test_spaces_and_newlines(self):
        raw = "  ក\u00a0\u202f ខ\t គ \r\n\r\n ឃ\u3000ង  "
        self.assertEqual(cleaner.clean_text(raw), "ក ខ គ\nឃ ង")

    def test_joiners_kept_only_inside_khmer(self):
        self.assertEqual(cleaner.clean_text("ប\u200cក a\u200db \u200cក"), "ប\u200cក ab ក")
        self.assertEqual(cleaner.clean_text("ក\u200c\u200c\u200c ខ"), "ក ខ")

    def test_nfc(self):
        self.assertEqual(cleaner.clean_text("cafe\u0301"), "café")


class NormaliseKhmerTests(unittest.TestCase):
    def test_vowel_encoding(self):
        counts = Counter()
        # េ + ី -> ើ, េ + ា -> ោ, in either typing order
        self.assertEqual(cleaner.clean_text("\u1780\u17c1\u17b8 \u1780\u17b8\u17c1", counts=counts), "\u1780\u17be \u1780\u17be")
        self.assertEqual(cleaner.clean_text("\u1780\u17c1\u17b6 \u1780\u17b6\u17c1"), "\u1780\u17c4 \u1780\u17c4")
        self.assertEqual(counts["vowel-encoding"], 2)

    def test_typing_order(self):
        counts = Counter()
        # vowel typed before the subscript; subscript រ typed before another subscript
        self.assertEqual(cleaner.clean_text("\u179f\u17b8\u17d2\u179a", counts=counts), "\u179f\u17d2\u179a\u17b8")
        self.assertEqual(cleaner.clean_text("\u179f\u17d2\u179a\u17d2\u178f\u17b8"), "\u179f\u17d2\u178f\u17d2\u179a\u17b8")
        # ំ before ា, and ះ before the vowel
        self.assertEqual(cleaner.clean_text("\u1785\u17c6\u17b6 \u1793\u17c7\u17c1"), "\u1785\u17b6\u17c6 \u1793\u17c1\u17c7")
        # register shifter typed after the vowel
        self.assertEqual(cleaner.clean_text("\u179f\u17b8\u17ca"), "\u179f\u17ca\u17b8")
        self.assertEqual(counts["typing-order"], 1)

    def test_correct_text_is_unchanged(self):
        counts = Counter()
        text = "ប្រទេសកម្ពុជា ស្ត្រី ចាំ នេះ កើត ទៅ ប៉ុន្តែ ស៊ី សម្ដេច អ្នកស្រុក ក្រុមហ៊ុន"
        text = text.replace("ម្ដ", "ម្ត")
        self.assertEqual(cleaner.clean_text(text, counts=counts), text)
        self.assertEqual(sum(counts.values()), 0)

    def test_repeated_and_deprecated(self):
        self.assertEqual(cleaner.clean_text("\u1780\u17b6\u17b6 \u1780\u17d2\u17d2\u179a"), "\u1780\u17b6 \u1780\u17d2\u179a")
        self.assertEqual(cleaner.clean_text("\u17a3 \u17a4 \u1780\u17b4\u17b5"), "\u17a2 \u17a2\u17b6 \u1780")
        self.assertEqual(cleaner.clean_text("\u1780\u17c1\u17c1"), "\u1780\u17c1\u17c1")

    def test_subscript_da_ta(self):
        self.assertEqual(cleaner.clean_text("\u179f\u17d2\u178a\u17b8"), "\u179f\u17d2\u178f\u17b8")
        self.assertEqual(cleaner.clean_text("\u1781\u178e\u17d2\u178f"), "\u1781\u178e\u17d2\u178a")


class SplitSentencesTests(unittest.TestCase):
    def test_splits_on_khmer_marks_and_lines(self):
        text = "ប្រយោគទីមួយ។ ប្រយោគទីពីរ? ចប់៕\nបន្ទាត់ថ្មី"
        self.assertEqual(
            cleaner.split_sentences(text),
            ["ប្រយោគទីមួយ។", "ប្រយោគទីពីរ?", "ចប់៕", "បន្ទាត់ថ្មី"],
        )

    def test_etc_and_quotes(self):
        text = "មានឆ្មា ឆ្កែ ។ល។ នៅផ្ទះ។ គាត់ថា «ទៅ។» រួចទៅ ។"
        self.assertEqual(
            cleaner.split_sentences(text),
            ["មានឆ្មា ឆ្កែ ។ល។ នៅផ្ទះ។", "គាត់ថា «ទៅ។»", "រួចទៅ ។"],
        )

    def test_latin_full_stop_does_not_split(self):
        text = "តម្លៃ 3.5 ដុល្លារ របស់ U.S. ខ្ពស់។"
        self.assertEqual(cleaner.split_sentences(text), [text])


class ZeroWidthJoinerTests(unittest.TestCase):
    def test_zwj_removed_even_between_khmer(self):
        counts = Counter()
        self.assertEqual(cleaner.clean_text("ក‍ខ ប្‍រ", counts=counts), "កខ ប្រ")
        self.assertEqual(counts["‍"], 2)

    def test_zwnj_still_kept_between_khmer(self):
        self.assertEqual(cleaner.clean_text("ប‌ក"), "ប‌ក")


class BoilerplateTests(unittest.TestCase):
    ADVERT = ("មធ្យោបាយចូលរួមសម្រាប់ប្រិយមិត្ត៖ ទូរស័ព្ទ ០១២ ៥១ ៥១ ៩៤ ហ្វេសប៊ុក "
              "facebook.com/voakhmer អ៊ីម៉េល hellovoa@voanews.com")

    def test_advert_line_removed(self):
        counts = Counter()
        text = "ប្រយោគទីមួយ។\n" + self.ADVERT + "\nប្រយោគទីពីរ។"
        self.assertEqual(cleaner.remove_boilerplate(text, counts), "ប្រយោគទីមួយ។\nប្រយោគទីពីរ។")
        self.assertEqual(counts["advert"], 1)

    def test_advert_found_by_any_one_marker(self):
        for line in ("ទូរស័ព្ទ ០១២ ៥១ ៥១ ៩៤", "Facebook.com/VOAKhmer", "hellovoa@voanews.com"):
            self.assertEqual(cleaner.remove_boilerplate("ក។\n" + line), "ក។")

    # Fix 1: VOA video-player placeholder.
    def test_media_placeholder_removed(self):
        counts = Counter()
        text = "ប្រយោគ។\nNo media source currently available\nប្រយោគទីពីរ។"
        self.assertEqual(cleaner.remove_boilerplate(text, counts), "ប្រយោគ។\nប្រយោគទីពីរ។")
        self.assertEqual(counts["media-placeholder"], 1)

    def test_media_placeholder_phrase_inside_text_kept(self):
        text = "គាត់ថា No media source currently available ក្នុងវីដេអូ។"
        self.assertEqual(cleaner.remove_boilerplate(text), text)

    def test_translator_credit_line_removed(self):
        counts = Counter()
        text = "ប្រយោគ។\nប្រែសម្រួលដោយ ភី សុភាដា\nប្រែសម្រួលដោយលោក ឈឹម សុមេធ៕"
        self.assertEqual(cleaner.remove_boilerplate(text, counts), "ប្រយោគ។")
        self.assertEqual(counts["translator-credit"], 2)

    def test_translator_credit_after_sentence_end_removed(self):
        text = "ប្រយោគចុងក្រោយ»៕ ប្រែសម្រួលដោយ សឹង សុផាត"
        self.assertEqual(cleaner.remove_boilerplate(text), "ប្រយោគចុងក្រោយ»៕")

    def test_translator_phrase_inside_sentence_kept(self):
        text = "លោកបាននិយាយដោយត្រូវបានប្រែសម្រួលដោយអ្នកបកប្រែថា ល្អ។"
        self.assertEqual(cleaner.remove_boilerplate(text), text)


class JoinLinesTests(unittest.TestCase):
    # A broken line with more than 40 Khmer characters.
    LONG = "ប្រជាពលរដ្ឋខ្មែររាប់ពាន់នាក់នៅក្នុងខេត្តសៀមរាបនិងខេត្តបាត់ដំបង"
    SHORT = "ការបារម្ភពីព័ត៌មានសម្ងាត់"  # heading-like: 10-39 Khmer characters

    def test_line_lengths_used_by_tests(self):
        self.assertGreaterEqual(cleaner.khmer_chars(self.LONG), 40)
        self.assertTrue(10 <= cleaner.khmer_chars(self.SHORT) < 40)

    def test_broken_sentence_joined(self):
        counts = Counter()
        text = self.LONG + "\nបានចូលរួម។\nប្រយោគថ្មី។"
        self.assertEqual(cleaner.join_lines(text, counts), self.LONG + " បានចូលរួម។\nប្រយោគថ្មី។")
        self.assertEqual(counts["joined-long"], 1)

    def test_colon_line_joined_to_quote(self):
        counts = Counter()
        text = "ប្រយោគមុន។\nលោកថា៖\n«យើងនឹងទៅ។»"
        self.assertEqual(cleaner.join_lines(text, counts), "ប្រយោគមុន។\nលោកថា៖ «យើងនឹងទៅ។»")
        self.assertEqual(counts["joined-colon"], 1)

    def test_lines_ending_a_sentence_not_joined(self):
        text = "ក។\nខ៕\nគ៚\nឃ?\nង!\nច។»\nឆ"
        self.assertEqual(cleaner.join_lines(text), text)

    def test_several_lines_joined(self):
        text = self.LONG + "\n" + self.SHORT + "\nនិងបន្តទៀត។\nឃ"
        self.assertEqual(cleaner.join_lines(text), self.LONG + " " + self.SHORT + " និងបន្តទៀត។\nឃ")

    # Fix 2: fewer than 10 Khmer characters -> not joined.
    def test_short_line_not_joined(self):
        counts = Counter()
        text = "ប្រយោគមុន។\nVOA News\n" + self.LONG + "។"
        self.assertEqual(cleaner.join_lines(text, counts), text)
        self.assertEqual(counts["kept-short-line"], 1)

    def test_short_line_is_dropped_in_records(self):
        record = {"id": "1", "text": "ថ្ងៃទី១\n" + self.LONG + "។"}
        texts = [r["text"] for r in cleaner.sentence_records(record, "x")]
        self.assertEqual(texts, [self.LONG + "។"])

    # Fix 3: a short line that starts a paragraph is a heading -> not joined.
    def test_heading_after_sentence_end_not_joined(self):
        counts = Counter()
        text = "ប្រយោគមុន។\n" + self.SHORT + "\n" + self.LONG + "។"
        self.assertEqual(cleaner.join_lines(text, counts), text)
        self.assertEqual(counts["kept-heading"], 1)

    def test_heading_as_first_line_not_joined(self):
        text = self.SHORT + "\n" + self.LONG + "។"
        self.assertEqual(cleaner.join_lines(text), text)

    def test_heading_after_another_heading_not_joined(self):
        text = self.SHORT + "\n" + self.SHORT + "\n" + self.LONG + "។"
        self.assertEqual(cleaner.join_lines(text), text)

    def test_short_line_inside_broken_sentence_still_joined(self):
        counts = Counter()
        text = self.LONG + "\n" + self.SHORT + "\nបន្ត។"
        self.assertEqual(cleaner.join_lines(text, counts), self.LONG + " " + self.SHORT + " បន្ត។")
        self.assertEqual(counts["joined-short"], 1)

    def test_short_colon_line_still_joined(self):
        text = "ប្រយោគមុន។\nលោកថា៖\n«ល្អ។»"
        self.assertEqual(cleaner.join_lines(text), "ប្រយោគមុន។\nលោកថា៖ «ល្អ។»")

    def test_sentence_records_keep_broken_sentence_whole(self):
        record = {"id": "1", "text": "លោកមានប្រសាសន៍ថា៖\n«យើងនឹងទៅផ្ទះវិញ។»\nប្រែសម្រួលដោយ ភី សុភាដា"}
        texts = [r["text"] for r in cleaner.sentence_records(record, "x")]
        self.assertEqual(texts, ["លោកមានប្រសាសន៍ថា៖ «យើងនឹងទៅផ្ទះវិញ។»"])


class SentenceRecordTests(unittest.TestCase):
    RECORD = {
        "id": "42",
        "source": "sample",
        "url": "https://example.org/x",
        "title": "ចំណងជើង",
        "licence": "CC BY-SA 4.0",
        "text": "នេះ\u200bជា\u200bប្រយោគ\u200bទីមួយ។ English only. ខ្លី។\nនេះជាប្រយោគទីពីរ។",
        "html_file": "x.html",
    }

    def test_records(self):
        counts = Counter()
        records = list(cleaner.sentence_records(self.RECORD, "sample", counts=counts))
        self.assertEqual([r["id"] for r in records], ["sample-42-0001", "sample-42-0002"])
        self.assertEqual(records[0]["text"], "នេះជាប្រយោគទីមួយ។")
        self.assertEqual(records[1]["text"], "នេះជាប្រយោគទីពីរ។")
        self.assertEqual(records[0]["licence"], "CC BY-SA 4.0")
        self.assertIs(records[0]["changed"], True)
        self.assertNotIn("html_file", records[0])
        self.assertEqual(counts["short-sentence"], 1)

    def test_cli_writes_one_sentence_per_line(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "sample.jsonl"
            source.write_text(
                json.dumps(self.RECORD, ensure_ascii=False) + "\n\n", encoding="utf-8"
            )
            out_dir = Path(folder) / "out"
            code = cleaner.main(["--input", str(source), "--output-dir", str(out_dir)])
            self.assertEqual(code, 0)
            lines = (out_dir / "sample_sentences.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[1])["sentence_index"], 2)


if __name__ == "__main__":
    unittest.main()
