import json
import tempfile
import unittest
from pathlib import Path

from collector import voa_khmer_scraper as voa


KHMER_TEXT = "ខ្មែរជាភាសាមួយដែលមានអក្សរផ្ទាល់ខ្លួន។ " * 12


class VoaCollectorTests(unittest.TestCase):
    def test_article_url_filter(self):
        self.assertTrue(voa.is_article_url("/a/example-title/12345.html"))
        self.assertTrue(voa.is_article_url("/a/12345.html"))
        self.assertTrue(voa.is_likely_text_url("https://khmer.voanews.com/a/example-title/12345.html"))
        self.assertFalse(voa.is_likely_text_url("https://khmer.voanews.com/a/12345.html"))
        self.assertFalse(voa.is_article_url("/z/2277"))
        self.assertFalse(voa.is_article_url("https://example.com/a/12345.html"))

    def test_extract_article(self):
        html = f"""
        <html><head>
          <meta name="Author" content="VOA Khmer">
          <meta property="article:published_time" content="2026-01-02T03:04:05Z">
        </head><body>
          <h1>ចំណងជើង</h1>
          <div id="article-content"><div class="wsw">
            <p>{KHMER_TEXT}</p>
          </div></div>
        </body></html>
        """
        record, reason = voa.extract_article(html, "https://khmer.voanews.com/a/test/12345.html")
        self.assertEqual(reason, "")
        self.assertIsNotNone(record)
        self.assertEqual(record["id"], "12345")
        self.assertEqual(record["author"], "VOA Khmer")
        self.assertIn("ខ្មែរ", record["text"])

    def test_wire_article_is_skipped(self):
        html = f"""
        <h1>ចំណងជើង</h1>
        <div id="article-content"><div class="wsw">
          <p>Reuters {KHMER_TEXT}</p>
        </div></div>
        """
        record, reason = voa.extract_article(html, "https://khmer.voanews.com/a/12345.html")
        self.assertIsNone(record)
        self.assertIn("wire", reason)

    def test_parse_gzip_sitemap(self):
        xml = b"""<?xml version='1.0'?>
        <urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'
                xmlns:image='http://www.google.com/schemas/sitemap-image/1.1'>
          <url><loc>https://khmer.voanews.com/a/123.html</loc>
            <image:image><image:loc>https://khmer.voanews.com/a/999.html</image:loc></image:image>
          </url>
        </urlset>"""
        import gzip

        root_type, locations = voa._sitemap_locations(gzip.compress(xml))
        self.assertEqual(root_type, "urlset")
        self.assertEqual(locations, ["https://khmer.voanews.com/a/123.html"])


def voa_page(paragraphs, ld_json=""):
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    script = f'<script type="application/ld+json">{ld_json}</script>' if ld_json else ""
    return f"""<html><head>{script}
      <meta property="article:published_time" content="2015-05-06T00:00:00Z">
    </head><body><h1>ចំណងជើង</h1>
      <div id="article-content"><div class="wsw">{body}</div></div>
    </body></html>"""


URL = "https://khmer.voanews.com/a/test/12345.html"


class VoaSectionAndWireTests(unittest.TestCase):
    def test_section_from_json_ld(self):
        ld = json.dumps({"@type": "NewsArticle", "articleSection": "សុខភាព"})
        record, reason = voa.extract_article(voa_page([KHMER_TEXT], ld), URL)
        self.assertEqual(reason, "")
        self.assertEqual(record["section"], "សុខភាព")

    def test_section_in_graph_list_and_zwsp_removed(self):
        ld = json.dumps({"@graph": [{"@type": "WebPage"},
                                    {"articleSection": ["Asia\u200bNews"]}]})
        record, _ = voa.extract_article(voa_page([KHMER_TEXT], ld), URL)
        self.assertEqual(record["section"], "AsiaNews")

    def test_missing_section_is_empty(self):
        record, _ = voa.extract_article(voa_page([KHMER_TEXT]), URL)
        self.assertEqual(record["section"], "")

    def test_wire_credit_at_end_is_skipped(self):
        for credit in (
            "ព័ត៌មានខ្លះផ្តល់ដោយទីភ្នាក់ងារព័ត៌មាន AP, AFP និង Reuters",
            "ព័ត៌មានខ្លះដកស្រង់ពីThe Associated Press",
            "ព័ត៌មានខ្លះពី Agence France-Presse",
            "ព័ត៌មានខ្លះពីAFPនិងរ៉យទ័រ",
        ):
            paragraphs = [KHMER_TEXT] * 6 + [credit]
            record, reason = voa.extract_article(voa_page(paragraphs), URL)
            self.assertIsNone(record, credit)
            self.assertIn("credit at end", reason)

    def test_agency_cited_as_source_in_middle_is_skipped(self):
        for citation in (
            "នេះបើយោងតាមសេចក្ដីរាយការណ៍របស់ទីភ្នាក់ងារព័ត៌មាន AP។",
            "ដោយឡែក ទីភ្នាក់ងារព័ត៌មាន Reuters បានរាយការណ៍ថា លោកនឹងមក។",
            "លោកបានប្រាប់សារព័ត៌មាន The Associated Press ថា «ល្អ»។",
            "នេះបើតាមទីភ្នាក់ងារព័ត៌មាន AFP ចេញផ្សាយកាលពីខែធ្នូ។",
            "Reuters បានរាយការណ៍ថា លោកនឹងមក។",
            "ក្នុងលិខិតដែល\u200bទីភ្នាក់ងារ\u200bសារព័ត៌មាន AP ទទួលបាន។",
        ):
            paragraphs = [KHMER_TEXT] * 3 + [citation] + [KHMER_TEXT] * 4
            record, reason = voa.extract_article(voa_page(paragraphs), URL)
            self.assertIsNone(record, citation)
            self.assertIn("cited as a source", reason)

    def test_agency_name_in_middle_is_not_a_credit(self):
        paragraphs = [KHMER_TEXT] * 3 + ["Reuters"] + [KHMER_TEXT] * 4
        record, reason = voa.extract_article(voa_page(paragraphs), URL)
        self.assertEqual(reason, "")

    def test_similar_latin_words_are_not_credits(self):
        paragraphs = [KHMER_TEXT] * 3 + ["ប្រទេស Japan និង CAP និង APEC និង apple"]
        record, reason = voa.extract_article(voa_page(paragraphs), URL)
        self.assertEqual(reason, "")
        self.assertIsNotNone(record)


class VoaKhmerOnlyTests(unittest.TestCase):
    def test_english_section_is_skipped(self):
        ld = json.dumps({"articleSection": "VOA Khmer in English"})
        record, reason = voa.extract_article(voa_page([KHMER_TEXT], ld), URL)
        self.assertIsNone(record)
        self.assertIn("excluded section", reason)

    def test_mostly_english_body_is_skipped(self):
        english = "Cambodia's government said on Monday that it will hold talks. " * 10
        record, reason = voa.extract_article(voa_page([english, "ខ្មែរ"]), URL)
        self.assertIsNone(record)
        self.assertIn("not Khmer", reason)

    def test_khmer_body_with_some_latin_is_kept(self):
        paragraphs = [KHMER_TEXT, "លោក Donald Trump និង Joe Biden"]
        record, reason = voa.extract_article(voa_page(paragraphs), URL)
        self.assertEqual(reason, "")
        self.assertIsNotNone(record)

    def test_khmer_share_ignores_spaces_and_zero_width(self):
        self.assertEqual(voa.khmer_share("ក\u200b ខ\n"), 1.0)
        self.assertEqual(voa.khmer_share("កabខ"), 0.5)
        self.assertEqual(voa.khmer_share(""), 0.0)


class VoaFavourEconomyTests(unittest.TestCase):
    def test_economy_slugs(self):
        base = "https://khmer.voanews.com/a/{}/1.html"
        self.assertTrue(voa.is_economy_url(base.format("cambodia-raises-garment-workers-minimum-wage")))
        self.assertTrue(voa.is_economy_url(base.format("us-china-trade-talks")))
        self.assertFalse(voa.is_economy_url(base.format("fbi-investigating-attack")))
        self.assertFalse(voa.is_economy_url("https://khmer.voanews.com/a/1.html"))

    def test_favour_order_share_and_keeps_everything(self):
        order = [f"e{i}" if i % 10 == 0 else f"o{i}" for i in range(100)]
        result = voa.favour_order(order, lambda u: u.startswith("e"), 0.25)
        self.assertEqual(sorted(result), sorted(order))
        self.assertEqual(sum(u.startswith("e") for u in result[:20]), 5)
        favoured = [u for u in result if u.startswith("e")]
        self.assertEqual(favoured, [u for u in order if u.startswith("e")])

    def test_zero_share_keeps_order(self):
        order = ["a", "b", "c"]
        self.assertEqual(voa.favour_order(order, lambda u: u == "c", 0), order)


class VoaSpreadTests(unittest.TestCase):
    URLS = [f"https://khmer.voanews.com/a/story-{i}/{i}.html" for i in range(1000, 2000)]

    def test_same_seed_same_order(self):
        self.assertEqual(voa.spread_order(self.URLS, 42), voa.spread_order(self.URLS, 42))
        self.assertNotEqual(voa.spread_order(self.URLS, 42), voa.spread_order(self.URLS, 7))

    def test_keeps_every_url_once(self):
        order = voa.spread_order(self.URLS + self.URLS[:10], 42)
        self.assertEqual(sorted(order), sorted(self.URLS))

    def test_first_picks_come_from_all_time_ranges(self):
        order = voa.spread_order(self.URLS, 42, buckets=10)
        first_ten = sorted(voa.article_id(url) // 100 for url in order[:10])
        self.assertEqual(first_ten, list(range(10, 20)))

    def test_slugged_urls_first_within_a_range(self):
        urls = ["https://khmer.voanews.com/a/1.html", "https://khmer.voanews.com/a/x/2.html"]
        self.assertEqual(voa.spread_order(urls, 42, buckets=1)[0], urls[1])


def rec(aid, year, section="A"):
    return {"url": f"https://khmer.voanews.com/a/{aid}.html",
            "publication_date": f"{year}-01-01T00:00:00Z", "section": section}


class VoaLimitsTests(unittest.TestCase):
    def test_min_year(self):
        limits = voa.Limits(min_year=2010)
        self.assertIn("before 2010", limits.check(rec(1, 2009)))
        self.assertEqual(limits.check(rec(2, 2010)), "")
        self.assertEqual(limits.check({"url": "x"}), "no publication date")

    def test_max_per_year(self):
        limits = voa.Limits(max_per_year=2)
        for aid in (1, 2):
            self.assertEqual(limits.check(rec(aid, 2015)), "")
            limits.add(rec(aid, 2015))
        self.assertIn("2015", limits.check(rec(3, 2015)))
        self.assertEqual(limits.check(rec(4, 2016)), "")

    def test_max_per_section(self):
        limits = voa.Limits(max_per_section=1)
        limits.add(rec(1, 2015, "Health"))
        self.assertIn("section", limits.check(rec(2, 2016, "Health")))
        self.assertEqual(limits.check(rec(3, 2016, "Economy")), "")

    def test_skip_without_download_inside_old_or_full_year_range(self):
        limits = voa.Limits(min_year=2010, max_per_year=3)
        for aid in (100, 150, 200):
            limits.check(rec(aid, 2005))  # seen, dropped: too old
        for aid in (500, 550, 600):
            limits.add(rec(aid, 2015))  # 2015 is now full
        self.assertIn("before 2010", limits.skip_before_download("https://khmer.voanews.com/a/120.html"))
        self.assertIn("before 2010", limits.skip_before_download("https://khmer.voanews.com/a/50.html"))
        self.assertIn("2015", limits.skip_before_download("https://khmer.voanews.com/a/520.html"))
        self.assertEqual(limits.skip_before_download("https://khmer.voanews.com/a/300.html"), "")
        self.assertEqual(limits.skip_before_download("https://khmer.voanews.com/a/700.html"), "")

    def test_one_wrongly_dated_article_does_not_block_ids(self):
        limits = voa.Limits(min_year=2010)
        limits.check(rec(9000, 2003))
        self.assertEqual(limits.skip_before_download("https://khmer.voanews.com/a/5000.html"), "")


class VoaExcludeTests(unittest.TestCase):
    def test_existing_urls_reads_several_files(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.jsonl", Path(folder) / "b.jsonl"
            a.write_text(json.dumps({"url": "u1"}) + "\n\n", encoding="utf-8")
            b.write_text(json.dumps({"url": "u2"}) + "\n", encoding="utf-8")
            self.assertEqual(voa.existing_urls(a, b, Path(folder) / "missing.jsonl"), {"u1", "u2"})

    def test_options_parse(self):
        args = voa.parse_args(["--spread", "--seed", "7", "--min-year", "2010",
                               "--max-per-year", "40", "--max-per-section", "80",
                               "--exclude", "a.jsonl", "b.jsonl"])
        self.assertTrue(args.spread)
        self.assertEqual((args.seed, args.min_year, args.max_per_year, args.max_per_section),
                         (7, 2010, 40, 80))
        self.assertEqual(args.exclude, [Path("a.jsonl"), Path("b.jsonl")])

    def test_exclude_must_exist_and_differ_from_out(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out.jsonl"
            with self.assertRaises(SystemExit):
                voa.main(["--exclude", str(Path(folder) / "missing.jsonl"), "--out", str(out)])
            out.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit):
                voa.main(["--exclude", str(out), "--out", str(out)])



if __name__ == "__main__":
    unittest.main()
