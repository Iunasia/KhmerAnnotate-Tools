import unittest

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



if __name__ == "__main__":
    unittest.main()
