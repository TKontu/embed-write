"""D-016 MinerU native adapter tests. content_list fixtures are synthetic, LLM-built; no network."""
from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from experiments import ingest, mineru_native as mn

BLOCKS = [
    {"type": "header", "text": "Running Head"},
    {"type": "text", "text": "Intro Title", "text_level": 1},
    {"type": "text", "text": "Sub part", "text_level": 2},
    {"type": "text", "text": "A plain paragraph."},
    {"type": "list", "list_items": ["first item", "second item"]},
    {"type": "equation", "text": "$$\nE = mc^2\n$$", "text_format": "latex"},
    {"type": "table", "table_caption": ["Table 1: Results"],
     "table_body": "<table><tr><th>Name</th><th>Value</th></tr>"
                   "<tr><td>alpha</td><td>1 &amp; 2</td></tr></table>",
     "table_footnote": ["Source: synthetic."]},
    {"type": "image", "image_caption": ["Figure 1: A diagram."], "img_path": "images/x.jpg"},
    {"type": "chart", "chart_caption": []},
    {"type": "page_number", "text": "3"},
    {"type": "footer", "text": "Footer text"},
    {"type": "page_number", "text": "4"},
    {"type": "aside_text", "text": "Side note."},
    {"type": "mystery", "text": "Kept text."},
    "not a dict",
]


class MappingTest(unittest.TestCase):
    def setUp(self):
        self.md, self.dropped = mn.content_list_to_markdown(BLOCKS, ingest._md_escape, ingest._table)

    def test_every_block_type(self):
        md = self.md
        self.assertTrue(md.startswith("# Intro Title\n\n## Sub part\n\nA plain paragraph.\n\n"))
        self.assertIn("first item\nsecond item", md)
        self.assertIn("$$\nE = mc^2\n$$", md)
        self.assertIn("Table 1: Results\n\n| Name | Value |\n| --- | --- |\n| alpha | 1 & 2 |", md)
        self.assertIn("Source: synthetic.", md)
        self.assertIn("Figure: Figure 1: A diagram.", md)
        self.assertIn("\\[chart\\]", md)
        self.assertIn("Side note.", md)
        self.assertIn("Kept text.", md)
        self.assertEqual(ingest.count_headings(md), 2)

    def test_chrome_dropped_and_counted(self):
        for s in ("Running Head", "Footer text", "\n3\n", "\n4\n"):
            self.assertNotIn(s, self.md)
        self.assertEqual(self.dropped, {"footer": 1, "header": 1, "page_number": 2})

    def test_heading_level_capped_and_body_escaped(self):
        md, _ = mn.content_list_to_markdown(
            [{"type": "text", "text": "Deep", "text_level": 9},
             {"type": "text", "text": "# not a heading", "text_level": 0}], ingest._md_escape)
        self.assertEqual(md, "###### Deep\n\n\\# not a heading\n")

    def test_envelope_with_string_content_list(self):
        raw = {"results": {"doc": {"content_list": json.dumps(BLOCKS[:2])}}}
        self.assertEqual(len(mn.content_list_of(raw)), 2)
        with self.assertRaises(ValueError):
            mn.content_list_of({"results": {}})

    def test_request_fields(self):
        body, ctype = mn._multipart(b"%PDF-data", "r.pdf")
        self.assertTrue(ctype.startswith("multipart/form-data; boundary="))
        for name, value in mn.FIELDS:
            self.assertIn(f'name="{name}"\r\n\r\n{value}\r\n'.encode(), body)
        self.assertIn(b'name="files"; filename="r.pdf"', body)
        self.assertEqual(dict(mn.FIELDS), {"backend": "pipeline", "lang_list": "en",
                                           "return_content_list": "true", "return_images": "true"})

    def test_settings(self):
        with mock.patch.dict(os.environ, {"PARSER_BASE_URL": "", "PARSER_TIMEOUT_S": ""}):
            self.assertEqual(mn.settings(), ("", 300.0))
        with mock.patch.dict(os.environ, {"PARSER_BASE_URL": " http://h:1 ", "PARSER_TIMEOUT_S": "7"}):
            self.assertEqual(mn.settings(), ("http://h:1", 7.0))

    def test_retry_timeout(self):
        env = {"PARSER_TIMEOUT_S": ""}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("PARSER_RETRY_TIMEOUT_S", None)
            self.assertEqual(mn.retry_timeout(300.0), 900.0)  # unset
        for raw, first, want in (("", 300.0, 900.0), ("abc", 300.0, 900.0), ("1200", 300.0, 1200.0),
                                 ("60", 300.0, 300.0), ("nan", 300.0, 900.0), ("-5", 1.0, 900.0),
                                 ("", 1000.0, 1000.0)):
            with mock.patch.dict(os.environ, {"PARSER_RETRY_TIMEOUT_S": raw}):
                self.assertEqual(mn.retry_timeout(first), want, raw)

    def test_outage_wait(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("PARSER_OUTAGE_WAIT_S", None)
            self.assertEqual(mn.outage_wait_s(), 300.0)  # unset
        for raw, want in (("", 300.0), ("abc", 300.0), ("nan", 300.0), ("inf", 300.0),
                          ("-inf", 300.0), ("-5", 300.0), ("0", 0.0), ("45", 45.0), (" 12.5 ", 12.5)):
            with mock.patch.dict(os.environ, {"PARSER_OUTAGE_WAIT_S": raw}):
                self.assertEqual(mn.outage_wait_s(), want, raw)

    def test_health_ok(self):
        class R:
            def __init__(self, status): self.status = status
            def __enter__(self): return self
            def __exit__(self, *a): return False
        seen = []

        def fake(req, timeout):
            seen.append((req.get_method(), req.full_url, timeout))
            return R(200)
        with mock.patch.object(mn.urllib.request, "urlopen", side_effect=fake):
            self.assertTrue(mn.health_ok("http://h:1/", 5.0))
        self.assertEqual(seen, [("GET", "http://h:1/health", 5.0)])
        with mock.patch.object(mn.urllib.request, "urlopen", return_value=R(204)):
            self.assertFalse(mn.health_ok("http://h:1", 5.0))
        for exc in (OSError("x"), ValueError("x"), mn.urllib.error.URLError("x")):
            with mock.patch.object(mn.urllib.request, "urlopen", side_effect=exc):
                self.assertFalse(mn.health_ok("http://h:1", 5.0))


if __name__ == "__main__":
    unittest.main()


def _roundtrip_ok(test, md):
    """Write md to a temp file and require docmodel's check_roundtrip to accept it."""
    import tempfile
    from pathlib import Path
    if ingest.roundtrip_unavailable_reason():
        test.skipTest(ingest.roundtrip_unavailable_reason())
    d = Path(tempfile.mkdtemp())
    p = d / "f.md"
    p.write_text(md, encoding="utf-8")
    r = ingest.check_roundtrip([str(p)])[str(p)]
    test.assertTrue(r["parses"] and r["roundtrip_idempotent"], r)


class R258ReflowTest(unittest.TestCase):
    """R258/A1 (CO-04 c): plain heading text, one line per MinerU text block. Synthetic fixtures."""

    def conv(self, blocks):
        return mn.content_list_to_markdown(blocks, ingest._md_escape, ingest._table,
                                           heading_escape=ingest._md_heading_escape)[0]

    def test_numbered_headings_not_line_start_escaped(self):
        md = self.conv([{"type": "text", "text": t, "text_level": 1}
                        for t in ("1. Intro", "2.1 Method", "3) Results")])
        self.assertEqual(md, "# 1. Intro\n\n# 2.1 Method\n\n# 3) Results\n")
        self.assertEqual(ingest.count_headings(md), 3)
        _roundtrip_ok(self, md)

    def test_heading_inline_specials_still_escaped(self):
        md = self.conv([{"type": "text", "text": "a*b_c [d]", "text_level": 2}])
        self.assertEqual(md, "## a\\*b\\_c \\[d\\]\n")
        _roundtrip_ok(self, md)

    def test_text_caption_footnote_collapsed_to_one_line(self):
        md = self.conv([
            {"type": "text", "text": "line one\nline two\n  line three"},
            {"type": "image", "image_caption": ["cap\npart"], "image_footnote": ["foot\nnote"]},
            {"type": "table", "table_caption": ["t\ncap"], "table_body": "", "table_footnote": ["tf\nx"]},
        ])
        self.assertEqual(md, "line one line two line three\n\nFigure: cap part\n\nfoot note\n\n"
                             "t cap\n\ntf x\n")
        _roundtrip_ok(self, md)

    def test_list_keeps_one_item_per_line(self):
        md = self.conv([{"type": "list", "list_items": ["first item", "second item"]}])
        self.assertEqual(md, "first item\nsecond item\n")
        _roundtrip_ok(self, md)


class UrlUnderscoreTest(unittest.TestCase):
    """CO-04 (R262/A2): bare URLs keep `_` through the MinerU ingest path. Synthetic, LLM-built
    fixtures; posted through _convert_pdf_mineru with post_file_parse mocked."""

    def _md(self, blocks):
        raw = {"results": {"probe": {"content_list": blocks}}}
        with mock.patch.object(mn, "post_file_parse", return_value=raw), \
                mock.patch("pathlib.Path.read_bytes", return_value=b"%PDF"):
            md, _, _ = ingest._convert_pdf_mineru(ingest.Path("x.pdf"), "http://h:1", 1.0, 1.0)
        return md

    def test_url_underscore_kept(self):
        md = self._md([{"type": "text", "text": "See https://example.org/a_b/c_d.html now."}])
        self.assertEqual(md, "See https://example.org/a_b/c_d.html now.\n")

    def test_converter_backslash_underscore_undone(self):
        md = self._md([{"type": "text", "text": r"Data at www.example.org/x\_y\_z and (http://ex.org/p\_q)."},
                       {"type": "list", "list_items": [r"http://ex.org/l\_i"]},
                       {"type": "text", "text": r"Ref www.ex.org/h\_d", "text_level": 1}])
        self.assertEqual(md, "Data at www.example.org/x_y_z and (http://ex.org/p_q).\n\n"
                             "http://ex.org/l_i\n\n# Ref www.ex.org/h_d\n")

    def test_non_url_underscore_unchanged_from_base(self):
        # Expected strings are the base (af0e619) output, written out.
        cases = {
            "snake_case and _emph_ here": r"snake\_case and \_emph\_ here",
            r"a \_ b": r"a \\\_ b",
            "http_not_url x": r"http\_not\_url x",
            "<https://ex.org/a> 1 & 2 &amp; *s*": r"\<https://ex.org/a\> 1 & 2 \&amp; \*s\*",
            r"path C:\_dir": r"path C:\\\_dir",
            # not a GFM autolink start / host with `_`: escaped as before; R264/A2: a trailing
            # `_` that cannot open emphasis stays bare (GFM keeps it outside the link target)
            "xhttp://ex.org/a_b": r"xhttp://ex.org/a\_b",
            "https://ex_ample.org/a_b": r"https://ex\_ample.org/a\_b",
            "https://ex.org/a_ end_": r"https://ex.org/a_ end\_",
        }
        for text, want in cases.items():
            self.assertEqual(self._md([{"type": "text", "text": text}]), want + "\n", text)

    def test_angle_bracketed_url(self):
        # `<`/`>` stay escaped as at base; only the `_` inside the http(s) URL changes.
        md = self._md([{"type": "text", "text": r"At <https://ex.org/a\_b>. <www.ex.org/c_d>"}])
        self.assertEqual(md, r"At \<https://ex.org/a_b\>. \<www.ex.org/c\_d\>" + "\n")

    def test_shared_escape_url_only(self):
        self.assertEqual(ingest._md_escape("go https://ex.org/a_b *x*"), r"go https://ex.org/a_b \*x\*")
        self.assertEqual(ingest._md_escape(r"keep https://ex.org/a\_b"), r"keep https://ex.org/a\\\_b")
