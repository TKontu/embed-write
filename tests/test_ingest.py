"""CO-04 ingestion tests. Fixtures are synthetic and built in-test."""
from __future__ import annotations

import io
import json
import os
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
import shutil
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from experiments import ingest

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _p(text, style=None, bold=False, italic=False, numbered=False):
    ppr = ""
    inner = ""
    if style:
        inner += f'<w:pStyle w:val="{style}"/>'
    if numbered:
        inner += '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
    if inner:
        ppr = f"<w:pPr>{inner}</w:pPr>"
    rpr = ""
    if bold or italic:
        rpr = "<w:rPr>" + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + "</w:rPr>"
    return f'<w:p>{ppr}<w:r>{rpr}<w:t xml:space="preserve">{text}</w:t></w:r></w:p>'


def _mixed_p():
    return ('<w:p><w:r><w:t xml:space="preserve">Plain </w:t></w:r>'
            '<w:r><w:rPr><w:b/></w:rPr><w:t>bold</w:t></w:r>'
            '<w:r><w:t xml:space="preserve"> and </w:t></w:r>'
            '<w:r><w:rPr><w:i/></w:rPr><w:t>italic</w:t></w:r>'
            '<w:r><w:t>.</w:t></w:r></w:p>')


def _cell(t):
    return f"<w:tc>{_p(t)}</w:tc>"


def make_docx(path: Path) -> None:
    body = (_p("Title", style="Heading1") + _mixed_p() + _p("Sub", style="Heading2")
            + _p("one", style="ListParagraph") + _p("two", numbered=True)
            + "<w:tbl><w:tr>" + _cell("A") + _cell("B") + "</w:tr><w:tr>"
            + _cell("1") + _cell("2") + "</w:tr></w:tbl>")
    doc = f'<?xml version="1.0"?><w:document {W}><w:body>{body}<w:sectPr/></w:body></w:document>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", doc)


def _np(text, num_id, ilvl=0):
    return (f'<w:p><w:pPr><w:numPr><w:ilvl w:val="{ilvl}"/><w:numId w:val="{num_id}"/>'
            f'</w:numPr></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>')


def make_numbered_docx(path: Path, body: str, numbering: str | None) -> None:
    """Synthetic LLM-built DOCX with optional word/numbering.xml."""
    doc = f'<?xml version="1.0"?><w:document {W}><w:body>{body}<w:sectPr/></w:body></w:document>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", doc)
        if numbering is not None:
            z.writestr("word/numbering.xml", numbering)


def numbering_xml(fmts: dict[int, list[str]]) -> str:
    """fmts: numId -> numFmt per ilvl (abstractNumId = numId + 10)."""
    parts = []
    for num_id, levels in fmts.items():
        lvls = "".join(f'<w:lvl w:ilvl="{i}"><w:numFmt w:val="{f}"/></w:lvl>'
                       for i, f in enumerate(levels))
        parts.append(f'<w:abstractNum w:abstractNumId="{num_id + 10}">{lvls}</w:abstractNum>')
    for num_id in fmts:
        parts.append(f'<w:num w:numId="{num_id}"><w:abstractNumId w:val="{num_id + 10}"/></w:num>')
    return f'<?xml version="1.0"?><w:numbering {W}>{"".join(parts)}</w:numbering>'


EXPECTED = ("# Title\n\nPlain **bold** and *italic*.\n\n## Sub\n\n- one\n- two\n\n"
            "| A | B |\n| --- | --- |\n| 1 | 2 |\n")

HTML = ("<html><head><title>x</title><style>p{}</style></head><body>"
        "<h1>Title</h1><p>Plain <strong>bold</strong> and <em>italic</em>.</p>"
        "<h2>Sub</h2><ul><li>one</li><li>two</li></ul>"
        "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
        "</body></html>")


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[list[str]]) -> bytes:
    """Minimal valid PDF (synthetic, LLM-built): one Helvetica text stream per page."""
    n = len(pages)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [" + " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
            + f"] /Count {n} >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, lines in enumerate(pages):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        ops = "BT /F1 12 Tf 14 TL 72 720 Td " + " ".join(
            f"({_pdf_escape(t)}) Tj T*" for t in lines) + " ET" if lines else ""
        objs.append(f"<< /Length {len(ops)} >>\nstream\n{ops}\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for k, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{k} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


PDF_SKIP = "pypdf not installed"
try:
    import cryptography  # noqa: F401 - needed by pypdf to write/read AES-256 test PDFs
    HAVE_CRYPTOGRAPHY = True
except ImportError:
    HAVE_CRYPTOGRAPHY = False
AES_SKIP = "pypdf or cryptography not installed (AES-256 test PDFs need both)"
SECRET = "Confidential synthetic sentence."


def setUpModule():
    # Existing tests exercise the pypdf path; never reach a real service from the gate.
    p = mock.patch.dict(os.environ, {"PARSER_BASE_URL": ""})
    p.start()
    unittest.addModuleCleanup(p.stop)


class IngestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.src = self.tmp / "src"
        self.out = self.tmp / "out"
        self.src.mkdir()

    def run_cli(self, *extra, check=False):
        argv = ["convert", str(self.src), str(self.out), *extra]
        if not check:
            argv.append("--no-check")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(argv)
        return code, err.getvalue()

    def report(self):
        data = json.loads((self.out / "ingest_report.json").read_text())
        return {Path(f["source"]).name: f for f in data["files"]}

    def test_docx_converts(self):
        make_docx(self.src / "r.docx")
        self.assertEqual(ingest.convert_docx(self.src / "r.docx"), EXPECTED)

    def test_html_converts(self):
        self.assertEqual(ingest.convert_html(HTML), EXPECTED)

    def test_html_ordered_list(self):
        self.assertEqual(ingest.convert_html("<ol><li>a</li><li>b</li></ol>"), "1. a\n2. b\n")

    def test_txt_and_md(self):
        (self.src / "a.txt").write_text("first line\nsame para\n\n\nsecond\n")
        (self.src / "b.md").write_text("# Kept\n\nas is\n")
        code, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertEqual((self.out / "a.md").read_text(), "first line\nsame para\n\nsecond\n")
        self.assertEqual((self.out / "b.md").read_text(), "# Kept\n\nas is\n")
        rep = self.report()
        self.assertEqual(rep["a.txt"]["status"], "ok")
        self.assertEqual(rep["b.md"]["headings"], 1)
        self.assertEqual(rep["b.md"]["format"], "md")

    def test_unsupported_and_corrupt(self):
        (self.src / "x.xyz").write_text("?")
        (self.src / "bad.docx").write_bytes(b"not a zip")
        make_docx(self.src / "good.docx")
        code, _ = self.run_cli()
        self.assertEqual(code, 1)
        rep = self.report()
        self.assertEqual(rep["x.xyz"]["status"], "unsupported")
        self.assertEqual(rep["bad.docx"]["status"], "failed")
        self.assertTrue(rep["bad.docx"]["error"])
        self.assertIsNone(rep["bad.docx"]["output"])
        self.assertEqual(rep["good.docx"]["status"], "ok")
        self.assertEqual(rep["good.docx"]["headings"], 2)
        self.assertEqual((self.out / "good.md").read_text(), EXPECTED)

    def test_refuses_existing_output_without_force(self):
        (self.src / "a.txt").write_text("hi\n")
        self.assertEqual(self.run_cli()[0], 0)
        code, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("--force", err)
        self.assertEqual(self.run_cli("--force")[0], 0)

    def report_rel(self):
        data = json.loads((self.out / "ingest_report.json").read_text())
        return {Path(f["source"]).relative_to(self.src).as_posix(): f for f in data["files"]}

    def test_same_stem_one_dir_uses_full_names(self):
        (self.src / "a.txt").write_text("t\n")
        (self.src / "a.html").write_text("<p>h</p>")
        (self.src / "b.txt").write_text("b\n")
        self.assertEqual(self.run_cli()[0], 0)
        rep = self.report_rel()
        self.assertEqual(rep["a.txt"]["output"], str(self.out / "a.txt.md"))
        self.assertEqual(rep["a.html"]["output"], str(self.out / "a.html.md"))
        self.assertEqual(rep["b.txt"]["output"], str(self.out / "b.md"))
        self.assertEqual((self.out / "a.txt.md").read_text(), "t\n")
        self.assertFalse((self.out / "a.md").exists())

    def test_outputs_mirror_source_dirs(self):
        (self.src / "x" / "deep").mkdir(parents=True)
        (self.src / "y").mkdir()
        (self.src / "a.txt").write_text("top\n")
        (self.src / "x" / "deep" / "a.txt").write_text("deep\n")
        (self.src / "y" / "a.html").write_text("<p>y</p>")
        self.assertEqual(self.run_cli()[0], 0)
        rep = self.report_rel()
        self.assertEqual({e["status"] for e in rep.values()}, {"ok"})
        self.assertEqual((self.out / "a.md").read_text(), "top\n")
        self.assertEqual((self.out / "x" / "deep" / "a.md").read_text(), "deep\n")
        self.assertEqual(rep["y/a.html"]["output"], str(self.out / "y" / "a.md"))

    def test_manifest_files_skipped(self):
        (self.src / "x").mkdir()
        (self.src / "MANIFEST.md").write_text("# list\n")
        (self.src / "x" / "manifest.MD").write_text("# list\n")
        (self.src / "x" / "doc.txt").write_text("d\n")
        self.assertEqual(self.run_cli()[0], 0)  # skipped manifests alone are not an error
        rep = self.report_rel()
        for k in ("MANIFEST.md", "x/manifest.MD"):
            self.assertEqual(rep[k]["status"], "unsupported")
            self.assertEqual(rep[k]["reason"], "manifest file skipped")
            self.assertIsNone(rep[k]["output"])
        self.assertFalse((self.out / "MANIFEST.md").exists())
        self.assertEqual((self.out / "x" / "doc.md").read_text(), "d\n")
        data = json.loads((self.out / "ingest_report.json").read_text())
        self.assertEqual(data["summary"], {"ok": 1, "failed": 0, "unsupported": 2})

    def test_manifest_only_tree_exits_zero(self):
        (self.src / "MANIFEST.md").write_text("# list\n")
        self.assertEqual(self.run_cli()[0], 0)

    def test_manifest_plus_unsupported_exits_one(self):
        (self.src / "MANIFEST.md").write_text("# list\n")
        (self.src / "x.xyz").write_text("?")
        self.assertEqual(self.run_cli()[0], 1)

    def test_manifest_plus_failed_exits_one(self):
        (self.src / "MANIFEST.md").write_text("# list\n")
        (self.src / "bad.docx").write_bytes(b"not a zip")
        self.assertEqual(self.run_cli()[0], 1)
        data = json.loads((self.out / "ingest_report.json").read_text())
        self.assertEqual(data["summary"], {"ok": 0, "failed": 1, "unsupported": 1})

    def test_meta_manifest_at_root_and_subfolder_manifests_skipped(self):
        (self.src / "a").mkdir()
        (self.src / "b").mkdir()
        (self.src / "META_MANIFEST.md").write_text("# meta\n")
        (self.src / "a" / "MANIFEST.md").write_text("# list\n")
        (self.src / "b" / "MANIFEST.md").write_text("# list\n")
        (self.src / "a" / "doc.txt").write_text("d\n")
        self.assertEqual(self.run_cli()[0], 0)
        rep = self.report_rel()
        for k in ("META_MANIFEST.md", "a/MANIFEST.md", "b/MANIFEST.md"):
            self.assertEqual(rep[k]["status"], "unsupported")
            self.assertEqual(rep[k]["reason"], ingest.MANIFEST_REASON)
            self.assertIsNone(rep[k]["output"])
        self.assertFalse((self.out / "META_MANIFEST.md").exists())
        self.assertEqual(rep["a/doc.txt"]["status"], "ok")

    def test_manifest_like_names_are_documents(self):
        (self.src / "manifesto.md").write_text("# m\n")
        (self.src / "manifest-notes.md").write_text("# n\n")
        self.assertEqual(self.run_cli()[0], 0)
        rep = self.report_rel()
        for k in ("manifesto.md", "manifest-notes.md"):
            self.assertEqual(rep[k]["status"], "ok")
        self.assertTrue((self.out / "manifesto.md").exists())

    def test_suffixed_manifest_case_insensitive(self):
        (self.src / "meta_manifest.MD").write_text("# meta\n")
        (self.src / "x-Manifest.md").write_text("# meta\n")
        self.assertEqual(self.run_cli()[0], 0)
        rep = self.report_rel()
        for k in ("meta_manifest.MD", "x-Manifest.md"):
            self.assertEqual(rep[k]["reason"], ingest.MANIFEST_REASON)

    def test_residual_collision_fails_that_file_only(self):
        (self.src / "a.txt").write_text("t\n")
        (self.src / "a.html").write_text("<p>h</p>")
        (self.src / "a.txt.md").write_text("m\n")  # stem "a.txt" -> a.txt.md again
        self.run_cli()
        rep = self.report_rel()
        self.assertEqual(rep["a.txt"]["status"], "ok")
        self.assertEqual(rep["a.html"]["status"], "ok")
        self.assertEqual(rep["a.txt.md"]["status"], "failed")
        self.assertIn("collision", rep["a.txt.md"]["error"])
        self.assertEqual((self.out / "a.txt.md").read_text(), "t\n")

    @unittest.skipIf(ingest.roundtrip_unavailable_reason(), ingest.roundtrip_unavailable_reason())
    def test_roundtrip_check(self):
        make_docx(self.src / "r.docx")
        code, _ = self.run_cli(check=True)
        self.assertEqual(code, 0)
        rt = self.report()["r.docx"]["roundtrip"]
        self.assertEqual(rt, {"parses": True, "roundtrip_idempotent": True, "section_count": 2})

    def test_roundtrip_skipped_without_node(self):
        (self.src / "a.txt").write_text("hi\n")
        orig = ingest.node_available
        ingest.node_available = lambda: False
        self.addCleanup(setattr, ingest, "node_available", orig)
        self.run_cli(check=True)
        self.assertEqual(self.report()["a.txt"]["roundtrip"], "skipped: node unavailable")

    def test_roundtrip_skipped_without_docmodel_deps(self):
        (self.src / "a.txt").write_text("hi\n")
        orig_node, orig_deps = ingest.node_available, ingest.DOCMODEL_DEPS
        ingest.node_available = lambda: True
        ingest.DOCMODEL_DEPS = self.src / "no-such-node_modules"
        self.addCleanup(setattr, ingest, "node_available", orig_node)
        self.addCleanup(setattr, ingest, "DOCMODEL_DEPS", orig_deps)
        self.run_cli(check=True)
        self.assertEqual(self.report()["a.txt"]["roundtrip"],
                         "skipped: docmodel dependencies not installed")

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_two_pages_heading(self):
        (self.src / "r.pdf").write_bytes(make_pdf([
            ["1. Introduction", "", "The first page has body text."],
            ["Second page body continues here."]]))
        md = ingest.convert_pdf(self.src / "r.pdf")
        self.assertIn("## 1. Introduction\n", md)
        self.assertIn("The first page has body text.", md)
        self.assertIn("Second page body continues here.", md)

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_heading_levels_follow_numbering(self):
        (self.src / "r.pdf").write_bytes(make_pdf([
            ["1. Scope", "", "Body about scope.", "", "1.2 Details", "", "Detail body text."]]))
        md = ingest.convert_pdf(self.src / "r.pdf")
        self.assertIn("## 1. Scope\n", md)
        self.assertIn("### 1.2 Details\n", md)
        self.assertNotIn("# Body", md)

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_page_numbers_and_hyphenation(self):
        (self.src / "r.pdf").write_bytes(make_pdf([
            ["This is an exam-", "ple of joining.", "", "3"], ["Next page.", "", "- 4 -"]]))
        md = ingest.convert_pdf(self.src / "r.pdf")
        self.assertIn("example of joining.", md)
        self.assertNotRegex(md, r"(?m)^\s*-?\s*[34]\s*-?\s*$")

    def test_pdf_heading_heuristic_on_text(self):
        md = ingest.pdf_text_to_markdown(["Overview\n\nSome body sentence here.\n\nEnd."])
        self.assertTrue(md.startswith("## Overview\n"))
        self.assertTrue(md.rstrip().endswith("End."))

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_without_text_fails_with_ocr_reason(self):
        (self.src / "scan.pdf").write_bytes(make_pdf([[]]))
        self.run_cli()
        e = self.report()["scan.pdf"]
        self.assertEqual(e["status"], "failed")
        self.assertIn("no extractable text (OCR not supported)", e["error"])

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_corrupt_isolated_and_ok_counted(self):
        (self.src / "bad.pdf").write_bytes(b"%PDF-1.4 garbage")
        (self.src / "good.pdf").write_bytes(make_pdf([["2. Results", "", "Results body."]]))
        (self.src / "a.txt").write_text("hi\n")
        code, _ = self.run_cli()
        self.assertEqual(code, 1)
        rep = self.report()
        self.assertEqual(rep["bad.pdf"]["status"], "failed")
        self.assertTrue(rep["bad.pdf"]["error"])
        self.assertEqual(rep["good.pdf"]["status"], "ok")
        self.assertEqual(rep["good.pdf"]["format"], "pdf")
        self.assertEqual(rep["good.pdf"]["headings"], 1)
        self.assertEqual(rep["a.txt"]["status"], "ok")

    def _encrypted(self, user_pw: str, algorithm: str = "RC4-128") -> bytes:
        from pypdf import PdfReader, PdfWriter
        w = PdfWriter()
        for page in PdfReader(io.BytesIO(make_pdf([["1. Intro", "", SECRET]]))).pages:
            w.add_page(page)
        w.encrypt(user_password=user_pw, owner_password="owner-pw", algorithm=algorithm)
        buf = io.BytesIO()
        w.write(buf)
        return buf.getvalue()

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_empty_password_encrypted_converts(self):
        (self.src / "e.pdf").write_bytes(self._encrypted(""))
        md = ingest.convert_pdf(self.src / "e.pdf")
        self.assertIn(SECRET, md)
        self.assertIn("# 1. Intro", md)

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_password_protected_fails_encrypted(self):
        (self.src / "e.pdf").write_bytes(self._encrypted("s3cret"))
        self.run_cli()
        e = self.report()["e.pdf"]
        self.assertEqual(e["status"], "failed")
        self.assertIn("pdf: encrypted", e["error"])

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_aes_without_cryptography_names_dependency(self):
        from pypdf.errors import DependencyError
        (self.src / "e.pdf").write_bytes(self._encrypted(""))
        with mock.patch("pypdf.PdfReader.decrypt",
                        side_effect=DependencyError("cryptography>=3.1 is required for AES")):
            with self.assertRaises(ValueError) as cm:
                ingest.convert_pdf(self.src / "e.pdf")
        self.assertIn("cryptography", str(cm.exception))
        self.assertNotEqual(str(cm.exception), "pdf: encrypted")

    @unittest.skipUnless(ingest.HAVE_PYPDF and HAVE_CRYPTOGRAPHY, AES_SKIP)
    def test_pdf_aes256_empty_password_converts(self):
        (self.src / "e.pdf").write_bytes(self._encrypted("", "AES-256"))
        md = ingest.convert_pdf(self.src / "e.pdf")
        self.assertIn(SECRET, md)
        self.assertIn("# 1. Intro", md)

    @unittest.skipUnless(ingest.HAVE_PYPDF and HAVE_CRYPTOGRAPHY, AES_SKIP)
    def test_pdf_aes256_password_protected_fails_encrypted(self):
        (self.src / "e.pdf").write_bytes(self._encrypted("s3cret", "AES-256"))
        with self.assertRaises(ValueError) as cm:
            ingest.convert_pdf(self.src / "e.pdf")
        self.assertEqual(str(cm.exception), "pdf: encrypted")

    @unittest.skipUnless(ingest.HAVE_PYPDF and HAVE_CRYPTOGRAPHY, AES_SKIP)
    def test_pdf_aes256_without_cryptography_in_constructor(self):
        # Make cryptography unavailable to pypdf's AES-256 key check: swap the provider
        # functions pypdf._encryption bound at import for pypdf's own no-provider fallbacks,
        # so the real PdfReader constructor (__init__ -> _handle_encryption -> verify_v5)
        # raises pypdf's DependencyError exactly as on a host without cryptography.
        from pypdf._crypt_providers import _fallback
        (self.src / "e.pdf").write_bytes(self._encrypted("", "AES-256"))
        with mock.patch("pypdf._encryption.aes_cbc_decrypt", _fallback.aes_cbc_decrypt), \
                mock.patch("pypdf._encryption.aes_ecb_decrypt", _fallback.aes_ecb_decrypt), \
                mock.patch("pypdf._encryption.CryptAES", _fallback.CryptAES):
            with self.assertRaises(ValueError) as cm:
                ingest.convert_pdf(self.src / "e.pdf")
            self.run_cli()
        self.assertEqual(str(cm.exception), ingest.PDF_AES_REASON)
        e = self.report()["e.pdf"]
        self.assertEqual(e["status"], "failed")
        self.assertIn(ingest.PDF_AES_REASON, e["error"])
        self.assertNotIn("DependencyError", e["error"])

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_html_bytes_fail_not_a_pdf(self):
        (self.src / "page.pdf").write_bytes(
            b"<!DOCTYPE html><html><body>" + SECRET.encode() + b"</body></html>")
        with mock.patch.object(ingest, "PdfReader") as reader:
            with self.assertRaises(ValueError) as cm:
                ingest.convert_pdf(self.src / "page.pdf")
        reader.assert_not_called()
        self.assertEqual(str(cm.exception), "pdf: not a pdf (starts with html)")
        self.run_cli()
        e = self.report()["page.pdf"]
        self.assertEqual(e["status"], "failed")
        self.assertIn("pdf: not a pdf (starts with html)", e["error"])
        self.assertNotIn("Confidential", json.dumps(e))

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_unknown_bytes_signature_sanitised(self):
        (self.src / "x.pdf").write_bytes(SECRET.encode())
        with self.assertRaises(ValueError) as cm:
            ingest.convert_pdf(self.src / "x.pdf")
        self.assertEqual(str(cm.exception), "pdf: not a pdf (starts with unknown)")

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_pdf_header_after_leading_junk_still_converts(self):
        (self.src / "j.pdf").write_bytes(b"\x00junk\n" + make_pdf([["Body text here."]]))
        self.assertIn("Body text here.", ingest.convert_pdf(self.src / "j.pdf"))

    def test_pdf_unsupported_without_pypdf(self):
        orig = ingest.HAVE_PYPDF
        ingest.HAVE_PYPDF = False
        self.addCleanup(setattr, ingest, "HAVE_PYPDF", orig)
        (self.src / "p.pdf").write_bytes(b"%PDF-1.4")
        self.run_cli()
        e = self.report()["p.pdf"]
        self.assertEqual((e["status"], e["reason"]), ("unsupported", "pypdf not installed"))

    @unittest.skipUnless(ingest.HAVE_PYPDF and not ingest.roundtrip_unavailable_reason(),
                         "pypdf or roundtrip check unavailable")
    def test_pdf_roundtrip_check(self):
        (self.src / "r.pdf").write_bytes(make_pdf([["1. Intro", "", "Body."], ["1.1 More", "", "Text."]]))
        code, _ = self.run_cli(check=True)
        self.assertEqual(code, 0)
        rt = self.report()["r.pdf"]["roundtrip"]
        self.assertTrue(rt["parses"] and rt["roundtrip_idempotent"])
        self.assertEqual(rt["section_count"], 2)

    def test_out_inside_src_not_rescanned(self):
        (self.src / "a.txt").write_text("hi\n")
        self.out = self.src / "out"
        self.run_cli()
        self.run_cli("--force")
        data = json.loads((self.out / "ingest_report.json").read_text())
        sources = [f["source"] for f in data["files"]]
        self.assertEqual([Path(s).name for s in sources], ["a.txt"])
        self.assertEqual(data["summary"], {"ok": 1, "failed": 0, "unsupported": 0})

    def test_docx_decimal_numbering_ordered(self):
        body = _np("a", 1) + _np("b", 1) + _p("break") + _np("c", 1) + _np("d", 2)
        make_numbered_docx(self.src / "n.docx", body, numbering_xml({1: ["decimal"], 2: ["bullet"]}))
        self.assertEqual(ingest.convert_docx(self.src / "n.docx"),
                         "1. a\n2. b\n\nbreak\n\n1. c\n- d\n")

    def test_docx_bullet_numbering_dash(self):
        make_numbered_docx(self.src / "b.docx", _np("a", 1) + _np("b", 1),
                           numbering_xml({1: ["bullet"]}))
        self.assertEqual(ingest.convert_docx(self.src / "b.docx"), "- a\n- b\n")

    def test_docx_missing_numbering_xml_dash(self):
        make_numbered_docx(self.src / "m.docx", _np("a", 1) + _np("b", 7), None)
        self.assertEqual(ingest.convert_docx(self.src / "m.docx"), "- a\n- b\n")

    def test_docx_nested_levels_indent(self):
        body = _np("a", 1) + _np("a1", 1, 1) + _np("a2", 1, 1) + _np("b", 1) + _np("b1", 1, 1)
        make_numbered_docx(self.src / "x.docx", body, numbering_xml({1: ["decimal", "lowerLetter"]}))
        self.assertEqual(ingest.convert_docx(self.src / "x.docx"),
                         "1. a\n   1. a1\n   2. a2\n2. b\n   1. b1\n")

    def _num_raw(self, abstract_lvls: str, num_extra: str = "") -> str:
        return (f'<?xml version="1.0"?><w:numbering {W}>'
                f'<w:abstractNum w:abstractNumId="11">{abstract_lvls}</w:abstractNum>'
                f'<w:num w:numId="1"><w:abstractNumId w:val="11"/>{num_extra}</w:num>'
                f'</w:numbering>')

    def test_docx_abstract_start_honoured(self):
        num = self._num_raw('<w:lvl w:ilvl="0"><w:start w:val="3"/><w:numFmt w:val="decimal"/></w:lvl>')
        make_numbered_docx(self.src / "s.docx", _np("a", 1) + _np("b", 1), num)
        self.assertEqual(ingest.convert_docx(self.src / "s.docx"), "3. a\n4. b\n")

    def test_docx_start_override_honoured(self):
        num = self._num_raw('<w:lvl w:ilvl="0"><w:start w:val="3"/><w:numFmt w:val="decimal"/></w:lvl>',
                            '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="5"/></w:lvlOverride>')
        make_numbered_docx(self.src / "o.docx", _np("a", 1) + _np("b", 1), num)
        self.assertEqual(ingest.convert_docx(self.src / "o.docx"), "5. a\n6. b\n")

    def test_docx_lvl_override_fmt_and_start(self):
        num = self._num_raw('<w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/></w:lvl>',
                            '<w:lvlOverride w:ilvl="0"><w:lvl w:ilvl="0"><w:start w:val="7"/>'
                            '<w:numFmt w:val="upperRoman"/></w:lvl></w:lvlOverride>')
        make_numbered_docx(self.src / "v.docx", _np("a", 1) + _np("b", 1), num)
        self.assertEqual(ingest.convert_docx(self.src / "v.docx"), "7. a\n8. b\n")

    def test_docx_letter_formats_ordered(self):
        make_numbered_docx(self.src / "l.docx", _np("a", 1) + _np("b", 1),
                           numbering_xml({1: ["lowerLetter"]}))
        self.assertEqual(ingest.convert_docx(self.src / "l.docx"), "1. a\n2. b\n")

    def test_docx_empty_paragraph_keeps_counting(self):
        body = _np("a", 1) + _p("") + _np("b", 1) + _p("x") + _np("c", 1)
        make_numbered_docx(self.src / "e.docx", body, numbering_xml({1: ["decimal"]}))
        self.assertEqual(ingest.convert_docx(self.src / "e.docx"), "1. a\n2. b\n\nx\n\n1. c\n")

    def _styled_docx(self, name, body, numbering, styles):
        make_numbered_docx(self.src / name, body, numbering)
        with zipfile.ZipFile(self.src / name, "a") as z:
            if styles is not None:
                z.writestr("word/styles.xml", f'<?xml version="1.0"?><w:styles {W}>{styles}</w:styles>')
        return ingest.convert_docx(self.src / name)

    def test_docx_style_inherited_numbering(self):
        styles = ('<w:style w:styleId="NumBase"><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/>'
                  '</w:numPr></w:pPr></w:style>'
                  '<w:style w:styleId="Child"><w:basedOn w:val="NumBase"/></w:style>'
                  '<w:style w:styleId="LoopA"><w:basedOn w:val="LoopB"/></w:style>'
                  '<w:style w:styleId="LoopB"><w:basedOn w:val="LoopA"/></w:style>')
        body = _p("a", style="Child") + _p("b", style="Child") + _p("c", style="LoopA")
        out = self._styled_docx("st.docx", body, numbering_xml({1: ["decimal", "decimal"]}), styles)
        self.assertEqual(out, "   1. a\n   2. b\n\nc\n")

    def test_docx_style_numbering_missing_or_bad_styles(self):
        body = _p("a", style="Child") + _np("b", 1)
        num = numbering_xml({1: ["decimal"]})
        self.assertEqual(self._styled_docx("ms.docx", body, num, None), "a\n\n1. b\n")
        make_numbered_docx(self.src / "bad.docx", body, num)
        with zipfile.ZipFile(self.src / "bad.docx", "a") as z:
            z.writestr("word/styles.xml", "<not xml")
        self.assertEqual(ingest.convert_docx(self.src / "bad.docx"), "a\n\n1. b\n")

    def test_docx_num_style_link_resolved(self):
        num = (f'<?xml version="1.0"?><w:numbering {W}>'
               '<w:abstractNum w:abstractNumId="20"><w:numStyleLink w:val="ListNums"/></w:abstractNum>'
               '<w:abstractNum w:abstractNumId="21"><w:styleLink w:val="ListNums"/>'
               '<w:lvl w:ilvl="0"><w:start w:val="4"/><w:numFmt w:val="decimal"/></w:lvl></w:abstractNum>'
               '<w:abstractNum w:abstractNumId="22"><w:numStyleLink w:val="Cyc"/></w:abstractNum>'
               '<w:num w:numId="1"><w:abstractNumId w:val="20"/></w:num>'
               '<w:num w:numId="2"><w:abstractNumId w:val="21"/></w:num>'
               '<w:num w:numId="3"><w:abstractNumId w:val="22"/></w:num>'
               '</w:numbering>')
        styles = ('<w:style w:type="numbering" w:styleId="ListNums"><w:pPr><w:numPr>'
                  '<w:numId w:val="2"/></w:numPr></w:pPr></w:style>'
                  '<w:style w:type="numbering" w:styleId="Cyc"><w:pPr><w:numPr>'
                  '<w:numId w:val="3"/></w:numPr></w:pPr></w:style>')
        body = _np("a", 1) + _np("b", 1) + _p("x") + _np("c", 3)
        self.assertEqual(self._styled_docx("sl.docx", body, num, styles), "4. a\n5. b\n\nx\n\n- c\n")

    def test_docx_lvl_restart(self):
        num = self._num_raw('<w:lvl w:ilvl="0"><w:numFmt w:val="decimal"/></w:lvl>'
                            '<w:lvl w:ilvl="1"><w:numFmt w:val="decimal"/><w:lvlRestart w:val="0"/></w:lvl>'
                            '<w:lvl w:ilvl="2"><w:numFmt w:val="decimal"/><w:lvlRestart w:val="1"/></w:lvl>')
        body = (_np("a", 1) + _np("a1", 1, 1) + _np("a1i", 1, 2) + _np("a2", 1, 1) + _np("a2i", 1, 2)
                + _np("b", 1) + _np("b1", 1, 1) + _np("b1i", 1, 2))
        make_numbered_docx(self.src / "r.docx", body, num)
        self.assertEqual(ingest.convert_docx(self.src / "r.docx"),
                         "1. a\n   1. a1\n      1. a1i\n   2. a2\n      2. a2i\n"
                         "2. b\n   3. b1\n      1. b1i\n")

    def test_docx_empty_numbered_paragraph_no_number(self):
        body = _np("a", 1) + _np("", 1) + _np("b", 1)
        make_numbered_docx(self.src / "en.docx", body, numbering_xml({1: ["decimal"]}))
        self.assertEqual(ingest.convert_docx(self.src / "en.docx"), "1. a\n2. b\n")

    @unittest.skipIf(ingest.roundtrip_unavailable_reason(), ingest.roundtrip_unavailable_reason())
    def test_numbered_docx_roundtrip(self):
        body = _p("T", style="Heading1") + _np("a", 1) + _np("a1", 1, 1) + _np("b", 1)
        make_numbered_docx(self.src / "n.docx", body, numbering_xml({1: ["decimal", "decimal"]}))
        code, _ = self.run_cli(check=True)
        self.assertEqual(code, 0)
        rt = self.report()["n.docx"]["roundtrip"]
        self.assertTrue(rt["parses"] and rt["roundtrip_idempotent"])

    def test_batches_of_50(self):
        calls = []
        orig = ingest._run_node
        ingest._run_node = lambda paths: calls.append(len(paths)) or [
            {"path": p, "parses": True, "roundtrip_idempotent": True, "section_count": 0}
            for p in paths]
        self.addCleanup(setattr, ingest, "_run_node", orig)
        res = ingest.check_roundtrip([f"/x/{i}.md" for i in range(120)])
        self.assertEqual(calls, [50, 50, 20])
        self.assertEqual(len(res), 120)

class _Stub(BaseHTTPRequestHandler):
    mode = "ok"
    calls: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).calls.append((self.path, body))
        if type(self).mode == "slow":
            import time
            time.sleep(0.5)
            return
        blocks = [{"type": "text", "text": "Results", "text_level": 1},
                  {"type": "text", "text": SECRET},
                  {"type": "page_number", "text": "1"}, {"type": "footer", "text": "f"}]
        data = json.dumps({"results": {"r": {"content_list": json.dumps(blocks)}}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class MinerUIngestTest(unittest.TestCase):
    run_cli = IngestTest.run_cli
    report = IngestTest.report

    def setUp(self):
        IngestTest.setUp(self)
        _Stub.calls = []
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        env = mock.patch.dict(os.environ, {"PARSER_BASE_URL": f"http://127.0.0.1:{self.srv.server_port}",
                                           "PARSER_TIMEOUT_S": "0.2",
                                           "PARSER_RETRY_TIMEOUT_S": "0.2",
                                           "PARSER_OUTAGE_WAIT_S": "0"})
        env.start()
        self.addCleanup(env.stop)
        (self.src / "r.pdf").write_bytes(make_pdf([["2. Pypdf Head", "", "Pypdf body text."]]))

    def test_success_uses_mineru(self):
        _Stub.mode = "ok"
        self.assertEqual(self.run_cli()[0], 0)
        e = self.report()["r.pdf"]
        self.assertEqual((e["status"], e["parser"], e["headings"]), ("ok", "mineru", 1))
        self.assertEqual(e["dropped"], {"footer": 1, "page_number": 1})
        md = (self.out / "r.md").read_text()
        self.assertEqual(md, f"# Results\n\n{SECRET}\n")
        self.assertEqual(len(_Stub.calls), 1)
        path, body = _Stub.calls[0]
        self.assertEqual(path, "/file_parse")
        self.assertIn(b'name="backend"\r\n\r\npipeline', body)
        # (e) the report holds counts and labels, never document text
        self.assertNotIn(SECRET, (self.out / "ingest_report.json").read_text())

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_timeout_retries_once_then_pypdf(self):
        _Stub.mode = "slow"
        self.assertEqual(self.run_cli()[0], 0)
        e = self.report()["r.pdf"]
        self.assertEqual((e["status"], e["parser"]), ("ok", "pypdf"))
        self.assertEqual(len(_Stub.calls), 2)
        self.assertIn(e["mineru_error"], ("TimeoutError", "URLError"))
        self.assertIn("## 2. Pypdf Head", (self.out / "r.md").read_text())

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_connection_refused_falls_back(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.run_cli()
        e = self.report()["r.pdf"]
        self.assertEqual((e["status"], e["parser"]), ("ok", "pypdf"))

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_outage_wait_reaches_report(self):
        """R260/A1: mineru_wait_s reaches the report entry like mineru_attempts (no real sleep)."""
        self.srv.shutdown()
        self.srv.server_close()
        clock = _FakeClock()
        with mock.patch.dict(os.environ, {"PARSER_OUTAGE_WAIT_S": "5"}), \
                mock.patch.object(ingest, "_sleep", clock.sleep), \
                mock.patch.object(ingest, "_clock", clock), \
                mock.patch.object(ingest.mineru_native, "health_ok", return_value=False):
            self.run_cli()
        e = self.report()["r.pdf"]
        self.assertEqual((e["parser"], e["mineru_error"], e["mineru_wait_s"]), ("pypdf", "URLError", 5.0))
        text = (self.out / "ingest_report.json").read_text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("refused", text.lower())

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_unset_url_byte_identical_to_pypdf(self):
        expected = ingest.pdf_text_to_markdown(
            p.extract_text() for p in ingest.PdfReader(str(self.src / "r.pdf")).pages)
        with mock.patch.dict(os.environ, {"PARSER_BASE_URL": ""}):
            self.run_cli()
        self.assertEqual((self.out / "r.md").read_bytes(), expected.encode())
        self.assertEqual(self.report()["r.pdf"]["parser"], "pypdf")
        self.assertNotIn("dropped", self.report()["r.pdf"])
        self.assertEqual(_Stub.calls, [])


class _FakeClock:
    """Monotonic clock advanced only by sleep() and by health calls that take time."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


class MinerURetryTimeoutTest(unittest.TestCase):
    """R257/A1 (CO-04 a): a first-attempt timeout is retried once at PARSER_RETRY_TIMEOUT_S."""

    def setUp(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        self.pdf = d / "r.pdf"
        self.pdf.write_bytes(make_pdf([["2. Pypdf Head", "", "Pypdf body text."]]))
        env = mock.patch.dict(os.environ, {"PARSER_BASE_URL": "http://127.0.0.1:9",
                                           "PARSER_TIMEOUT_S": "300",
                                           "PARSER_RETRY_TIMEOUT_S": "900",
                                           "PARSER_OUTAGE_WAIT_S": "0"})
        env.start()
        self.addCleanup(env.stop)

    def run_with(self, effects):
        timeouts = []

        def fake(data, name, base_url, timeout, **kw):
            timeouts.append(timeout)
            eff = effects[len(timeouts) - 1]
            if isinstance(eff, BaseException):
                raise eff
            return eff
        info = {}
        with mock.patch.object(ingest.mineru_native, "parse_pdf", side_effect=fake):
            md = ingest.convert_pdf(self.pdf, info)
        return md, info, timeouts

    def test_timeout_then_success_on_retry_timeout(self):
        md, info, timeouts = self.run_with([TimeoutError(), ("# R\n", {})])
        self.assertEqual(timeouts, [300.0, 900.0])
        self.assertEqual((info["parser"], info["mineru_attempts"]), ("mineru", 2))
        self.assertNotIn("mineru_error", info)
        self.assertEqual(md, "# R\n")

    def test_first_attempt_success_records_one(self):
        _, info, timeouts = self.run_with([("# R\n", {})])
        self.assertEqual(timeouts, [300.0])
        self.assertEqual((info["parser"], info["mineru_attempts"]), ("mineru", 1))

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_both_timeout_falls_back(self):
        _, info, timeouts = self.run_with([TimeoutError(), TimeoutError()])
        self.assertEqual(timeouts, [300.0, 900.0])
        self.assertEqual((info["parser"], info["mineru_error"]), ("pypdf", "TimeoutError"))
        self.assertNotIn("mineru_attempts", info)

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_connection_error_retried_once(self):
        err = urllib.error.URLError("refused")
        _, info, timeouts = self.run_with([err, err])
        self.assertEqual(len(timeouts), 2)
        self.assertEqual((info["parser"], info["mineru_error"]), ("pypdf", "URLError"))
        self.assertNotIn("mineru_wait_s", info)  # budget 0: today's behaviour

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_http_error_not_retried(self):
        err = urllib.error.HTTPError("http://x", 500, "boom", None, None)
        _, info, timeouts = self.run_with([err, ("# R\n", {})])
        self.assertEqual(timeouts, [300.0])
        self.assertEqual((info["parser"], info["mineru_error"]), ("pypdf", "HTTPError"))


class MinerUOutageWaitTest(unittest.TestCase):
    """R260/A1 (CO-04): a connection error waits for GET /health before the one retry."""

    def setUp(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        self.pdf = d / "r.pdf"
        self.pdf.write_bytes(make_pdf([["2. Pypdf Head", "", "Pypdf body text."]]))
        env = mock.patch.dict(os.environ, {"PARSER_BASE_URL": "http://127.0.0.1:9",
                                           "PARSER_TIMEOUT_S": "300",
                                           "PARSER_RETRY_TIMEOUT_S": "900",
                                           "PARSER_OUTAGE_WAIT_S": "300"})
        env.start()
        self.addCleanup(env.stop)
        self.clock = _FakeClock()
        for name, value in (("_sleep", self.clock.sleep), ("_clock", self.clock)):
            p = mock.patch.object(ingest, name, value)
            p.start()
            self.addCleanup(p.stop)

    def run_with(self, effects, health):
        """health: list of results per call (bool -> answer, exception -> raised, last repeats)."""
        timeouts, polls = [], []

        def fake(data, name, base_url, timeout, **kw):
            timeouts.append(timeout)
            eff = effects[len(timeouts) - 1]
            if isinstance(eff, BaseException):
                raise eff
            return eff

        def fake_health(base_url, timeout):
            polls.append(timeout)
            h = health[min(len(polls), len(health)) - 1]
            if isinstance(h, BaseException):
                raise h
            return h
        info = {}
        with mock.patch.object(ingest.mineru_native, "parse_pdf", side_effect=fake), \
                mock.patch.object(ingest.mineru_native, "health_ok", side_effect=fake_health):
            try:
                md = ingest.convert_pdf(self.pdf, info)
            except ValueError:
                md = None
        return md, info, timeouts, polls

    def test_connection_error_then_healthy(self):
        md, info, timeouts, polls = self.run_with(
            [urllib.error.URLError(ConnectionRefusedError()), ("# R\n", {})], [False, False, True])
        self.assertEqual(timeouts, [300.0, 900.0])
        self.assertEqual(len(polls), 3)
        self.assertEqual((info["parser"], info["mineru_attempts"]), ("mineru", 2))
        self.assertEqual(info["mineru_wait_s"], round(sum(self.clock.sleeps), 1))
        self.assertGreater(info["mineru_wait_s"], 0)
        self.assertEqual(md, "# R\n")

    def test_bare_connection_error_waits(self):
        _, info, _, polls = self.run_with([ConnectionResetError(), ("# R\n", {})], [True])
        self.assertEqual(len(polls), 1)
        self.assertIn("mineru_wait_s", info)

    def test_poll_interval_and_health_timeout_bounded(self):
        _, _, _, polls = self.run_with([ConnectionRefusedError(), ("# R\n", {})], [False])
        self.assertTrue(all(0 < t <= 10 for t in polls))
        self.assertLessEqual(self.clock.sleeps[0], 3)
        self.assertLessEqual(max(self.clock.sleeps), 15)
        self.assertLessEqual(sum(self.clock.sleeps), 300)

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_never_healthy_one_retry_then_pypdf(self):
        err = urllib.error.URLError("refused")
        _, info, timeouts, polls = self.run_with([err, err], [False])
        self.assertEqual(timeouts, [300.0, 900.0])
        self.assertGreater(len(polls), 1)
        self.assertEqual((info["parser"], info["mineru_error"]), ("pypdf", "URLError"))
        self.assertEqual(info["mineru_wait_s"], 300.0)
        self.assertNotIn("mineru_attempts", info)

    def test_total_wait_bounded_with_slow_health(self):
        """Each health call takes its full timeout; overshoot is at most one health timeout."""
        def slow(base_url, timeout):
            self.clock.now += timeout
            return False
        with mock.patch.object(ingest.mineru_native, "parse_pdf",
                               side_effect=[ConnectionRefusedError(), ("# R\n", {})]), \
                mock.patch.object(ingest.mineru_native, "health_ok", side_effect=slow):
            info = {}
            ingest.convert_pdf(self.pdf, info)
        self.assertLessEqual(self.clock.now, 300 + 10)
        self.assertEqual(info["mineru_wait_s"], round(self.clock.now, 1))

    def test_health_raising_or_non_200_keeps_polling(self):
        _, info, _, polls = self.run_with([ConnectionRefusedError(), ("# R\n", {})],
                                          [OSError("boom"), False, True])
        self.assertEqual(len(polls), 3)
        self.assertEqual(info["parser"], "mineru")

    def test_timeout_no_poll_immediate_retry(self):
        for err in (TimeoutError(), urllib.error.URLError(TimeoutError("timed out"))):
            self.clock.sleeps.clear()
            _, info, timeouts, polls = self.run_with([err, ("# R\n", {})], [True])
            self.assertEqual((timeouts, polls, self.clock.sleeps), ([300.0, 900.0], [], []))
            self.assertNotIn("mineru_wait_s", info)
            self.assertEqual(info["mineru_attempts"], 2)

    @unittest.skipUnless(ingest.HAVE_PYPDF, PDF_SKIP)
    def test_http_error_no_retry_no_poll(self):
        err = urllib.error.HTTPError("http://x/file_parse", 500, "boom", {}, io.BytesIO(b""))
        _, info, timeouts, polls = self.run_with([err], [True])
        self.assertEqual((len(timeouts), polls, self.clock.sleeps), (1, [], []))
        self.assertEqual(info["mineru_error"], "HTTPError")
        self.assertNotIn("mineru_wait_s", info)

    def test_budget_zero_no_wait(self):
        with mock.patch.dict(os.environ, {"PARSER_OUTAGE_WAIT_S": "0"}):
            _, info, timeouts, polls = self.run_with([ConnectionRefusedError(), ("# R\n", {})], [True])
        self.assertEqual((len(timeouts), polls, self.clock.sleeps), (2, [], []))
        self.assertNotIn("mineru_wait_s", info)


class MarkdownEscapeTest(unittest.TestCase):
    """R155/A1: source text never becomes Markdown syntax it was not."""

    def docx(self, body):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        doc = f'<?xml version="1.0"?><w:document {W}><w:body>{body}</w:body></w:document>'
        with zipfile.ZipFile(d / "e.docx", "w") as z:
            z.writestr("word/document.xml", doc)
        return ingest.convert_docx(d / "e.docx")

    def test_docx_inline_specials_escaped_bold_kept(self):
        md = self.docx(_p("a*b*c_d") + _p("x", bold=True))
        self.assertEqual(md, "a\\*b\\*c\\_d\n\n**x**\n")

    def test_docx_line_start_heading_escaped(self):
        self.assertEqual(self.docx(_p("# not heading")), "\\# not heading\n")
        self.assertEqual(self.docx(_p("Real", style="Heading1")), "# Real\n")

    def test_txt_list_markers_escaped(self):
        md = ingest.convert_txt("1. not list\n\n- not bullet\n\n2) also\n+ plus\n---\n> q\n")
        self.assertEqual(md, "1\\. not list\n\n\\- not bullet\n\n"
                             "2\\) also\n\\+ plus\n\\---\n\\> q\n")

    def test_txt_backslash_and_code(self):
        self.assertEqual(ingest.convert_txt("a\\b `c` <d> [e]"),
                         "a\\\\b \\`c\\` \\<d\\> \\[e\\]\n")

    def test_html_text_escaped_real_bold_kept(self):
        md = ingest.convert_html("<p>[x](y) &lt;b&gt; <b>real</b></p><h2>T</h2><ul><li>i</li></ul>")
        self.assertEqual(md, "\\[x\\](y) \\<b\\> **real**\n\n## T\n\n- i\n")

    def test_html_line_start_escaped(self):
        self.assertEqual(ingest.convert_html("<p># no</p>"), "\\# no\n")

    def test_pdf_headings_kept_body_escaped(self):
        md = ingest.pdf_text_to_markdown(["1. Intro\nSome *body* text here.\n\n- dash para."])
        self.assertTrue(md.startswith("## 1. Intro\n"), md)
        self.assertIn("Some \\*body\\* text here.", md)
        self.assertIn("\\- dash para.", md)

    # R156/A1: entity refs, pipes, ~~~ fences, indented code, table-cell escapes.
    def test_entity_refs_escaped(self):
        self.assertEqual(self.docx(_p("a &amp;amp; b &amp;#123; &amp;#x1F; &amp; c")),
                         "a \\&amp; b \\&#123; \\&#x1F; & c\n")
        self.assertEqual(ingest.convert_txt("x &copy; &#9; y & z"), "x \\&copy; \\&#9; y & z\n")
        self.assertEqual(ingest.convert_html("<p>&amp;lt;b&amp;gt; &amp;#65; a &amp; b</p>"),
                         "\\&lt;b\\&gt; \\&#65; a & b\n")

    def test_pipes_escaped_outside_tables(self):
        self.assertEqual(self.docx(_p("a | b | c")), "a \\| b \\| c\n")
        self.assertEqual(ingest.convert_txt("| a | b |\n|---|---|"), "\\| a \\| b \\|\n\\|---\\|---\\|\n")
        self.assertEqual(ingest.convert_html("<p>a|b</p>"), "a\\|b\n")

    def test_table_cell_pipe_escaped_once(self):
        md = ingest.convert_html("<table><tr><td>a|b</td><td>c</td></tr></table>")
        self.assertEqual(md, "| a\\|b | c |\n| --- | --- |\n")
        md = self.docx("<w:tbl><w:tr>" + _cell("a|b") + _cell("c") + "</w:tr></w:tbl>")
        self.assertEqual(md, "| a\\|b | c |\n| --- | --- |\n")

    def test_tilde_fence_escaped(self):
        self.assertEqual(self.docx(_p("~~~ python")), "\\~~~ python\n")
        self.assertEqual(ingest.convert_txt("~~~\ncode\n~~~"), "\\~~~\ncode\n\\~~~\n")
        self.assertEqual(ingest.convert_txt("```x"), "\\`\\`\\`x\n")

    def test_indented_code_neutralised(self):
        self.assertEqual(ingest.convert_txt("    code line\n\tcode2"), "code line\ncode2\n")
        self.assertEqual(ingest.convert_txt("  two spaces"), "  two spaces\n")
        self.assertEqual(self.docx('<w:p><w:r><w:tab/><w:t xml:space="preserve">    x</w:t></w:r></w:p>'),
                         "x\n")

    def test_docx_table_cells_no_line_start_escapes(self):
        md = self.docx("<w:tbl><w:tr>" + _cell("# h") + _cell("- d") + _cell("1. n")
                       + "</w:tr></w:tbl>")
        self.assertEqual(md, "| # h | - d | 1. n |\n| --- | --- | --- |\n")

    def test_md_passthrough_unchanged(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        (d / "s").mkdir()
        (d / "s" / "b.md").write_text("# K\n\na*b*\n")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ingest.main(["convert", str(d / "s"), str(d / "o"), "--no-check"])
        self.assertEqual((d / "o" / "b.md").read_text(), "# K\n\na*b*\n")


    # R264/A2 (CO-04 residual): a URL ending in `_`/`*` leaves no backslash in the GFM link
    # target; the trailing character is GFM trailing punctuation, outside the link, read literally.
    def test_url_trailing_underscore_star_bare(self):
        esc = ingest._md_escape
        self.assertEqual(esc("see http://a.com/x_ ok"), "see http://a.com/x_ ok")
        self.assertEqual(esc("see http://a.com/x* ok"), "see http://a.com/x* ok")
        self.assertEqual(esc("www.a.com/a_b_"), "www.a.com/a_b_")
        self.assertEqual(esc("http://a.com/x_."), "http://a.com/x_.")
        self.assertEqual(esc("(http://a.com/x*) y"), "(http://a.com/x*) y")

    def test_url_trailing_bare_after_escaped_text(self):
        self.assertEqual(ingest._md_escape("a *b* http://a.com/x_"), "a \\*b\\* http://a.com/x_")

if __name__ == "__main__":
    unittest.main()


class R258PdfReflowTest(unittest.TestCase):
    """R258/A1 (CO-04 c): pypdf paragraphs are one line. Synthetic fixtures."""

    def rt(self, md):
        if ingest.roundtrip_unavailable_reason():
            self.skipTest(ingest.roundtrip_unavailable_reason())
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        p = d / "f.md"
        p.write_text(md, encoding="utf-8")
        r = ingest.check_roundtrip([str(p)])[str(p)]
        self.assertTrue(r["parses"] and r["roundtrip_idempotent"], r)

    LONG = "word " * 12  # a typical full-width line, 60 chars

    def test_lines_joined_with_single_space(self):
        md = ingest.pdf_text_to_markdown(["The first line of a paragraph goes,\n"
                                          "on to the second line and then\nends here."])
        self.assertEqual(md, "The first line of a paragraph goes, on to the second line and then ends here.\n")
        self.rt(md)

    def test_hyphenation_still_joins_without_space(self):
        md = ingest.pdf_text_to_markdown(["An exam-\nple of joining text."])
        self.assertEqual(md, "An example of joining text.\n")
        self.rt(md)

    def test_short_sentence_end_starts_paragraph(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"{L}\n{L}\n{L}\nShort end.\n{L}\n{L} done."])
        self.assertEqual(md, f"{L} {L} {L} Short end.\n\n{L} {L} done.\n")
        self.rt(md)

    def test_full_width_sentence_end_does_not_break(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"{L}\n{L} end.\n{L}\n{L}"])
        self.assertEqual(md.count("\n"), 1, md)
        self.rt(md)

    def test_letterless_line_stays_separate(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"{L}\n12.5 37 (42)\n{L} more"])
        self.assertEqual(md, f"{L}\n\n12.5 37 (42)\n\n{L} more\n")
        self.rt(md)

    def test_numbered_heading_after_sentence_end(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"{L}\n{L} end.\n2. Results\n{L}\n{L}"])
        self.assertIn("\n\n## 2. Results\n\n", md)
        self.rt(md)

    def test_line_start_markers_only_escaped_at_paragraph_start(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"- opens here {L}\n{L}\n- dash mid\n# hash mid\n"
                                          f"1. one mid {L}"])
        self.assertEqual(md, f"\\- opens here {L} {L} - dash mid # hash mid 1. one mid {L}\n")
        self.rt(md)

    def test_soft_break_does_not_create_heading(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"{L}\n{L}\nShort end.\nthe wrapped line of the\n{L} done."])
        self.assertEqual(ingest.count_headings(md), 0, md)
        self.assertEqual(md, f"{L} {L} Short end.\n\nthe wrapped line of the {L} done.\n")
        md = ingest.pdf_text_to_markdown([f"{L}\n12 34\nShort wrapped line\n{L} done."])
        self.assertEqual(ingest.count_headings(md), 0, md)
        self.rt(md)

    def test_numbered_heading_after_short_sentence_end(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"{L}\nShort end.\n3.1 Method details\n{L}\n{L}"])
        self.assertIn("\n\n### 3.1 Method details\n\n", md)
        self.rt(md)

    def test_numbered_heading_after_letterless_line(self):
        L = self.LONG.strip()
        md = ingest.pdf_text_to_markdown([f"{L}\n12.5.\n4 Results here\n{L}\n{L}"])
        self.assertIn("\n\n12.5.\n\n## 4 Results here\n\n", md)
        self.rt(md)
