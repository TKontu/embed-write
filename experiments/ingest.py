"""CO-04: convert source documents to Markdown for the corpus (stdlib + pypdf).

Formats: .docx (zipfile + xml.etree: paragraphs, Heading1..6 -> ATX headings,
bold/italic runs, list paragraphs -> ``-`` items or, when word/numbering.xml gives
the numId/ilvl a decimal* numFmt, ``1.``/``2.`` items (counter per numId and level,
restarting after a non-list block; abstractNum start, lvlOverride, lvlRestart and
numStyleLink honoured; numbering inherited from a paragraph style's basedOn chain in
word/styles.xml; empty numbered paragraphs consume no number); nested ilvl indents
3 spaces per level; simple tables -> pipe tables),
.html/.htm (html.parser: h1-h6, p, ul/ol/li, table, strong/b, em/i), .txt
(blank-line separated paragraphs), .md (copied) and .pdf (pypdf text per page:
paragraph lines joined with one space; a paragraph ends at a blank line, a short
sentence-final line (< 0.75 x page median) or around a letterless line; page-number-only lines
dropped, hyphenated line breaks
joined, heuristic headings: a short line without terminal punctuation followed
by body text; numbering depth sets the level, ``1.`` -> ``##``, ``1.2`` ->
``###``, unnumbered ``##``). Encrypted/unreadable PDFs and PDFs without
extractable text (scans; no OCR) are ``failed``. Without pypdf, ``.pdf`` is
``unsupported`` ("pypdf not installed"); other extensions likewise unsupported.
Not handled: images, footnotes, tracked changes, nested tables, merged cells,
hyperlinks (text kept), letter/roman numbering rendered as decimal, PDF layout, tables and images.
Files under OUT_DIR are never scanned as input, even when OUT_DIR is inside SRC_DIR.
D-016: with PARSER_BASE_URL set, PDFs go first to MinerU (experiments.mineru_native; first
attempt at PARSER_TIMEOUT_S, default 300 s; one retry on a timeout or connection error at
PARSER_RETRY_TIMEOUT_S, default 900 s and never shorter than the first; then pypdf for that
file). A timeout retries at once; a connection error (service unreachable) first polls
``GET <base>/health`` until it answers 200 or PARSER_OUTAGE_WAIT_S runs out (default 300 s;
0 = no wait; poll every 2 s growing to 15 s, 5 s per health request). HTTP status errors are
not retried. PDF report entries carry ``parser`` ("mineru" | "pypdf"), ``dropped`` chrome counts and
``mineru_attempts`` (1 | 2) after MinerU, ``mineru_wait_s`` (seconds waited, 0.1 s) when a wait
happened, and ``mineru_error`` (exception type name) after a fallback. Unset/empty PARSER_BASE_URL: pypdf only, unchanged.

Files are processed one at a time. After conversion each output is checked by
docmodel/scripts/check-roundtrip.js (batches of at most 50 paths) when ``node``
and its dependencies (docmodel/node_modules) are available; otherwise ``roundtrip``
is ``"skipped: node unavailable"`` or ``"skipped: docmodel dependencies not installed"``.

CLI: python -m experiments.ingest convert SRC_DIR OUT_DIR [--force] [--no-check]
Exit 1 when any file failed or is unsupported for a reason other than a skipped manifest
(manifest listings -- ``MANIFEST.md``, ``*_MANIFEST.md``, ``*-MANIFEST.md``, any case -- stay
``unsupported`` in the report but do not affect the exit code), else 0;
2 on usage errors (including existing output without --force).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from experiments import mineru_native

try:
    from pypdf import PdfReader
    from pypdf.errors import DependencyError as PdfDependencyError
    HAVE_PYPDF = True
except ImportError:  # pragma: no cover - exercised by monkeypatching HAVE_PYPDF
    PdfReader = None
    PdfDependencyError = ImportError
    HAVE_PYPDF = False

REPO = Path(__file__).resolve().parent.parent
CHECK_SCRIPT = REPO / "docmodel" / "scripts" / "check-roundtrip.js"
DOCMODEL_DEPS = REPO / "docmodel" / "node_modules"
REPORT_NAME = "ingest_report.json"
BATCH = 50
FORMATS = {".pdf": "pdf", ".docx": "docx", ".html": "html", ".htm": "html", ".txt": "txt", ".md": "md"}
PDF_REASON = "pypdf not installed"
OCR_REASON = "no extractable text (OCR not supported)"
_PAGENUM_RE = re.compile(r"^\s*(?:page\s+)?[-\u2013\u2014]?\s*\d{1,4}\s*[-\u2013\u2014]?"
                         r"(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.I)
_NUMBERED_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)(\.?)\s+\S")
WNS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_HEADING_RE = re.compile(r"^#{1,6}(\s|$)")


_MD_INLINE_RE = re.compile(r"([\\`*_\[\]<>|])")
_MD_ENTITY_RE = re.compile(r"&(?=#[0-9]{1,7};|#[xX][0-9a-fA-F]{1,6};|[A-Za-z][A-Za-z0-9]{0,31};)")
_MD_ORDERED_RE = re.compile(r"(\d{1,9})([.)])(?=\s|$)")


def _md_escape_line_starts(text: str) -> str:
    """Backslash-escape block markers (#, >, -/+ bullets, 1./1) ordered, ===/--- rules,
    ~~~ fences) that open a line and drop indentation of 4+ columns (or any tab) that
    would make an indented code block; inline specials are left to _md_escape."""
    out = []
    for line in text.split("\n"):
        rest = line.lstrip()
        lead = line[: len(line) - len(rest)]
        if "\t" in lead or len(lead) >= 4:
            lead = ""
        if rest[:1] in ("#", ">") or rest.startswith("~~~") or re.match(r"[-+](\s|$)", rest) \
                or re.fullmatch(r"(=+|-+)\s*", rest):
            rest = "\\" + rest
        else:
            m = _MD_ORDERED_RE.match(rest)
            if m:
                rest = m.group(1) + "\\" + rest[m.end(1):]
        out.append(lead + rest)
    return "\n".join(out)


# CO-04: a bare URL token that GFM reads as an autolink literal (starts the text or follows
# whitespace/`(`, or `<` for http(s); host with a `.` and no `_`). Its `_`/`*` are literal there, so they stay bare;
# trailing `?!.,:*_~` (outside the autolink in GFM) and the rest of the text escape as before.
_URL_START = r"(?:(?<![^\s(<])https?://|(?<![^\s(])www\.)"
_URL_TOKEN_RE = re.compile(_URL_START + r"[^\s<>()\[\]\\`|]+")
_URL_TRAIL = "?!.,:*_~"
# MinerU text holds `\_` for a `_` inside URLs (R262/A2 probe: raw content_list, not the PDF).
_MINERU_URL_RE = re.compile(_URL_START + r"(?:\\_|[^\s<>()\[\]\\`|])+")


def _url_token(tok: str) -> bool:
    host = re.split(r"[/?#]", tok.split("://", 1)[-1], maxsplit=1)[0]
    return "." in host and "_" not in host


def _bare_trail(text: str, start: int, end: int) -> bool:
    """True when every `_`/`*` in the GFM trailing run text[start:end] can stay bare: none is
    left-flanking (CommonMark), so none can open emphasis; nothing bare before it can open one."""
    for i in range(start, end):
        if text[i] in "_*":
            nxt = text[i + 1] if i + 1 < len(text) else " "
            prv = text[i - 1]
            if not nxt.isspace() and (nxt.isalnum() or prv.isspace() or not prv.isalnum()):
                return False
    return True


def _md_escape_inline(text: str) -> str:
    return _MD_ENTITY_RE.sub(r"\\&", _MD_INLINE_RE.sub(r"\\\1", text))


def _md_escape(text: str, line_starts: bool = True) -> str:
    """Escape raw source text so CommonMark reads it literally. Apply before the converter
    adds its own markup; line_starts=False for fragments that do not open a line. Bare URL
    tokens keep `_` and `*` unescaped (CO-04)."""
    parts, pos = [], 0
    for m in _URL_TOKEN_RE.finditer(text):
        tok = m.group(0).rstrip(_URL_TRAIL)
        if not _url_token(tok):
            continue
        parts.append(_md_escape_inline(text[pos:m.start()]))
        parts.append(_MD_ENTITY_RE.sub(r"\\&", tok))
        pos = m.start() + len(tok)
        # A backslash in the trailing run would land inside the link target (GFM trims only
        # trailing punctuation), so keep a trailing `_`/`*` bare when it cannot open emphasis.
        if pos < m.end() and _bare_trail(text, pos, m.end()):
            parts.append(text[pos:m.end()])
            pos = m.end()
    parts.append(_md_escape_inline(text[pos:]))
    text = "".join(parts)
    return _md_escape_line_starts(text) if line_starts else text


def _esc_cell(text: str) -> str:
    """Cell text arrives escaped (pipes included); escape only pipes not already escaped."""
    return re.sub(r"(?<!\\)((?:\\\\)*)\|", r"\1\\|", text).replace("\n", " ").strip()


def _table(rows: list[list[str]]) -> str:
    rows = [r for r in rows if r]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(_esc_cell(c) for c in rows[0]) + " |",
             "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(_esc_cell(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _join_blocks(blocks: list[tuple[str, str]]) -> str:
    """blocks: (kind, text). Consecutive list items are joined by single newlines."""
    out: list[str] = []
    prev = None
    for kind, text in blocks:
        if not text.strip():
            continue
        if out:
            out.append("\n" if kind == "li" and prev == "li" else "\n\n")
        out.append(text)
        prev = kind
    return "".join(out) + "\n" if out else ""


def _wrap(text: str, bold: bool, italic: bool) -> str:
    if not text.strip() or not (bold or italic):
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    core = text.strip()
    if bold:
        core = f"**{core}**"
    if italic:
        core = f"*{core}*"
    return lead + core + trail


def _on(el) -> bool:
    if el is None:
        return False
    return el.get(WNS + "val", "true") not in ("0", "false", "none")


def _docx_para_text(p, line_starts: bool = True) -> str:
    parts = []
    for r in p.iter(WNS + "r"):
        rpr = r.find(WNS + "rPr")
        bold = rpr is not None and _on(rpr.find(WNS + "b"))
        italic = rpr is not None and _on(rpr.find(WNS + "i"))
        text = ""
        for child in r:
            if child.tag == WNS + "t":
                text += child.text or ""
            elif child.tag == WNS + "tab":
                text += " "
            elif child.tag in (WNS + "br", WNS + "cr"):
                text += " "
        parts.append(_wrap(_md_escape(text, line_starts=False), bold, italic))
    text = "".join(parts).replace("****", "").strip()
    return _md_escape_line_starts(text) if line_starts else text


def _int_val(el, default=None):
    if el is None:
        return default
    try:
        return int(el.get(WNS + "val", ""))
    except ValueError:
        return default


def _lvl_props(lvl, base: tuple = ("", 1, None)) -> tuple:
    """(numFmt, start, lvlRestart) of a <w:lvl>, inheriting missing values from base.

    lvlRestart None means the default (restart after any shallower item)."""
    fmt, start, restart = base
    f = lvl.find(WNS + "numFmt")
    if f is not None:
        fmt = f.get(WNS + "val", "")
    start = _int_val(lvl.find(WNS + "start"), start)
    restart = _int_val(lvl.find(WNS + "lvlRestart"), restart)
    return fmt, start, restart


def _num_pr_ids(num_pr) -> tuple[str | None, int | None]:
    """(numId, ilvl) of a <w:numPr>; None for an absent child."""
    if num_pr is None:
        return None, None
    nid = num_pr.find(WNS + "numId")
    num_id = (nid.get(WNS + "val") or "") if nid is not None else None
    ilvl = _int_val(num_pr.find(WNS + "ilvl"))
    return num_id, (None if ilvl is None else max(0, min(8, ilvl)))


def _docx_style_numbering(z: zipfile.ZipFile) -> dict[str, tuple[str | None, int | None]]:
    """styleId -> (numId, ilvl) from word/styles.xml, following basedOn (cycle-safe);
    {} when absent/unreadable. Parsed once per file."""
    try:
        root = ET.fromstring(z.read("word/styles.xml"))
    except (KeyError, ET.ParseError):
        return {}
    direct: dict[str, tuple[str | None, int | None]] = {}
    based: dict[str, str] = {}
    for st in root.findall(WNS + "style"):
        sid = st.get(WNS + "styleId", "")
        ppr = st.find(WNS + "pPr")
        direct[sid] = _num_pr_ids(ppr.find(WNS + "numPr") if ppr is not None else None)
        b = st.find(WNS + "basedOn")
        if b is not None:
            based[sid] = b.get(WNS + "val", "")
    out = {}
    for sid in direct:
        num_id, ilvl, cur, seen = None, None, sid, set()
        while cur in direct and cur not in seen and (num_id is None or ilvl is None):
            seen.add(cur)
            n, lv = direct[cur]
            num_id = n if num_id is None else num_id
            ilvl = lv if ilvl is None else ilvl
            cur = based.get(cur)
        if num_id is not None or ilvl is not None:
            out[sid] = (num_id, ilvl)
    return out


def _docx_numbering(z: zipfile.ZipFile, styles: dict | None = None) -> dict[str, dict[int, tuple]]:
    """numId -> {ilvl: (numFmt, start, lvlRestart)} from word/numbering.xml; {} when absent/unreadable.

    Honours abstractNum <w:start>/<w:lvlRestart>, <w:numStyleLink> (resolved through the
    numbering style in ``styles`` to the abstractNum defining its levels, cycle-safe), and
    per-num <w:lvlOverride> (<w:startOverride>, <w:lvl>).
    """
    styles = styles or {}
    try:
        root = ET.fromstring(z.read("word/numbering.xml"))
    except (KeyError, ET.ParseError):
        return {}
    abstract: dict[str, dict[int, tuple]] = {}
    links: dict[str, str] = {}  # abstractNumId -> numbering styleId it links to
    for an in root.findall(WNS + "abstractNum"):
        aid = an.get(WNS + "abstractNumId", "")
        levels = {}
        for lvl in an.findall(WNS + "lvl"):
            try:
                levels[int(lvl.get(WNS + "ilvl", "0"))] = _lvl_props(lvl)
            except ValueError:
                continue
        abstract[aid] = levels
        link = an.find(WNS + "numStyleLink")
        if link is not None:
            links[aid] = link.get(WNS + "val", "")
    num_abs: dict[str, str] = {}
    for num in root.findall(WNS + "num"):
        ref = num.find(WNS + "abstractNumId")
        if ref is not None:
            num_abs[num.get(WNS + "numId", "")] = ref.get(WNS + "val", "")

    def resolve(aid: str) -> dict[int, tuple]:
        seen = set()
        while aid in links and aid not in seen:
            seen.add(aid)
            num_id = styles.get(links[aid], (None, None))[0]
            nxt = num_abs.get(num_id or "")
            if nxt is None:
                break
            aid = nxt
        return abstract.get(aid, {})

    nums: dict[str, dict[int, tuple]] = {}
    for num in root.findall(WNS + "num"):
        num_id = num.get(WNS + "numId", "")
        if num_id not in num_abs:
            continue
        levels = dict(resolve(num_abs[num_id]))
        for ov in num.findall(WNS + "lvlOverride"):
            try:
                ilvl = int(ov.get(WNS + "ilvl", "0"))
            except ValueError:
                continue
            props = levels.get(ilvl, ("", 1, None))
            lvl = ov.find(WNS + "lvl")
            if lvl is not None:
                props = _lvl_props(lvl, props)
            so = _int_val(ov.find(WNS + "startOverride"))
            if so is not None:
                props = (props[0], so, props[2])
            levels[ilvl] = props
        nums[num_id] = levels
    return nums


def _ordered_fmt(fmt: str) -> bool:
    """Any counting format (decimal, letters, roman, ordinal, ...) -> ordered; CommonMark
    ordered items carry digits only, so the number is emitted in decimal."""
    return fmt not in ("", "bullet", "none")


def convert_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
        styles = _docx_style_numbering(z)
        numbering = _docx_numbering(z, styles)
    body = root.find(WNS + "body")
    if body is None:
        raise ValueError("docx: no document body")
    blocks: list[tuple[str, str]] = []
    counters: dict[tuple[str, int], int] = {}  # (numId, ilvl) -> last number; reset off-list
    for el in body:
        if el.tag == WNS + "p":
            text = _docx_para_text(el).strip()
            ppr = el.find(WNS + "pPr")
            style = ""
            num_pr = None
            if ppr is not None:
                ps = ppr.find(WNS + "pStyle")
                style = (ps.get(WNS + "val") or "") if ps is not None else ""
                num_pr = ppr.find(WNS + "numPr")
            d_id, d_lvl = _num_pr_ids(num_pr)
            s_id, s_lvl = styles.get(style, (None, None))
            num_id = d_id if d_id is not None else s_id
            ilvl = d_lvl if d_lvl is not None else (s_lvl or 0)
            numbered = num_pr is not None or (num_id is not None and num_id != "0")
            m = re.fullmatch(r"(?i)heading\s*([1-6])", style)
            if m and text:
                blocks.append(("h", "#" * int(m.group(1)) + " " + text))
                counters.clear()
            elif numbered or style.lower().startswith("list"):
                if not text:
                    continue  # an empty numbered paragraph consumes no number
                num_id = num_id or ""
                levels = numbering.get(num_id, {})
                for key in [k for k in counters if k[0] == num_id and k[1] > ilvl]:
                    restart = levels.get(key[1], ("", 1, None))[2]
                    restart = key[1] if restart is None else restart
                    if ilvl < restart:  # lvlRestart N: restart after a level < N; 0 never
                        del counters[key]
                fmt, start, _ = levels.get(ilvl, ("", 1, None))
                if _ordered_fmt(fmt):
                    n = counters[(num_id, ilvl)] + 1 if (num_id, ilvl) in counters else start
                    counters[(num_id, ilvl)] = n
                    marker = f"{n}. "
                else:
                    marker = "- "
                blocks.append(("li", "   " * ilvl + marker + text))
            else:
                blocks.append(("p", text))
                if text:
                    counters.clear()
        elif el.tag == WNS + "tbl":
            rows = [[" ".join(_docx_para_text(p, line_starts=False).strip() for p in tc.iter(WNS + "p")).strip()
                     for tc in tr.findall(WNS + "tc")]
                    for tr in el.findall(WNS + "tr")]
            blocks.append(("t", _table(rows)))
            counters.clear()
    return _join_blocks(blocks)


class _HTML(HTMLParser):
    SKIP = {"script", "style", "head", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []
        self.buf: list[str] = []
        self.kind = "p"
        self.lists: list[list] = []  # [tag, counter]
        self.rows: list[list[str]] | None = None
        self.cell: list[str] | None = None
        self.skip = 0

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        self.buf = []
        if text:
            text = _md_escape_line_starts(text)
            self.blocks.append((self.kind if self.kind != "li" else "li", self.prefix + text))
        self.kind, self.prefix = "p", ""

    prefix = ""

    def _out(self, s: str):
        (self.cell if self.cell is not None else self.buf).append(s)

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
            return
        if self.skip:
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self.kind, self.prefix = "h", "#" * int(tag[1]) + " "
        elif tag in ("p", "div", "br") and self.cell is None:
            self._flush()
        elif tag in ("ul", "ol"):
            self._flush()
            self.lists.append([tag, 0])
        elif tag == "li":
            self._flush()
            if self.lists and self.lists[-1][0] == "ol":
                self.lists[-1][1] += 1
                self.prefix = f"{self.lists[-1][1]}. "
            else:
                self.prefix = "- "
            self.kind = "li"
        elif tag == "table":
            self._flush()
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.rows.append([])
        elif tag in ("td", "th") and self.rows is not None:
            self.cell = []
        elif tag in ("strong", "b"):
            self._out("**")
        elif tag in ("em", "i"):
            self._out("*")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if re.fullmatch(r"h[1-6]", tag) or tag in ("p", "div", "li"):
            if self.cell is None:
                self._flush()
        elif tag in ("ul", "ol"):
            self._flush()
            if self.lists:
                self.lists.pop()
        elif tag in ("td", "th") and self.cell is not None and self.rows is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            self.cell = None
        elif tag == "table" and self.rows is not None:
            self.blocks.append(("t", _table(self.rows)))
            self.rows = None
        elif tag in ("strong", "b"):
            self._out("**")
        elif tag in ("em", "i"):
            self._out("*")

    def handle_data(self, data):
        if not self.skip:
            self._out(_md_escape(data, line_starts=False))


def convert_html(text: str) -> str:
    p = _HTML()
    p.feed(text)
    p.close()
    p._flush()
    return _join_blocks(p.blocks)


def convert_txt(text: str) -> str:
    paras = [p.strip("\n") for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))]
    return _join_blocks([("p", _md_escape(p)) for p in paras])


def _pdf_heading_level(line: str) -> int | None:
    line = line.strip()
    if not line or len(line) > 80 or "\n" in line or line[-1] in ".,;:!?":
        return None
    if not any(c.isalpha() for c in line):
        return None
    m = _NUMBERED_RE.match(line)
    if m:
        return min(6, 1 + len(m.group(1).split(".")))
    return 2 if len(line.split()) <= 10 else None


_SENTENCE_END_RE = re.compile(r"[.!?][\"'\u201d\u2019)\]]?$")
PDF_SHORT_LINE = 0.75  # a sentence-final line shorter than this x the page median ends a paragraph


def _mineru_unescape_urls(text: str) -> str:
    """Undo MinerU's `\\_` inside bare URL tokens (CO-04); other text is untouched."""
    return _MINERU_URL_RE.sub(lambda m: m.group(0).replace("\\_", "_"), text)


def _mineru_escape(text: str) -> str:
    return _md_escape(_mineru_unescape_urls(text))


def _mineru_heading_escape(text: str) -> str:
    return _md_heading_escape(_mineru_unescape_urls(text))


def _md_heading_escape(text: str) -> str:
    """Heading text after ``# ``: inline specials only (``# 1. Intro``, never ``# 1\\. Intro``)."""
    return _md_escape(text, line_starts=False)


def _pdf_page_lines(pages):
    """Yield (line, short_limit) per kept line, ("", 0) after each page; short_limit is
    PDF_SHORT_LINE x the page's median non-empty line length. Holds one page at a time."""
    for text in pages:
        page = [ln.rstrip() for ln in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
                if not _PAGENUM_RE.match(ln)]
        lens = sorted(len(ln.strip()) for ln in page if ln.strip())
        limit = PDF_SHORT_LINE * lens[len(lens) // 2] if lens else 0
        for ln in page:
            yield ln, limit
        yield "", 0


def pdf_text_to_markdown(pages) -> str:
    """pages: iterable of extracted page texts (consumed lazily).

    Paragraph lines are joined with one space (hyphenated breaks without one). A new paragraph
    starts at a blank line, after a sentence-final line (``.!?``, optional closing quote or
    bracket) shorter than PDF_SHORT_LINE x the page's median line length, before a numbered
    heading after a sentence end, and around a line without letters (kept as its own block).
    Only paragraphs opened by a blank line, a page start or the numbered-heading rule are heading
    candidates, so the short-line and letterless breaks add no headings."""
    paras: list[tuple[bool, list[str]]] = []  # (hard start: heading candidate as before, lines)
    cur: list[str] = []
    hard = True
    prev_short_end = False
    for raw, limit in _pdf_page_lines(pages):
        line = raw.strip()
        letterless = bool(line) and not any(c.isalpha() for c in line)
        numbered = bool(cur) and bool(line) and cur[-1][-1] in ".!?:" \
            and bool(_NUMBERED_RE.match(line)) and bool(_pdf_heading_level(line))
        if not line or letterless or (cur and not any(c.isalpha() for c in cur[-1])):
            if cur:
                paras.append((hard, cur))
            hard = not line or numbered
            cur = [line] if line else []
        elif cur and cur[-1].endswith("-") and len(cur[-1]) > 1 and cur[-1][-2].isalpha() \
                and line[:1].islower():
            cur[-1] = cur[-1][:-1] + line
        elif cur and (prev_short_end or numbered):
            paras.append((hard, cur))
            hard = numbered  # a soft (short-line) break alone never opens a heading candidate
            cur = [line]
        else:
            cur.append(line)
        prev_short_end = bool(line) and bool(_SENTENCE_END_RE.search(line)) and len(line) < limit
    if cur:
        paras.append((hard, cur))
    blocks: list[tuple[str, str]] = []
    for i, (hard, para) in enumerate(paras):
        level = _pdf_heading_level(para[0]) if hard else None
        if level and len(para) > 1:
            blocks.append(("h", "#" * level + " " + _md_heading_escape(para[0])))
            para = para[1:]
        elif level and len(para) == 1 and i + 1 < len(paras) \
                and _pdf_heading_level("\n".join(paras[i + 1][1])) is None:
            blocks.append(("h", "#" * level + " " + _md_heading_escape(para[0])))
            continue
        blocks.append(("p", _md_escape(" ".join(para))))
    return _join_blocks(blocks)


def _transient(e: BaseException) -> bool:
    """Timeout or connection error (retried once); HTTP status errors are not."""
    if isinstance(e, urllib.error.HTTPError):
        return False
    return isinstance(e, (TimeoutError, ConnectionError, urllib.error.URLError))


def _connection_error(e: BaseException) -> bool:
    """Service unreachable (not a timeout of an accepted request, not an HTTP status)."""
    if isinstance(e, urllib.error.HTTPError):
        return False
    if isinstance(e, ConnectionError):
        return True
    return isinstance(e, urllib.error.URLError) and not isinstance(e.reason, TimeoutError)


HEALTH_TIMEOUT_S = 5.0  # per GET /health request
HEALTH_POLL_FIRST_S = 2.0
HEALTH_POLL_MAX_S = 15.0
_sleep = time.sleep  # patched in tests
_clock = time.monotonic


def _wait_for_health(base_url: str, budget: float) -> float:
    """Poll ``/health`` until 200 or ``budget`` seconds pass; returns seconds waited.
    Overshoot is at most one HEALTH_TIMEOUT_S."""
    start = _clock()
    interval = HEALTH_POLL_FIRST_S
    while True:
        remaining = budget - (_clock() - start)
        if remaining <= 0:
            break
        _sleep(min(interval, remaining))
        try:
            if mineru_native.health_ok(base_url, HEALTH_TIMEOUT_S):
                break
        except Exception:  # noqa: BLE001 - a failing probe means "not yet"
            pass
        interval = min(interval * 2, HEALTH_POLL_MAX_S)
    return _clock() - start


def _convert_pdf_mineru(path: Path, base_url: str, timeout: float,
                        retry_timeout: float, outage_wait: float = 0.0,
                        info: dict | None = None) -> tuple[str, dict, int]:
    """(markdown, dropped, attempt) - attempt 2 runs at ``retry_timeout`` after a transient error;
    after a connection error it first waits for ``/health`` (``outage_wait`` s at most) and
    records ``mineru_wait_s`` in ``info``."""
    data = path.read_bytes()
    for attempt, t in ((1, timeout), (2, retry_timeout)):
        try:
            md, dropped = mineru_native.parse_pdf(data, path.name, base_url, t,
                                                  escape=_mineru_escape, table=_table,
                                                  heading_escape=_mineru_heading_escape)
            return md, dropped, attempt
        except Exception as e:  # noqa: BLE001 - classified below
            if attempt == 1 and _transient(e):
                if outage_wait > 0 and _connection_error(e):
                    waited = _wait_for_health(base_url, outage_wait)
                    if info is not None:
                        info["mineru_wait_s"] = round(waited, 1)
                continue
            raise
    raise AssertionError("unreachable")  # pragma: no cover


PDF_HEADER_WINDOW = 1024  # PDF readers accept %PDF- anywhere in the first 1 KiB
PDF_AES_REASON = "pdf: encrypted (AES; needs the cryptography package)"


def _byte_signature(head: bytes) -> str:
    """A short fixed label for non-PDF bytes; never echoes document content."""
    h = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if not h:
        return "empty"
    if h.startswith((b"<!doctype html", b"<html")) or b"<html" in h[:512]:
        return "html"
    if h.startswith(b"<?xml") or h.startswith(b"<"):
        return "xml"
    if h.startswith(b"pk\x03\x04"):
        return "zip"
    return "unknown"


def convert_pdf(path: Path, info: dict | None = None) -> str:
    """PDF -> Markdown. With PARSER_BASE_URL set, MinerU first (one retry at
    PARSER_RETRY_TIMEOUT_S on a timeout or connection error; after a connection error it first
    waits up to PARSER_OUTAGE_WAIT_S for GET /health), then pypdf for this file on any MinerU failure. ``info`` receives
    ``parser`` ("mineru" | "pypdf"), ``dropped`` chrome counts (MinerU), ``mineru_wait_s`` when a
    wait happened and, after a fallback,
    ``mineru_error`` (exception type name only; no document text)."""
    info = {} if info is None else info
    base_url, timeout = mineru_native.settings()
    if base_url:
        try:
            md, dropped, attempts = _convert_pdf_mineru(
                path, base_url, timeout, mineru_native.retry_timeout(timeout),
                mineru_native.outage_wait_s(), info)
            if not md.strip():
                raise ValueError("mineru: no text")
            info.update(parser="mineru", dropped=dropped, mineru_attempts=attempts)
            return md
        except Exception as e:  # noqa: BLE001 - per-file fallback is the contract
            info["mineru_error"] = type(e).__name__
    info["parser"] = "pypdf"
    if not HAVE_PYPDF:
        raise ValueError(PDF_REASON)
    with open(path, "rb") as fh:
        head = fh.read(PDF_HEADER_WINDOW)
    if b"%PDF-" not in head:
        raise ValueError(f"pdf: not a pdf (starts with {_byte_signature(head)})")
    try:
        # pypdf checks an AES-256 key inside the constructor (verify_v5), so a missing
        # cryptography package can raise DependencyError here as well as in decrypt().
        reader = PdfReader(str(path))
    except PdfDependencyError as e:
        raise ValueError(PDF_AES_REASON) from e
    if reader.is_encrypted:
        try:
            ok = reader.decrypt("")
        except PdfDependencyError as e:
            raise ValueError(PDF_AES_REASON) from e
        except Exception as e:  # noqa: BLE001 - any decrypt failure is "encrypted"
            raise ValueError("pdf: encrypted") from e
        if not ok:
            raise ValueError("pdf: encrypted")
    md = pdf_text_to_markdown(page.extract_text() for page in reader.pages)
    if not md.strip():
        raise ValueError(OCR_REASON)
    return md


def count_headings(md: str) -> int:
    n, fence = 0, False
    for line in md.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        elif not fence and _HEADING_RE.match(line):
            n += 1
    return n


def node_available() -> bool:
    return shutil.which("node") is not None


def roundtrip_unavailable_reason() -> str | None:
    """Why the node roundtrip check cannot run, or None when it can."""
    if not node_available():
        return "node unavailable"
    if not DOCMODEL_DEPS.is_dir():
        return "docmodel dependencies not installed"
    return None


def _run_node(paths: list[str]) -> list[dict]:
    proc = subprocess.run(["node", str(CHECK_SCRIPT), *paths], capture_output=True,
                          text=True, check=True, timeout=600)
    return json.loads(proc.stdout)


def check_roundtrip(paths: list[str]) -> dict[str, dict | str]:
    results: dict[str, dict | str] = {}
    for i in range(0, len(paths), BATCH):
        batch = paths[i:i + BATCH]
        try:
            for r in _run_node(batch):
                results[r["path"]] = {k: v for k, v in r.items() if k != "path"}
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            for p in batch:
                results[p] = f"error: {e}"
    return results


def convert_one(src: Path, info: dict | None = None) -> str:
    fmt = FORMATS[src.suffix.lower()]
    if fmt == "docx":
        return convert_docx(src)
    if fmt == "pdf":
        return convert_pdf(src, info)
    text = src.read_text(encoding="utf-8", errors="replace")
    if fmt == "html":
        return convert_html(text)
    if fmt == "txt":
        return convert_txt(text)
    return text


def _is_manifest(p: Path) -> bool:
    """Manifest listing (never converted): a .md whose stem, case-insensitively, is ``MANIFEST``
    or ends with ``_MANIFEST`` / ``-MANIFEST`` (e.g. a root ``XXXX_MANIFEST.md``)."""
    stem = p.stem.lower()
    return p.suffix.lower() == ".md" and (
        stem == "manifest" or stem.endswith("_manifest") or stem.endswith("-manifest"))


MANIFEST_REASON = "manifest file skipped"  # unsupported, but not an error for the exit code


def convert_dir(src_dir: Path, out_dir: Path, check: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    written: set[str] = set()
    out_abs = out_dir.resolve()
    sources = sorted(p for p in src_dir.rglob("*")
                     if p.is_file() and not p.resolve().is_relative_to(out_abs))
    # Stems shared by convertible files in one directory: those use the full source name.
    seen_stems: set[tuple[Path, str]] = set()
    shared_stems: set[tuple[Path, str]] = set()
    for p in sources:
        if p.suffix.lower() in FORMATS and not _is_manifest(p):
            key = (p.parent, p.stem)
            (shared_stems if key in seen_stems else seen_stems).add(key)
    del seen_stems
    for src in sources:
        ext = src.suffix.lower()
        entry = {"source": str(src), "output": None, "format": ext.lstrip(".") or None,
                 "status": "unsupported", "headings": None, "roundtrip": None}
        if _is_manifest(src):
            entry["reason"] = MANIFEST_REASON
        elif ext == ".pdf" and not HAVE_PYPDF and not mineru_native.settings()[0]:
            entry["reason"] = PDF_REASON
        elif ext not in FORMATS:
            entry["reason"] = f"unsupported extension: {ext or '(none)'}"
        else:
            entry["format"] = FORMATS[ext]
            name = src.name if (src.parent, src.stem) in shared_stems else src.stem
            out = out_dir / src.parent.relative_to(src_dir) / f"{name}.md"
            rel = out.relative_to(out_dir).as_posix()
            try:
                if rel in written:
                    raise ValueError(f"output name collision: {rel}")
                info: dict = {}
                try:
                    md = convert_one(src, info)
                finally:
                    if ext == ".pdf":
                        entry.update(info)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(md, encoding="utf-8")
                written.add(rel)
                entry.update(status="ok", output=str(out), headings=count_headings(md))
            except Exception as e:  # noqa: BLE001 - per-file isolation is the contract
                entry.update(status="failed", error=f"{type(e).__name__}: {e}")
        entries.append(entry)
    ok = [e for e in entries if e["status"] == "ok"]
    if not check:
        for e in ok:
            e["roundtrip"] = "skipped: check disabled"
    elif (reason := roundtrip_unavailable_reason()) is not None:
        for e in ok:
            e["roundtrip"] = f"skipped: {reason}"
    else:
        res = check_roundtrip([e["output"] for e in ok])
        for e in ok:
            e["roundtrip"] = res.get(e["output"], "error: no result")
    summary = {s: sum(1 for e in entries if e["status"] == s)
               for s in ("ok", "failed", "unsupported")}
    return {"files": entries, "summary": summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.ingest")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="convert SRC_DIR documents to Markdown in OUT_DIR")
    c.add_argument("src_dir")
    c.add_argument("out_dir")
    c.add_argument("--force", action="store_true", help="overwrite existing output")
    c.add_argument("--no-check", action="store_true", help="skip the docmodel round-trip check")
    args = parser.parse_args(argv)
    src, out = Path(args.src_dir), Path(args.out_dir)
    if not src.is_dir():
        print(f"error: source directory not found: {src}", file=sys.stderr)
        return 2
    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"error: {out} is not empty; use --force to overwrite", file=sys.stderr)
        return 2
    report = convert_dir(src, out, check=not args.no_check)
    (out / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]))
    bad = report["summary"]["failed"] > 0 or any(
        e["status"] == "unsupported" and e["reason"] != MANIFEST_REASON for e in report["files"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
