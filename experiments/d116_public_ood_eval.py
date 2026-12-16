"""OOD-01 (D-116): Cross-domain public OOD evaluation of audited 5x MV-84 (ModernBERT-large).

Builds a strictly separate, gitignored public out-of-distribution (OOD) evaluation pool under
``/work/embed-write/output/public-ood-eval/`` (~40 documents across 8 distinct domains: 6 CC-BY /
permissive arXiv STEM/econ/social-science domains + 2 Project Gutenberg public-domain non-fiction
essay/treatise humanities & social-science prose domains) with a complete license / public-domain
provenance & SHA-256 manifest, freezes a deterministic stretch plan under D-034, and provides
Step 2 local dual-teacher closed-labelling (``c0.gemma-26b`` + ``c2.qwen3.8-27b-hq``), zero-shot
15-checkpoint ``MV-84`` scoring, and offline evaluation with whole-document cluster bootstrap 95% CIs.

Hard invariants:
- Private locked ``test_half`` and ``input/`` are NEVER read, inspected, or referenced.
- Strict Step-1 blindness: ``freeze`` and ``verify-freeze`` make ZERO ``np.load`` calls, ZERO
  ``torch`` imports, ZERO network calls, ZERO LLM calls, and ``$0.00`` USD cloud spend.
- Strict I9 offline compliance: ``fetch`` fails closed unless ``--allow-network`` is explicitly
  passed on the CLI. Module imports cleanly on ``.venv`` WITHOUT ``torch``. ``score`` lazy-imports
  ``torch``/``transformers`` after setting ``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``,
  ``USE_HUB_KERNELS=NO``, passes ``local_files_only=True, use_kernels=False, output_loading_info=True``,
  and fails closed on ``missing_keys``, ``mismatched_keys``, or ``use_kernels=True``.

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d116_public_ood_eval fetch --allow-network --out /work/embed-write/output/public-ood-eval
    python -m experiments.d116_public_ood_eval freeze --out /work/embed-write/output/public-ood-eval
    python -m experiments.d116_public_ood_eval verify-freeze --out /work/embed-write/output/public-ood-eval
    python -m experiments.d116_public_ood_eval label --reader A --out /work/embed-write/output/public-ood-eval
    python -m experiments.d116_public_ood_eval label --reader B --out /work/embed-write/output/public-ood-eval
    python -m experiments.d116_public_ood_eval score --out /work/embed-write/output/public-ood-eval
    python -m experiments.d116_public_ood_eval evaluate --out /work/embed-write/output/public-ood-eval
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import datetime
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

from service.network_guard import NetworkGuardError, NetworkPolicy, check_url
from service.segment import segment_sentences

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_OUT = MAIN_OUTPUT / 'public-ood-eval'
DEFAULT_MV84_DIR = MAIN_OUTPUT / 'moves' / 'mv84-r313'
DEFAULT_MV90_RESULTS = MAIN_OUTPUT / 'moves' / 'mv90-r313' / 'results.json'
DEFAULT_RECORD = REPO / 'experiments' / 'preregistration' / 'd116_public_ood_eval.json'
DEFAULT_PRIVATE_ROOTS = (
    Path('/work/embed-write/input'),
    REPO / 'input',
    MAIN_OUTPUT / 'moves',
    REPO / 'output' / 'moves',
)

ROW = 'OOD-01'
GATE = 'd116_public_ood_eval'
DECISION = 'D-116'
VERSION = 'd116-public-ood-eval-v1'

STRETCH_SEED = 116000
RELABEL_SEED = 116050
BOOTSTRAP_SEED = 116100
BOOTSTRAP_DRAWS = 2000
RELABEL_TARGET_SENTS = 200
TARGET_SENTS_PER_DOC = 84
MIN_DOCS_DEFAULT = 32
MIN_PER_STRATUM_DEFAULT = 4
TARGET_PER_STRATUM_DEFAULT = 5
MIN_CLEAN_SENTS_PER_DOC = 100
MIN_BODY_SECTIONS_PER_DOC = 3

READER_A_MODEL = 'c0.gemma-26b'
READER_B_MODEL = 'c2.qwen3.8-27b-hq'

ROLE_CLASSES = (
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
    'other',
)
D112_V3_MARKS = (
    'hedged',
    'boosted',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'scope_or_limitation',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
PASSING_MARKS = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
RARE_MARKS = ('boosted', 'scope_or_limitation')
ACTIVE_HEADS = ('role', *D112_V3_MARKS)
MV84_SEEDS = (84001, 84002, 84003)
MV84_FOLDS = (0, 1, 2, 3, 4)

ALLOWED_FETCH_HOSTS = ('arxiv.org', 'export.arxiv.org', 'www.gutenberg.org', 'gutenberg.org')
USER_AGENT = 'SemanticTextWorkbench-OOD-Eval/1.0 (D-116 open-license research evaluation)'

DOMAIN_STRATA: dict[str, dict] = {
    'arxiv_cs': {
        'super_domain': 'stem_arxiv',
        'source': 'arxiv',
        'categories': ('cs.CL', 'cs.LG', 'cs.SE'),
        'label': 'arXiv Computer Science (cs.CL / cs.LG / cs.SE)',
    },
    'arxiv_physics': {
        'super_domain': 'stem_arxiv',
        'source': 'arxiv',
        'categories': ('physics.soc-ph', 'cond-mat.stat-mech', 'astro-ph.GA', 'physics.data-an'),
        'label': 'arXiv Physics (physics / cond-mat / astro-ph)',
    },
    'arxiv_eess': {
        'super_domain': 'stem_arxiv',
        'source': 'arxiv',
        'categories': ('eess.SP', 'eess.SY', 'eess.IV'),
        'label': 'arXiv Electrical Engineering & Systems Science (eess.SP / SY / IV)',
    },
    'arxiv_qbio': {
        'super_domain': 'stem_arxiv',
        'source': 'arxiv',
        'categories': ('q-bio.NC', 'q-bio.QM', 'q-bio.PE'),
        'label': 'arXiv Quantitative Biology (q-bio.NC / QM / PE)',
    },
    'arxiv_stat': {
        'super_domain': 'stem_arxiv',
        'source': 'arxiv',
        'categories': ('stat.ME', 'stat.AP', 'stat.ML'),
        'label': 'arXiv Statistics (stat.ME / AP / ML)',
    },
    'arxiv_econ_soc': {
        'super_domain': 'stem_arxiv',
        'source': 'arxiv',
        'categories': ('econ.GN', 'econ.EM', 'q-fin.EC', 'cs.CY'),
        'label': 'arXiv Economics & Social Science (econ.GN / EM / q-fin.EC / cs.CY)',
    },
    'gutenberg_essays_humanities': {
        'super_domain': 'gutenberg_prose',
        'source': 'gutenberg',
        'candidates': (
            (34901, 'John Stuart Mill - On Liberty'),
            (16643, 'Ralph Waldo Emerson - Essays'),
            (575, 'Francis Bacon - Essays'),
            (9662, 'David Hume - An Enquiry Concerning Human Understanding'),
            (4212, 'Matthew Arnold - Culture and Anarchy'),
            (5827, 'Bertrand Russell - The Problems of Philosophy'),
            (3600, 'Michel de Montaigne - Essays'),
            (33432, 'William Hazlitt - Table-Talk'),
        ),
        'label': 'Project Gutenberg Humanities & Philosophy Essays',
    },
    'gutenberg_social_treatises': {
        'super_domain': 'gutenberg_prose',
        'source': 'gutenberg',
        'candidates': (
            (1228, 'Charles Darwin - On the Origin of Species'),
            (3300, 'Adam Smith - The Wealth of Nations'),
            (815, 'Alexis de Tocqueville - Democracy in America'),
            (5116, 'William James - Pragmatism'),
            (15776, 'John Maynard Keynes - The Economic Consequences of the Peace'),
            (30107, 'John Stuart Mill - Principles of Political Economy'),
            (2937, 'Thomas Henry Huxley - Lay Sermons, Addresses and Reviews'),
            (11562, 'Francis Galton - Inquiries into Human Faculty'),
        ),
        'label': 'Project Gutenberg Social Science & Scientific Treatises',
    },
}

DISCLAIMER = (
    'Strictly LLM-built / provisional cross-domain public OOD evaluation of audited 5x MV-84 '
    '(ModernBERT-large, PR #1549; D-116, D-112, D-110, D-034). Uses exclusively verified '
    'permissive-license arXiv papers and US public-domain Project Gutenberg non-fiction prose '
    'stored strictly separate from the private corpus; locked private test_half is completely '
    'untouched. NOT a gate pass, NOT MV-46 final operator-edited scheme, carries zero expert/operator '
    'judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

VERDICT_RULES = {
    'ood_teacher_agreement_verdict': {
        'ood_teachers_reliable': 'teacher_role_kappa_ci_lo >= 0.50 and outside_rate <= 0.15',
        'ood_teachers_moderate': 'not reliable and teacher_role_kappa >= 0.45',
        'ood_teachers_unreliable_on_ood': 'otherwise',
    },
    'ood_role_generalization_verdict': {
        'strong_ood_generalization': 'mv84_role_kappa >= 0.65 and mv84_role_kappa_ci_lo >= 0.60',
        'moderate_ood_generalization': 'not strong and mv84_role_kappa >= 0.55 and mv84_role_kappa_ci_lo >= 0.50',
        'weak_ood_generalization': 'otherwise',
    },
    'ood_marks_generalization_verdict': {
        'all_7_passing_marks_generalize': 'all(kappa >= 0.60 for m in PASSING_MARKS)',
        'majority_passing_marks_generalize': 'sum(kappa >= 0.60 for m in PASSING_MARKS) >= 5',
        'marks_degrade_strongly_ood': 'otherwise',
    },
    'ood_stem_vs_prose_gap_verdict': {
        'transfers_across_stem_and_prose': 'gutenberg_role_kappa >= 0.55 and stem_minus_prose_ci_hi <= 0.15',
        'stem_only_prose_degrades': 'stem_minus_prose_ci_lo > 0.10 or gutenberg_role_kappa < 0.50',
        'stem_vs_prose_gap_uncertain': 'otherwise',
    },
}


# --- General utilities --------------------------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path: Path, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2, sort_keys=False) + '\n'
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, suffix='.tmp', delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def _atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, suffix='.tmp', delete=False) as tmp:
        for row in rows:
            tmp.write(json.dumps(row, ensure_ascii=False) + '\n')
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def _read_jsonl(path: Path, label: str = 'jsonl') -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'refused: missing {label} at {path}')
    rows: list[dict] = []
    with path.open('r', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError as exc:
                raise SystemExit(f'refused: malformed JSON in {label} line {i}: {exc}') from None
            rows.append(obj)
    return rows


def _assert_disjoint_output_dir(out: Path, private_roots: tuple[Path, ...] = DEFAULT_PRIVATE_ROOTS) -> None:
    resolved_out = Path(out).resolve()
    for root in private_roots:
        resolved_root = Path(root).resolve()
        if resolved_out == resolved_root or resolved_out.is_relative_to(resolved_root) or resolved_root.is_relative_to(resolved_out):
            raise SystemExit(f'refused: public OOD output dir {resolved_out} overlaps private root {resolved_root}')
    if resolved_out.is_relative_to(REPO.resolve()) and not resolved_out.is_relative_to((REPO / 'output').resolve()):
        raise SystemExit(f'refused: public OOD output dir {resolved_out} must lie outside tracked repository files')


# --- License verification, HTML parsing & Gutenberg cleaning ------------------------------------------------------

_LICENSE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'https?://creativecommons\.org/licenses/by/4\.0/?', re.I), 'CC BY 4.0'),
    (re.compile(r'https?://creativecommons\.org/licenses/by-sa/4\.0/?', re.I), 'CC BY-SA 4.0'),
    (re.compile(r'https?://creativecommons\.org/publicdomain/zero/1\.0/?', re.I), 'CC0'),
    (re.compile(r'https?://creativecommons\.org/publicdomain/mark/1\.0/?', re.I), 'publicdomain'),
)
_ABS_LICENSE_BLOCK_RE = re.compile(r'<div[^>]*class=["\'][^"\']*abs-license[^"\']*["\'][^>]*>(.*?)</div>', re.I | re.S)


def verify_arxiv_license(abs_html: str) -> dict | None:
    """Verify explicit permissive CC-BY / CC-BY-SA / CC0 / Public Domain license from arXiv /abs/ HTML.

    Returns ``{'license': str, 'license_url': str}`` if verified permissive, else ``None``.
    Rejects arXiv non-exclusive-only, CC BY-NC*, CC BY-ND*, or missing license blocks.
    """
    if not isinstance(abs_html, str) or not abs_html:
        return None
    m_block = _ABS_LICENSE_BLOCK_RE.search(abs_html)
    search_text = m_block.group(1) if m_block else abs_html
    if 'nonexclusive-distrib' in search_text.lower():
        return None
    if re.search(r'creativecommons\.org/licenses/by-(?:nc|nd)', search_text, re.I):
        return None
    for pat, label in _LICENSE_PATTERNS:
        m = pat.search(search_text)
        if m:
            return {'license': label, 'license_url': m.group(0)}
    return None


class _ArxivHTMLSectionParser(HTMLParser):
    """Stdlib HTML parser extracting clean body sections and paragraphs from arXiv HTML5 papers."""

    _SKIP_TAGS = frozenset({'math', 'table', 'figure', 'nav', 'script', 'style', 'header', 'footer', 'svg', 'aside'})
    _SKIP_CLASSES = frozenset({
        'ltx_bibliography',
        'ltx_acknowledgements',
        'ltx_authors',
        'ltx_dates',
        'ltx_abstract',
        'ltx_equation',
        'ltx_equationgroup',
        'ltx_note',
        'ltx_footnote',
        'ltx_toc',
        'ltx_pagination',
        'ltx_page_header',
        'ltx_page_footer',
        'ltx_tag',
    })
    _HEADING_TAGS = frozenset({'h1', 'h2', 'h3', 'h4', 'h5', 'h6'})
    _STOP_HEADINGS = frozenset({
        'references',
        'bibliography',
        'acknowledgements',
        'acknowledgments',
        'appendix',
        'appendices',
        'funding',
        'ethics statement',
        'broader impact',
        'author contributions',
        'competing interests',
        'conflict of interest',
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[dict] = []
        self._skip_depth = 0
        self._in_section_depth = 0
        self._in_heading = False
        self._in_p = False
        self._cur_heading_parts: list[str] = []
        self._cur_p_parts: list[str] = []
        self._cur_section: dict | None = None
        self._stop_rest = False

    def _has_skip_class(self, attrs: list[tuple[str, str | None]]) -> bool:
        for k, v in attrs:
            if k == 'class' and v:
                classes = set(v.split())
                if classes & self._SKIP_CLASSES:
                    return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        if tag in self._SKIP_TAGS or self._has_skip_class(attrs):
            self._skip_depth = 1
            return
        if self._stop_rest:
            return
        attr_map = dict(attrs)
        cls = set((attr_map.get('class') or '').split())
        if tag == 'section' and ('ltx_section' in cls or 'ltx_chapter' in cls):
            self._in_section_depth += 1
            self._cur_section = {'heading': '', 'paragraphs': []}
            self.sections.append(self._cur_section)
            return
        if tag in self._HEADING_TAGS and self._in_section_depth > 0:
            self._in_heading = True
            self._cur_heading_parts = []
            return
        if tag == 'p' and self._in_section_depth > 0 and self._cur_section is not None:
            self._in_p = True
            self._cur_p_parts = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if tag in self._HEADING_TAGS and self._in_heading:
            self._in_heading = False
            heading = re.sub(r'\s+', ' ', ''.join(self._cur_heading_parts)).strip()
            norm = re.sub(r'^[0-9ivxlcdm.\s]+', '', heading, flags=re.I).strip().lower()
            if norm in self._STOP_HEADINGS or norm.startswith('appendix'):
                self._stop_rest = True
                if self.sections and self.sections[-1] is self._cur_section:
                    self.sections.pop()
                self._cur_section = None
            elif self._cur_section is not None and not self._cur_section['heading']:
                self._cur_section['heading'] = heading
            return
        if tag == 'p' and self._in_p:
            self._in_p = False
            text = re.sub(r'\s+', ' ', ''.join(self._cur_p_parts)).strip()
            if text and self._cur_section is not None and not self._stop_rest:
                self._cur_section['paragraphs'].append(text)
            return
        if tag == 'section' and self._in_section_depth > 0:
            self._in_section_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or self._stop_rest:
            return
        if self._in_heading:
            self._cur_heading_parts.append(data)
        elif self._in_p:
            self._cur_p_parts.append(data)


def _clean_sentence(s: str) -> str:
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def _is_clean_prose_sentence(s: str) -> bool:
    if len(s) < 25 or len(s) > 1200:
        return False
    words = re.findall(r'[A-Za-z]{2,}', s)
    if len(words) < 5:
        return False
    alpha = sum(c.isalpha() for c in s)
    if alpha / max(len(s), 1) < 0.55:
        return False
    return True


def parse_arxiv_html(html_text: str, doc_id: str) -> list[dict]:
    """Parse arXiv HTML5 into clean segmented sections matching repo sentence-segmentation convention."""
    parser = _ArxivHTMLSectionParser()
    parser.feed(html_text)
    out: list[dict] = []
    sec_num = 0
    for raw_sec in parser.sections:
        paras: list[dict] = []
        for p_text in raw_sec['paragraphs']:
            sents = [_clean_sentence(s) for s in segment_sentences(p_text)]
            sents = [s for s in sents if _is_clean_prose_sentence(s)]
            if sents:
                paras.append({'paragraph': len(paras), 'text': ' '.join(sents), 'frame': sents})
        if paras:
            sec_num += 1
            out.append({
                'doc': doc_id,
                'section': f'sec-{sec_num}',
                'heading': raw_sec['heading'] or f'Section {sec_num}',
                'paragraphs': paras,
            })
    return out


_GUTENBERG_START_RE = re.compile(
    r'\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*',
    re.I,
)
_GUTENBERG_END_RE = re.compile(
    r'\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*',
    re.I,
)
_GUTENBERG_HEADING_RE = re.compile(
    r'^(?:CHAPTER|ESSAY|SECTION|BOOK|PART|LECTURE|OF\s+[A-Z]{3,}|[IVXLC]+\.)\b[^\n]{0,90}$'
)


def strip_gutenberg_boilerplate(raw_text: str) -> str:
    """Strip Project Gutenberg header and footer boilerplate strictly between START/END markers."""
    m_start = _GUTENBERG_START_RE.search(raw_text)
    m_end = _GUTENBERG_END_RE.search(raw_text)
    if not m_start or not m_end or m_end.start() <= m_start.end():
        raise ValueError('Project Gutenberg START/END markers missing or malformed')
    return raw_text[m_start.end():m_end.start()].strip()


def segment_gutenberg_text(body_text: str, doc_id: str, max_sections: int = 24) -> list[dict]:
    """Segment cleaned Project Gutenberg body prose into sections & pysbd-segmented paragraphs."""
    # Normalize line endings and split blank-line paragraphs
    text = body_text.replace('\r\n', '\n').replace('\r', '\n')
    raw_blocks = [b.strip() for b in re.split(r'\n\s*\n+', text) if b.strip()]

    sections: list[dict] = []
    cur_heading = 'Section 1'
    cur_paras: list[list[str]] = []

    def _flush() -> None:
        if not cur_paras:
            return
        paras_out = [{'paragraph': i, 'text': ' '.join(fr), 'frame': fr} for i, fr in enumerate(cur_paras)]
        sections.append({
            'doc': doc_id,
            'section': f'sec-{len(sections) + 1}',
            'heading': cur_heading,
            'paragraphs': paras_out,
        })

    for block in raw_blocks:
        one_line = re.sub(r'\s+', ' ', block).strip()
        if len(one_line) <= 90 and '\n' not in block and _GUTENBERG_HEADING_RE.match(one_line):
            _flush()
            cur_heading = one_line
            cur_paras = []
            continue
        # Skip table-of-contents / illustration / transcriber notes
        low = one_line.lower()
        if low.startswith(('produced by', 'transcriber', 'contents', 'table of contents', 'illustration', 'footnote')):
            continue
        sents = [_clean_sentence(s) for s in segment_sentences(one_line)]
        sents = [s for s in sents if _is_clean_prose_sentence(s)]
        if sents:
            cur_paras.append(sents)

    _flush()

    # If the work had fewer than 3 explicit chapter headings, chunk paragraphs into balanced sections
    if len(sections) < MIN_BODY_SECTIONS_PER_DOC and sections:
        all_paras = [p['frame'] for sec in sections for p in sec['paragraphs']]
        if len(all_paras) >= MIN_BODY_SECTIONS_PER_DOC:
            n_chunks = min(max(MIN_BODY_SECTIONS_PER_DOC, len(all_paras) // 6), max_sections)
            chunk_size = math.ceil(len(all_paras) / n_chunks)
            sections = []
            for i in range(0, len(all_paras), chunk_size):
                chunk = all_paras[i:i + chunk_size]
                if chunk:
                    sections.append({
                        'doc': doc_id,
                        'section': f'sec-{len(sections) + 1}',
                        'heading': f'Part {len(sections) + 1}',
                        'paragraphs': [{'paragraph': j, 'text': ' '.join(fr), 'frame': fr} for j, fr in enumerate(chunk)],
                    })

    # Bound very long books to evenly spaced body sections so sections.jsonl stays compact
    if len(sections) > max_sections:
        idxs = np.linspace(0, len(sections) - 1, max_sections, dtype=int)
        picked = []
        seen = set()
        for idx in idxs:
            i = int(idx)
            if i not in seen:
                seen.add(i)
                s = dict(sections[i])
                s['section'] = f'sec-{len(picked) + 1}'
                picked.append(s)
        sections = picked

    return sections


# --- Step 1a: fetch (STRICTLY opt-in --allow-network) -------------------------------------------------------------

def _fetch_url_bytes(url: str, *, policy: NetworkPolicy, timeout: float = 30.0) -> bytes:
    check_url(url, policy)
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _query_arxiv_candidates(category: str, *, policy: NetworkPolicy, max_results: int = 35) -> list[dict]:
    q = urllib.parse.urlencode({
        'search_query': f'cat:{category}',
        'start': 0,
        'max_results': max_results,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending',
    })
    url = f'https://export.arxiv.org/api/query?{q}'
    raw = _fetch_url_bytes(url, policy=policy, timeout=30.0)
    root = ET.fromstring(raw)
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    items: list[dict] = []
    for entry in root.findall('atom:entry', ns):
        id_el = entry.find('atom:id', ns)
        title_el = entry.find('atom:title', ns)
        if id_el is None or not id_el.text:
            continue
        raw_id = id_el.text.strip().rstrip('/').split('/')[-1]
        base_id = re.sub(r'v\d+$', '', raw_id)
        title = re.sub(r'\s+', ' ', (title_el.text or '').strip()) if title_el is not None else base_id
        items.append({'arxiv_id': raw_id, 'base_id': base_id, 'title': title, 'category': category})
    return items


def fetch(
    out: Path = DEFAULT_OUT,
    *,
    allow_network: bool = False,
    target_per_stratum: int = TARGET_PER_STRATUM_DEFAULT,
    min_docs: int = MIN_DOCS_DEFAULT,
    min_per_stratum: int = MIN_PER_STRATUM_DEFAULT,
    pause_seconds: float = 0.6,
) -> dict:
    """Opt-in public dataset prep: fetch CC-BY arXiv + Project Gutenberg prose with provenance manifest."""
    if not allow_network:
        raise SystemExit(
            'refused: fetch requires explicit --allow-network CLI flag (invariant I9: offline by default)'
        )
    out = Path(out)
    _assert_disjoint_output_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = out / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)

    policy = NetworkPolicy.allow_remote(list(ALLOWED_FETCH_HOSTS))
    docs_manifest: list[dict] = []
    sections_rows: list[dict] = []
    seen_arxiv_ids: set[str] = set()
    stratum_counts: dict[str, int] = {}

    for stratum, meta in DOMAIN_STRATA.items():
        super_domain = meta['super_domain']
        source = meta['source']
        collected = 0

        if source == 'arxiv':
            candidates: list[dict] = []
            for cat in meta['categories']:
                try:
                    candidates.extend(_query_arxiv_candidates(cat, policy=policy, max_results=30))
                except (urllib.error.URLError, TimeoutError, ET.ParseError, NetworkGuardError):
                    continue
                time.sleep(pause_seconds)

            for cand in candidates:
                if collected >= target_per_stratum:
                    break
                base_id = cand['base_id']
                arxiv_id = cand['arxiv_id']
                if base_id in seen_arxiv_ids:
                    continue
                abs_url = f'https://arxiv.org/abs/{arxiv_id}'
                html_url = f'https://arxiv.org/html/{arxiv_id}'
                try:
                    abs_bytes = _fetch_url_bytes(abs_url, policy=policy, timeout=25.0)
                    time.sleep(pause_seconds)
                except (urllib.error.URLError, TimeoutError, NetworkGuardError):
                    continue
                lic = verify_arxiv_license(abs_bytes.decode('utf-8', errors='replace'))
                if lic is None:
                    continue
                try:
                    html_bytes = _fetch_url_bytes(html_url, policy=policy, timeout=30.0)
                    time.sleep(pause_seconds)
                except (urllib.error.URLError, TimeoutError, NetworkGuardError):
                    continue
                safe_id = re.sub(r'[^A-Za-z0-9_.-]+', '_', base_id)
                doc_id = f'{stratum}__{safe_id}'
                parsed_secs = parse_arxiv_html(html_bytes.decode('utf-8', errors='replace'), doc_id=doc_id)
                n_sents = sum(len(p['frame']) for s in parsed_secs for p in s['paragraphs'])
                if len(parsed_secs) < MIN_BODY_SECTIONS_PER_DOC or n_sents < MIN_CLEAN_SENTS_PER_DOC:
                    continue

                raw_rel = f'raw/{doc_id}.html'
                (out / raw_rel).write_bytes(html_bytes)
                clean_blob = '\n'.join(
                    sent for s in parsed_secs for p in s['paragraphs'] for sent in p['frame']
                ).encode('utf-8')
                for s in parsed_secs:
                    s['domain'] = stratum
                    s['super_domain'] = super_domain
                    s['source'] = source
                    sections_rows.append(s)
                docs_manifest.append({
                    'doc_id': doc_id,
                    'domain': stratum,
                    'super_domain': super_domain,
                    'source': source,
                    'source_id': arxiv_id,
                    'arxiv_category': cand['category'],
                    'title': cand['title'],
                    'url': html_url,
                    'abs_url': abs_url,
                    'license': lic['license'],
                    'license_url': lic['license_url'],
                    'verified_utc': _utc_now(),
                    'raw_path': raw_rel,
                    'raw_sha256': _sha256_bytes(html_bytes),
                    'clean_sha256': _sha256_bytes(clean_blob),
                    'n_sections': len(parsed_secs),
                    'n_sentences': n_sents,
                })
                seen_arxiv_ids.add(base_id)
                collected += 1

        elif source == 'gutenberg':
            for gid, title in meta['candidates']:
                if collected >= target_per_stratum:
                    break
                urls = (
                    f'https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt',
                    f'https://www.gutenberg.org/files/{gid}/{gid}-0.txt',
                )
                raw_bytes = None
                used_url = None
                for u in urls:
                    try:
                        raw_bytes = _fetch_url_bytes(u, policy=policy, timeout=30.0)
                        used_url = u
                        time.sleep(pause_seconds)
                        break
                    except (urllib.error.URLError, TimeoutError, NetworkGuardError):
                        continue
                if raw_bytes is None or used_url is None:
                    continue
                try:
                    body = strip_gutenberg_boilerplate(raw_bytes.decode('utf-8', errors='replace'))
                except ValueError:
                    continue
                doc_id = f'{stratum}__pg{gid}'
                parsed_secs = segment_gutenberg_text(body, doc_id=doc_id)
                n_sents = sum(len(p['frame']) for s in parsed_secs for p in s['paragraphs'])
                if len(parsed_secs) < MIN_BODY_SECTIONS_PER_DOC or n_sents < MIN_CLEAN_SENTS_PER_DOC:
                    continue

                raw_rel = f'raw/{doc_id}.txt'
                (out / raw_rel).write_bytes(raw_bytes)
                clean_blob = '\n'.join(
                    sent for s in parsed_secs for p in s['paragraphs'] for sent in p['frame']
                ).encode('utf-8')
                for s in parsed_secs:
                    s['domain'] = stratum
                    s['super_domain'] = super_domain
                    s['source'] = source
                    sections_rows.append(s)
                docs_manifest.append({
                    'doc_id': doc_id,
                    'domain': stratum,
                    'super_domain': super_domain,
                    'source': source,
                    'source_id': f'PG-{gid}',
                    'gutenberg_id': gid,
                    'title': title,
                    'url': used_url,
                    'license': 'Public Domain (Project Gutenberg)',
                    'license_url': 'https://www.gutenberg.org/policy/license.html',
                    'verified_utc': _utc_now(),
                    'raw_path': raw_rel,
                    'raw_sha256': _sha256_bytes(raw_bytes),
                    'clean_sha256': _sha256_bytes(clean_blob),
                    'n_sections': len(parsed_secs),
                    'n_sentences': n_sents,
                })
                collected += 1

        stratum_counts[stratum] = collected

    if len(docs_manifest) < min_docs or any(c < min_per_stratum for c in stratum_counts.values()):
        raise SystemExit(
            f'refused: fetched pool below hard minimum (total={len(docs_manifest)} < {min_docs} '
            f'or stratum counts={stratum_counts} < {min_per_stratum})'
        )

    sec_path = out / 'sections.jsonl'
    _atomic_jsonl(sec_path, sections_rows)
    manifest = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'fetched_utc': _utc_now(),
        'disclaimer': DISCLAIMER,
        'n_documents': len(docs_manifest),
        'stratum_counts': stratum_counts,
        'license_counts': dict(Counter(d['license'] for d in docs_manifest)),
        'sections_sha256': _sha256_file(sec_path),
        'documents': docs_manifest,
    }
    _atomic_json(out / 'manifest.json', manifest)
    return {
        'out': str(out),
        'n_documents': len(docs_manifest),
        'stratum_counts': stratum_counts,
        'license_counts': manifest['license_counts'],
        'manifest_sha256': _sha256_file(out / 'manifest.json'),
        'sections_sha256': manifest['sections_sha256'],
    }


# --- Deterministic stretch selection ------------------------------------------------------------------------------

def select_eval_stretches(
    sections: list[dict],
    *,
    target_per_doc: int = TARGET_SENTS_PER_DOC,
    seed: int = STRETCH_SEED,
    max_stretch_len: int = 24,
) -> list[dict]:
    """Deterministically select contiguous non-overlapping eval stretches (~80-90 sents/doc)."""
    rng = np.random.default_rng(seed)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for sec in sections:
        by_doc[sec['doc']].append(sec)

    stretches: list[dict] = []
    for doc_id in sorted(by_doc):
        doc_secs = by_doc[doc_id]
        sec_info = []
        for s in doc_secs:
            n_s = sum(len(p['frame']) for p in s['paragraphs'])
            if n_s > 0:
                sec_info.append((s, n_s))
        if not sec_info:
            continue

        order = list(range(len(sec_info)))
        rng.shuffle(order)
        remaining = target_per_doc
        chosen_by_sec: dict[str, tuple[dict, int, int]] = {}

        # Pass 1: take one contiguous stretch per section round-robin
        for pos, idx in enumerate(order):
            if remaining <= 0:
                break
            sec, n_s = sec_info[idx]
            secs_left = len(order) - pos
            want = min(n_s, max_stretch_len, max(12, math.ceil(remaining / max(secs_left, 1))))
            want = min(want, remaining, n_s)
            if want <= 0:
                continue
            max_start = n_s - want
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            chosen_by_sec[sec['section']] = (sec, start, start + want)
            remaining -= want

        # Pass 2: if still short of target_per_doc, expand chosen stretches contiguously within their section
        if remaining > 0:
            for idx in order:
                if remaining <= 0:
                    break
                sec, n_s = sec_info[idx]
                sid = sec['section']
                if sid not in chosen_by_sec:
                    continue
                _, a, b = chosen_by_sec[sid]
                can_right = min(remaining, n_s - b)
                if can_right > 0:
                    b += can_right
                    remaining -= can_right
                can_left = min(remaining, a)
                if can_left > 0:
                    a -= can_left
                    remaining -= can_left
                chosen_by_sec[sid] = (sec, a, b)

        # Emit in original document section order
        for sec, _ in sec_info:
            sid = sec['section']
            if sid in chosen_by_sec:
                s_obj, a, b = chosen_by_sec[sid]
                stretches.append({
                    'stretch_id': f'{doc_id}::{sid}::{a}-{b}',
                    'doc': doc_id,
                    'domain': s_obj['domain'],
                    'super_domain': s_obj['super_domain'],
                    'source': s_obj['source'],
                    'section': sid,
                    'start': a,
                    'end': b,
                    'n_sentences': b - a,
                })
    return stretches


# --- Step 1b: freeze & verify-freeze (STRICT Step-1 blindness) ----------------------------------------------------

def _pin_mv84_files(mv84_dir: Path) -> dict[str, str]:
    mv84_dir = Path(mv84_dir)
    pinned: dict[str, str] = {}
    for rel in ('config.json', 'results.json'):
        p = mv84_dir / rel
        if not p.is_file():
            raise SystemExit(f'refused: missing MV-84 file {p}')
        pinned[rel] = _sha256_file(p)
    for fold in MV84_FOLDS:
        for seed in MV84_SEEDS:
            for ext in ('safetensors', 'json'):
                rel = f'fold-{fold}/shared-s{seed}.{ext}'
                p = mv84_dir / rel
                if not p.is_file():
                    raise SystemExit(f'refused: missing MV-84 checkpoint file {p}')
                pinned[rel] = _sha256_file(p)
    return pinned


def _step2_commands(out: Path, mv84_dir: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = f' --record {record_path}' if record_path is not None else ''
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-01 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval verify-freeze '
            f'--out {out} --mv84-dir {mv84_dir}{rec_flag}'
        ),
        'label_A': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 90m -n "embed-write OOD-01 label A" -- '
            'bash -c \'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python '
            f'-m experiments.d116_public_ood_eval label --reader A --model "$GQ_MODEL" '
            f'--out {out} --mv84-dir {mv84_dir}{rec_flag}\''
        ),
        'unload_A': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 1m -n "OOD-01 unload A" -- bash -c \''
            'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ ' + READER_A_MODEL
        ),
        'label_B': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 90m -n "embed-write OOD-01 label B" -- '
            'bash -c \'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python '
            f'-m experiments.d116_public_ood_eval label --reader B --model "$GQ_MODEL" '
            f'--out {out} --mv84-dir {mv84_dir}{rec_flag}\''
        ),
        'unload_B': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 1m -n "OOD-01 unload B" -- bash -c \''
            'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ ' + READER_B_MODEL
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 30m -n "embed-write OOD-01 MV-84 score" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write-train/.venv/bin/python -m experiments.d116_public_ood_eval score '
            f'--out {out} --mv84-dir {mv84_dir}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write OOD-01 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval evaluate '
            f'--out {out} --mv84-dir {mv84_dir}{rec_flag}'
        ),
    }


def freeze(
    out: Path = DEFAULT_OUT,
    *,
    mv84_dir: Path = DEFAULT_MV84_DIR,
    record_path: Path | None = DEFAULT_RECORD,
    min_docs: int = MIN_DOCS_DEFAULT,
    min_per_stratum: int = MIN_PER_STRATUM_DEFAULT,
    target_sents_per_doc: int = TARGET_SENTS_PER_DOC,
) -> dict:
    """Step 1 D-034 freeze (pure CPU, 0 np.load, 0 torch, 0 LLM calls, 0 private corpus reads)."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    _assert_disjoint_output_dir(out)

    manifest_path = out / 'manifest.json'
    sections_path = out / 'sections.jsonl'
    if not manifest_path.is_file() or not sections_path.is_file():
        raise SystemExit(f'refused: missing manifest.json or sections.jsonl in {out}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    sections = _read_jsonl(sections_path, 'sections.jsonl')
    actual_sec_sha = _sha256_file(sections_path)
    if manifest.get('sections_sha256') != actual_sec_sha:
        raise SystemExit('refused: manifest.json sections_sha256 does not match sections.jsonl')

    docs = manifest.get('documents', [])
    if len(docs) < min_docs:
        raise SystemExit(f'refused: need >= {min_docs} documents, found {len(docs)}')
    domain_doc_counts = Counter(d['domain'] for d in docs)
    for stratum in DOMAIN_STRATA:
        if domain_doc_counts.get(stratum, 0) < min_per_stratum:
            raise SystemExit(
                f'refused: stratum {stratum} has {domain_doc_counts.get(stratum, 0)} docs (< {min_per_stratum})'
            )

    # Verify every doc has an approved permissive/public-domain license
    approved_licenses = {'CC BY 4.0', 'CC BY-SA 4.0', 'CC0', 'publicdomain', 'Public Domain (Project Gutenberg)'}
    for d in docs:
        if d.get('license') not in approved_licenses:
            raise SystemExit(f'refused: unapproved license {d.get("license")!r} for {d.get("doc_id")}')

    stretches = select_eval_stretches(sections, target_per_doc=target_sents_per_doc, seed=STRETCH_SEED)
    # Build deterministic 200-sentence relabel subset indices
    rng_rel = np.random.default_rng(RELABEL_SEED)
    n_total_eval = sum(s['n_sentences'] for s in stretches)
    n_rel = min(RELABEL_TARGET_SENTS, n_total_eval)
    relabel_indices = sorted(int(i) for i in rng_rel.choice(n_total_eval, size=n_rel, replace=False)) if n_rel > 0 else []

    domain_sent_counts = Counter()
    super_sent_counts = Counter()
    for st in stretches:
        domain_sent_counts[st['domain']] += st['n_sentences']
        super_sent_counts[st['super_domain']] += st['n_sentences']

    eval_plan = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'stretch_seed': STRETCH_SEED,
        'relabel_seed': RELABEL_SEED,
        'target_sents_per_doc': target_sents_per_doc,
        'n_stretches': len(stretches),
        'n_eval_sentences': n_total_eval,
        'n_relabel_sentences': len(relabel_indices),
        'relabel_eval_indices': relabel_indices,
        'stretches': stretches,
    }
    eval_plan_path = out / 'eval_plan.json'
    _atomic_json(eval_plan_path, eval_plan)

    mv84_sha = _pin_mv84_files(mv84_dir)
    code_sha = {'experiments/d116_public_ood_eval.py': _sha256_file(Path(__file__).resolve())}
    pool_sha = {
        'manifest.json': _sha256_file(manifest_path),
        'sections.jsonl': actual_sec_sha,
        'eval_plan.json': _sha256_file(eval_plan_path),
    }

    population = {
        'n_documents': len(docs),
        'n_domains': len(domain_doc_counts),
        'n_sections_total': len(sections),
        'n_stretches': len(stretches),
        'n_eval_sentences': n_total_eval,
        'n_relabel_sentences': len(relabel_indices),
        'docs_per_domain': {k: int(domain_doc_counts[k]) for k in DOMAIN_STRATA},
        'sents_per_domain': {k: int(domain_sent_counts[k]) for k in DOMAIN_STRATA},
        'docs_per_super_domain': dict(Counter(d['super_domain'] for d in docs)),
        'sents_per_super_domain': dict(super_sent_counts),
        'license_summary': dict(Counter(d['license'] for d in docs)),
    }
    step2_cmds = _step2_commands(out, mv84_dir, record_path)

    freeze_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'frozen_utc': _utc_now(),
        'lease_id': _active_lease_id(),
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'gpu_inference_run': False,
        'llm_requests_sent': 0,
        'np_load_calls': 0,
        'cloud_spend_usd': 0.0,
        'private_test_half_untouched': True,
        'population': population,
        'role_classes': list(ROLE_CLASSES),
        'marks': list(D112_V3_MARKS),
        'passing_marks': list(PASSING_MARKS),
        'rare_marks': list(RARE_MARKS),
        'bootstrap': {
            'unit': 'document',
            'draws': BOOTSTRAP_DRAWS,
            'seed': BOOTSTRAP_SEED,
            'percentile_method': 'linear',
        },
        'verdict_rules': VERDICT_RULES,
        'pool_sha256': pool_sha,
        'mv84_sha256': mv84_sha,
        'code_sha256': code_sha,
        'step2_commands': step2_cmds,
    }
    freeze_path = out / 'freeze.json'
    _atomic_json(freeze_path, freeze_obj)
    freeze_sha = _sha256_file(freeze_path)

    record_sha = None
    if record_path is not None:
        record_path = Path(record_path)
        record_obj = {
            'row': ROW,
            'gate': GATE,
            'decision': DECISION,
            'version': VERSION,
            'status': (
                'Step 1 review-gated D-034 freeze (D-116). Strictly separate public OOD pool '
                '(verified CC-BY/permissive arXiv + US public-domain Project Gutenberg prose). '
                'Zero LLM calls, zero GPU inference, zero np.load, $0.00 USD, private test_half untouched.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'gpu_inference_run': False,
            'llm_requests_sent': 0,
            'np_load_calls': 0,
            'cloud_spend_usd': 0.0,
            'private_test_half_untouched': True,
            'population': population,
            'role_classes': list(ROLE_CLASSES),
            'marks': list(D112_V3_MARKS),
            'passing_marks': list(PASSING_MARKS),
            'rare_marks': list(RARE_MARKS),
            'bootstrap': freeze_obj['bootstrap'],
            'verdict_rules': VERDICT_RULES,
            'pool_sha256': pool_sha,
            'freeze_sha256': freeze_sha,
            'mv84_sha256': mv84_sha,
            'code_sha256': code_sha,
            'step2_commands': step2_cmds,
        }
        _atomic_json(record_path, record_obj)
        record_sha = _sha256_file(record_path)

    return {
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'step2_run': False,
        'cloud_spend_usd': 0.0,
        'population': population,
        'pool_sha256': pool_sha,
        'freeze_sha256': freeze_sha,
        'record_sha256': record_sha,
        'code_sha256': code_sha,
    }


def verify_freeze(
    out: Path = DEFAULT_OUT,
    *,
    mv84_dir: Path = DEFAULT_MV84_DIR,
    record_path: Path | None = DEFAULT_RECORD,
) -> dict:
    """Fail-closed verification of freeze.json, manifest, sections, eval_plan, MV-84 checkpoints, code & prereg."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    _assert_disjoint_output_dir(out)

    freeze_path = out / 'freeze.json'
    if not freeze_path.is_file():
        raise SystemExit(f'refused: missing freeze.json at {freeze_path}')
    frz = json.loads(freeze_path.read_text(encoding='utf-8'))
    frz_sha = _sha256_file(freeze_path)

    # Check pool files
    for rel, expected in frz.get('pool_sha256', {}).items():
        p = out / rel
        if not p.is_file():
            raise SystemExit(f'refused: missing frozen pool file {rel}')
        got = _sha256_file(p)
        if got != expected:
            raise SystemExit(f'refused: pool hash mismatch for {rel} (expected {expected[:12]}, got {got[:12]})')

    # Check MV-84 files (config, results, 15 checkpoints x 2)
    actual_mv84 = _pin_mv84_files(mv84_dir)
    pinned_mv84 = frz.get('mv84_sha256', {})
    if set(actual_mv84) != set(pinned_mv84):
        raise SystemExit('refused: MV-84 pinned file set mismatch')
    for rel, expected in pinned_mv84.items():
        if actual_mv84[rel] != expected:
            raise SystemExit(f'refused: MV-84 hash mismatch for {rel}')

    # Check code hash
    actual_code = _sha256_file(Path(__file__).resolve())
    expected_code = frz.get('code_sha256', {}).get('experiments/d116_public_ood_eval.py')
    if actual_code != expected_code:
        raise SystemExit(
            f'refused: code hash mismatch for experiments/d116_public_ood_eval.py '
            f'(expected {str(expected_code)[:12]}, got {actual_code[:12]})'
        )

    # Check tracked preregistration record if provided
    if record_path is not None:
        record_path = Path(record_path)
        if not record_path.is_file():
            raise SystemExit(f'refused: missing preregistration file {record_path}')
        try:
            raw_rec = record_path.read_text(encoding='utf-8')
            rec = json.loads(raw_rec)
        except ValueError as exc:
            raise SystemExit(f'refused: malformed preregistration JSON: {exc}') from None
        # Also reject trailing whitespace/byte mutations by comparing canonical serialization
        canonical = json.dumps(rec, indent=2, sort_keys=False) + '\n'
        if raw_rec != canonical:
            raise SystemExit('refused: preregistration file modified (non-canonical bytes)')
        if rec.get('freeze_sha256') != frz_sha:
            raise SystemExit('refused: preregistration freeze_sha256 mismatch')
        if rec.get('pool_sha256') != frz.get('pool_sha256'):
            raise SystemExit('refused: preregistration pool_sha256 mismatch')
        if rec.get('mv84_sha256') != frz.get('mv84_sha256'):
            raise SystemExit('refused: preregistration mv84_sha256 mismatch')
        if rec.get('code_sha256') != frz.get('code_sha256'):
            raise SystemExit('refused: preregistration code_sha256 mismatch')

    return {
        'ok': True,
        'row': ROW,
        'freeze_sha256': frz_sha,
        'population': frz['population'],
        'freeze': frz,
    }


# --- Step 2a: Dual-teacher closed-labelling (D-112 v3 verbatim) ---------------------------------------------------

def _build_table_compat(out: Path, stretches: list[dict]) -> Path:
    """Join completed labels_A.jsonl and labels_B.jsonl into table_compat.jsonl."""
    la_path = out / 'labels_A.jsonl'
    lb_path = out / 'labels_B.jsonl'
    if not la_path.is_file() or not lb_path.is_file():
        raise SystemExit('refused: both labels_A.jsonl and labels_B.jsonl are required to build table_compat.jsonl')

    def _index(path: Path) -> dict[tuple[str, str, int], dict]:
        idx: dict[tuple[str, str, int], dict] = {}
        for row in _read_jsonl(path, path.name):
            if row.get('status') != 'ok':
                continue
            for item in row.get('sentences', []):
                key = (row['doc'], row['section'], int(item['index']))
                idx[key] = item
        return idx

    map_a = _index(la_path)
    map_b = _index(lb_path)
    table_rows: list[dict] = []
    for st in stretches:
        for s_idx in range(st['start'], st['end']):
            key = (st['doc'], st['section'], s_idx)
            a = map_a.get(key)
            b = map_b.get(key)
            if a is None or b is None:
                raise SystemExit(f'refused: missing label for {key}')
            ra, rb = a['role'], b['role']
            agreed_role = ra if (ra == rb and ra in ROLE_CLASSES) else None
            marks_obj = {}
            agreed_marks = {}
            for m in D112_V3_MARKS:
                ma = a['marks'][m]
                mb = b['marks'][m]
                marks_obj[m] = {'A': ma, 'B': mb}
                agreed_marks[m] = ma if (ma == mb and ma in ('yes', 'no')) else None
            table_rows.append({
                'doc': st['doc'],
                'domain': st['domain'],
                'super_domain': st['super_domain'],
                'section': st['section'],
                'index': s_idx,
                'role': {'A': ra, 'B': rb},
                'agreed_role': agreed_role,
                'marks': marks_obj,
                'agreed_marks': agreed_marks,
            })
    tbl_path = out / 'table_compat.jsonl'
    _atomic_jsonl(tbl_path, table_rows)
    return tbl_path


def label(
    out: Path = DEFAULT_OUT,
    *,
    reader: str,
    model: str | None = None,
    mv84_dir: Path = DEFAULT_MV84_DIR,
    record_path: Path | None = DEFAULT_RECORD,
    base_url: str | None = None,
    relabel: bool = False,
) -> dict:
    """Step 2: Run verbatim D-112 v3 dual-teacher closed-labelling on frozen OOD stretches."""
    if reader not in ('A', 'B'):
        raise SystemExit(f'refused: reader must be A or B, got {reader!r}')
    out = Path(out)
    verify_freeze(out=out, mv84_dir=mv84_dir, record_path=record_path)

    from experiments import d112_v3_runner as v3run
    from experiments import d112_v3_scheme as v3

    scheme = v3.build_v3_scheme()
    role_names = [r['name'] for r in scheme['roles']]
    alias = model or os.environ.get('GQ_MODEL') or (READER_A_MODEL if reader == 'A' else READER_B_MODEL)
    client = v3run.LocalClient(base_url=base_url)

    sections_rows = _read_jsonl(out / 'sections.jsonl', 'sections.jsonl')
    sec_map = {(s['doc'], s['section']): s for s in sections_rows}
    plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))
    stretches = plan['stretches']

    if relabel:
        relabel_set = set(plan.get('relabel_eval_indices', []))
        # Filter to stretches intersecting the 200-sentence relabel subset
        target_stretches = []
        cursor = 0
        for st in stretches:
            n_s = st['n_sentences']
            if any((cursor + k) in relabel_set for k in range(n_s)):
                target_stretches.append(st)
            cursor += n_s
        journal_path = out / f'relabel_{reader}.jsonl'
    else:
        target_stretches = stretches
        journal_path = out / f'labels_{reader}.jsonl'

    done_ids: set[str] = set()
    if journal_path.is_file():
        for row in _read_jsonl(journal_path, journal_path.name):
            if row.get('status') == 'ok':
                done_ids.add(row['stretch_id'])

    ok_count = len(done_ids)
    err_count = 0
    with journal_path.open('a', encoding='utf-8') as jf:
        for st in target_stretches:
            sid = st['stretch_id']
            if sid in done_ids:
                continue
            sec = sec_map[(st['doc'], st['section'])]
            paras_view = [
                {'paragraph': p.get('paragraph', i), 'text': p.get('text') or ' '.join(p['frame']), 'frame': p['frame']}
                for i, p in enumerate(sec['paragraphs'])
            ]
            flat_sents = [s for p in paras_view for s in p['frame']]
            view = {
                'doc': st['doc'],
                'section': st['section'],
                'heading': sec.get('heading', ''),
                'paragraphs': paras_view,
                'sentences': flat_sents,
            }
            chunk = (st['start'], st['end'])
            n_sent = chunk[1] - chunk[0]

            # 1. Roles via verbatim D-112 v3 prompt & parser
            role_prompt = v3.build_role_prompt(view, chunk, scheme)
            parsed_roles = None
            last_resp = None
            for _attempt in range(v3run.MAX_PARSE_ATTEMPTS):
                resp = client.chat(alias, role_prompt, max_tokens=4096, timeout=180.0)
                last_resp = resp
                if resp.get('text'):
                    pr = v3.parse_roles(resp['text'], n_sent, role_names)
                    if all(x is not None for x in pr):
                        parsed_roles = [role_names[x - 1] if x > 0 else 'other' for x in pr]
                        break

            # 2. All 9 marks via verbatim D-112 v3 prompt & parser
            parsed_marks: dict[str, list[str]] = {}
            all_marks_ok = parsed_roles is not None
            if all_marks_ok:
                for mark in scheme['marks']:
                    m_name = mark['name']
                    m_prompt = v3.build_mark_prompt(view, chunk, mark)
                    m_ans = None
                    for _attempt in range(v3run.MAX_PARSE_ATTEMPTS):
                        resp = client.chat(alias, m_prompt, max_tokens=2048, timeout=180.0)
                        last_resp = resp
                        if resp.get('text'):
                            pm = v3.parse_marks(resp['text'], n_sent)
                            if all(x is not None for x in pm):
                                m_ans = pm
                                break
                    if m_ans is None:
                        all_marks_ok = False
                        break
                    parsed_marks[m_name] = m_ans

            parsed_items = None
            if parsed_roles is not None and all_marks_ok:
                parsed_items = [
                    {
                        'index': st['start'] + i,
                        'role': parsed_roles[i],
                        'marks': {m['name']: parsed_marks[m['name']][i] for m in scheme['marks']},
                    }
                    for i in range(n_sent)
                ]
            status = 'ok' if parsed_items is not None else 'partial'
            if status == 'ok':
                ok_count += 1
            else:
                err_count += 1
            entry = {
                'stretch_id': sid,
                'doc': st['doc'],
                'domain': st['domain'],
                'super_domain': st['super_domain'],
                'section': st['section'],
                'start': st['start'],
                'end': st['end'],
                'reader': reader,
                'model': alias,
                'lease_id': _active_lease_id(),
                'status': status,
                'finish_reason': last_resp.get('finish_reason') if last_resp else None,
                'cut': bool(last_resp.get('cut')) if last_resp else False,
                'sentences': parsed_items or [],
            }
            jf.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jf.flush()

    table_built = False
    if not relabel and (out / 'labels_A.jsonl').is_file() and (out / 'labels_B.jsonl').is_file():
        try:
            _build_table_compat(out, stretches)
            table_built = True
        except SystemExit:
            table_built = False

    return {
        'reader': reader,
        'relabel': relabel,
        'model': alias,
        'lease_id': _active_lease_id(),
        'ok_stretches': ok_count,
        'non_ok_stretches': err_count,
        'table_built': table_built,
    }


# --- Step 2b: Strictly offline MV-84 15-checkpoint zero-shot scoring ----------------------------------------------

def _load_hf_encoder_offline(model_dir: str | Path, *, attention: str = 'sdpa'):
    """Load HF encoder strictly offline with external kernels disabled and fail-closed key checks."""
    os.environ.update(
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
        USE_HUB_KERNELS='NO',
    )
    import torch
    from transformers import AutoModel

    encoder, info = AutoModel.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation=attention,
        use_kernels=False,
        output_loading_info=True,
    )
    if info.get('missing_keys') or info.get('mismatched_keys'):
        raise SystemExit('refused: local HF weights do not fill the encoder (missing/mismatched keys)')
    if getattr(encoder, 'use_kernels', False):
        raise SystemExit('refused: HF transformers attempted to use external kernels')
    return encoder


def score(
    out: Path = DEFAULT_OUT,
    *,
    mv84_dir: Path = DEFAULT_MV84_DIR,
    record_path: Path | None = DEFAULT_RECORD,
    device: str | None = None,
) -> dict:
    """Step 2: Score frozen OOD stretches zero-shot with all 15 audited MV-84 checkpoints strictly offline."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    verify_freeze(out=out, mv84_dir=mv84_dir, record_path=record_path)

    os.environ.update(
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
        USE_HUB_KERNELS='NO',
    )
    import torch
    import tokenizers
    from safetensors.torch import load_file
    from experiments import move_tagger_multi as mtm

    cfg = json.loads((mv84_dir / 'config.json').read_text(encoding='utf-8'))
    enc_cfg = cfg['encoder']
    inp_cfg = cfg['input']
    head_classes = {
        'role': list(ROLE_CLASSES),
        **{m: ['no', 'yes'] for m in D112_V3_MARKS},
    }

    sections_rows = _read_jsonl(out / 'sections.jsonl', 'sections.jsonl')
    plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))
    stretches = plan['stretches']

    # Only tokenize sections that have at least one eval stretch, preserving full section context
    needed_secs = {(st['doc'], st['section']) for st in stretches}
    active_sections = [s for s in sections_rows if (s['doc'], s['section']) in needed_secs]

    hf_tokenizer = tokenizers.Tokenizer.from_file(str(Path(enc_cfg['model_dir']) / 'tokenizer.json'))
    units: list[dict] = []
    sec_starts: dict[tuple[str, str], int] = {}
    total_sents = 0
    for sec in active_sections:
        n_s = sum(len(p['frame']) for p in sec['paragraphs'])
        start = total_sents
        sec_starts[(sec['doc'], sec['section'])] = start
        total_sents += n_s
        for u in mtm.tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer):
            la, lb = u['local_span']
            units.append({
                'ids': u['ids'],
                'marks': u['marks'],
                'span': (start + la, start + lb),
            })

    eval_indices: list[int] = []
    for st in stretches:
        base = sec_starts[(st['doc'], st['section'])]
        for idx in range(st['start'], st['end']):
            eval_indices.append(base + idx)
    eval_idx_arr = np.asarray(eval_indices, dtype=np.int64)
    n_eval = len(eval_indices)

    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    use_bf16 = dev.type == 'cuda' and enc_cfg.get('precision') == 'bf16'

    arrays: dict[str, np.ndarray] = {
        f'shared__{h}': np.full((len(MV84_FOLDS), len(MV84_SEEDS), n_eval, len(classes)), np.nan, dtype=np.float64)
        for h, classes in head_classes.items()
    }

    began = time.time()
    dropout = float(cfg['training']['dropout'])
    for f_idx, fold in enumerate(MV84_FOLDS):
        for s_idx, seed in enumerate(MV84_SEEDS):
            encoder = _load_hf_encoder_offline(enc_cfg['model_dir'], attention=enc_cfg.get('attention', 'sdpa'))
            hidden = encoder.config.hidden_size

            class _Net(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.encoder = encoder
                    self.drop = torch.nn.Dropout(dropout)
                    self.heads = torch.nn.ModuleDict({
                        h: torch.nn.Linear(hidden, len(classes))
                        for h, classes in head_classes.items()
                    })

                def forward(self, ids: torch.Tensor, marks: torch.Tensor) -> dict[str, torch.Tensor]:
                    cast = torch.autocast(ids.device.type, dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
                    with cast:
                        states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
                    pooled = self.drop(states[marks].float())
                    return {h: layer(pooled) for h, layer in self.heads.items()}

            net = _Net()
            wpath = mv84_dir / f'fold-{fold}' / f'shared-s{seed}.safetensors'
            state = load_file(str(wpath), device='cpu')
            missing, unexpected = net.load_state_dict(state, strict=True)
            if missing or unexpected:
                raise SystemExit(f'refused: checkpoint {wpath} state_dict mismatch')
            net.to(dev)
            net.eval()

            full_buf = {
                h: np.full((total_sents, len(classes)), np.nan, dtype=np.float64)
                for h, classes in head_classes.items()
            }
            with torch.no_grad():
                for u in units:
                    ids_t = torch.tensor(u['ids'], dtype=torch.long, device=dev)
                    marks_t = torch.tensor(u['marks'], dtype=torch.long, device=dev)
                    logits = net(ids_t, marks_t)
                    a, b = u['span']
                    for h, lg in logits.items():
                        full_buf[h][a:b] = torch.softmax(lg, dim=-1).cpu().numpy()

            for h in head_classes:
                sub = full_buf[h][eval_idx_arr]
                if not np.all(np.isfinite(sub)):
                    raise SystemExit(f'refused: non-finite probabilities for fold {fold} seed {seed} head {h}')
                arrays[f'shared__{h}'][f_idx, s_idx] = sub

            del net, encoder, state
            if dev.type == 'cuda':
                torch.cuda.empty_cache()

    npz_path = out / 'mv84_predictions.npz'
    with tempfile.NamedTemporaryFile(dir=out, suffix='.npz', delete=False) as tmp:
        tmp_path = Path(tmp.name)
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, npz_path)

    meta = {
        'row': ROW,
        'n_eval': n_eval,
        'n_checkpoints': len(MV84_FOLDS) * len(MV84_SEEDS),
        'complete': True,
        'seconds': round(time.time() - began, 2),
        'device': str(dev),
        'lease_id': _active_lease_id(),
        'predictions_sha256': _sha256_file(npz_path),
    }
    _atomic_json(out / 'mv84_predictions.json', meta)
    return meta


# --- Step 2c: Offline evaluation & exhaustive pre-registered verdicts ---------------------------------------------

def _cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    if len(y_true) == 0:
        return float('nan')
    cm = np.zeros((n_classes, n_classes), dtype=np.float64)
    np.add.at(cm, (y_true, y_pred), 1.0)
    n = cm.sum()
    if n <= 0:
        return float('nan')
    po = np.trace(cm) / n
    pe = float(np.dot(cm.sum(axis=0), cm.sum(axis=1)) / (n * n))
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def _binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(y_score, kind='mergesort')
    sorted_scores = y_score[order]
    sorted_y = y_true[order]
    # Average ranks for ties
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[sorted_y == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _binary_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0 or len(y_true) == 0:
        return float('nan')
    order = np.argsort(-y_score, kind='mergesort')
    sorted_y = y_true[order]
    tp = np.cumsum(sorted_y == 1, dtype=np.float64)
    fp = np.cumsum(sorted_y == 0, dtype=np.float64)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / n_pos
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def _cluster_bootstrap_ci(
    doc_ids: list[str],
    metric_fn,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    uniq_docs = sorted(set(doc_ids))
    if not uniq_docs:
        return {'lo': float('nan'), 'hi': float('nan'), 'n_valid_draws': 0}
    doc_to_idx: dict[str, np.ndarray] = {}
    doc_arr = np.asarray(doc_ids)
    for d in uniq_docs:
        doc_to_idx[d] = np.flatnonzero(doc_arr == d)
    n_docs = len(uniq_docs)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(draws):
        sampled = rng.integers(0, n_docs, size=n_docs)
        idxs = np.concatenate([doc_to_idx[uniq_docs[int(k)]] for k in sampled])
        v = metric_fn(idxs)
        if math.isfinite(v):
            vals.append(float(v))
    if not vals:
        return {'lo': float('nan'), 'hi': float('nan'), 'n_valid_draws': 0}
    lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [0.025, 0.975], method='linear')
    return {'lo': float(lo), 'hi': float(hi), 'n_valid_draws': len(vals)}


def _extract_in_domain_mark_thresholds(mv84_dir: Path, mv90_results_path: Path | None = DEFAULT_MV90_RESULTS) -> dict[str, float]:
    """Extract frozen in-domain per-mark thresholds without any OOD threshold tuning."""
    # Prefer MV-84 results.json explicit mark_thresholds if present
    res84_path = Path(mv84_dir) / 'results.json'
    if res84_path.is_file():
        res84 = json.loads(res84_path.read_text(encoding='utf-8'))
        mt = res84.get('mark_thresholds')
        if isinstance(mt, dict) and all(m in mt for m in D112_V3_MARKS):
            return {m: float(mt[m]) for m in D112_V3_MARKS}
    # Next prefer audited MV-90 MV-84 OOF median fold_thresholds
    if mv90_results_path is not None and Path(mv90_results_path).is_file():
        res90 = json.loads(Path(mv90_results_path).read_text(encoding='utf-8'))
        marks90 = res90.get('block1_visibility_audit', {}).get('marks', {})
        if isinstance(marks90, dict) and all(m in marks90 for m in D112_V3_MARKS):
            out: dict[str, float] = {}
            for m in D112_V3_MARKS:
                ft = marks90[m].get('at_t_oof', {}).get('fold_thresholds')
                if isinstance(ft, list) and ft:
                    out[m] = float(np.median(np.asarray(ft, dtype=np.float64)))
                else:
                    out[m] = 0.50
            return out
    return {m: 0.50 for m in D112_V3_MARKS}


def evaluate_verdicts(
    *,
    teacher_role_kappa: float,
    teacher_role_kappa_ci_lo: float,
    outside_rate: float,
    mv84_role_kappa: float,
    mv84_role_kappa_ci_lo: float,
    passing_mark_kappas: dict[str, float],
    gutenberg_role_kappa: float,
    stem_minus_prose_ci_lo: float,
    stem_minus_prose_ci_hi: float,
) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered D-116 OOD verdicts."""
    if teacher_role_kappa_ci_lo >= 0.50 and outside_rate <= 0.15:
        v_teacher = 'ood_teachers_reliable'
    elif teacher_role_kappa >= 0.45:
        v_teacher = 'ood_teachers_moderate'
    else:
        v_teacher = 'ood_teachers_unreliable_on_ood'

    if mv84_role_kappa >= 0.65 and mv84_role_kappa_ci_lo >= 0.60:
        v_role = 'strong_ood_generalization'
    elif mv84_role_kappa >= 0.55 and mv84_role_kappa_ci_lo >= 0.50:
        v_role = 'moderate_ood_generalization'
    else:
        v_role = 'weak_ood_generalization'

    n_pass = sum(1 for m in PASSING_MARKS if float(passing_mark_kappas.get(m, float('nan'))) >= 0.60)
    if n_pass == len(PASSING_MARKS):
        v_marks = 'all_7_passing_marks_generalize'
    elif n_pass >= 5:
        v_marks = 'majority_passing_marks_generalize'
    else:
        v_marks = 'marks_degrade_strongly_ood'

    if gutenberg_role_kappa >= 0.55 and stem_minus_prose_ci_hi <= 0.15:
        v_gap = 'transfers_across_stem_and_prose'
    elif stem_minus_prose_ci_lo > 0.10 or gutenberg_role_kappa < 0.50:
        v_gap = 'stem_only_prose_degrades'
    else:
        v_gap = 'stem_vs_prose_gap_uncertain'

    return {
        'ood_teacher_agreement_verdict': v_teacher,
        'ood_role_generalization_verdict': v_role,
        'ood_marks_generalization_verdict': v_marks,
        'ood_stem_vs_prose_gap_verdict': v_gap,
    }


def evaluate(
    out: Path = DEFAULT_OUT,
    *,
    mv84_dir: Path = DEFAULT_MV84_DIR,
    record_path: Path | None = DEFAULT_RECORD,
    mv90_results_path: Path | None = DEFAULT_MV90_RESULTS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Step 2 offline evaluation: dual-teacher agreement, MV-84 zero-shot OOD metrics, CIs & verdicts."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    vf = verify_freeze(out=out, mv84_dir=mv84_dir, record_path=record_path)

    tbl_path = out / 'table_compat.jsonl'
    npz_path = out / 'mv84_predictions.npz'
    if not tbl_path.is_file() or not npz_path.is_file():
        raise SystemExit('refused: missing table_compat.jsonl or mv84_predictions.npz for evaluate')

    rows = _read_jsonl(tbl_path, 'table_compat.jsonl')
    preds = np.load(npz_path)
    role_to_idx = {r: i for i, r in enumerate(ROLE_CLASSES)}
    n_roles = len(ROLE_CLASSES)
    n_eval = len(rows)

    docs = [r['doc'] for r in rows]
    domains = [r['domain'] for r in rows]
    supers = [r['super_domain'] for r in rows]

    # Dual-teacher arrays
    ta_role = np.asarray([role_to_idx[r['role']['A']] for r in rows], dtype=np.int64)
    tb_role = np.asarray([role_to_idx[r['role']['B']] for r in rows], dtype=np.int64)
    agreed_mask = np.asarray([r['agreed_role'] is not None for r in rows], dtype=bool)
    y_role = np.asarray(
        [role_to_idx[r['agreed_role']] if r['agreed_role'] is not None else -1 for r in rows],
        dtype=np.int64,
    )
    outside_idx = role_to_idx['other']
    outside_rate = float(0.5 * (np.mean(ta_role == outside_idx) + np.mean(tb_role == outside_idx)))

    # MV-84 15-model ensemble mean + fold-0 3-seed diagnostic
    role_probs_5x3 = preds['shared__role']  # (5, 3, N, C)
    if role_probs_5x3.shape[2] != n_eval:
        raise SystemExit(f'refused: predictions N={role_probs_5x3.shape[2]} != table N={n_eval}')
    role_prob_15 = role_probs_5x3.mean(axis=(0, 1))
    role_pred_15 = np.argmax(role_prob_15, axis=-1)
    role_max_prob = np.max(role_prob_15, axis=-1)
    role_pred_fold0 = np.argmax(role_probs_5x3[0].mean(axis=0), axis=-1)

    def _teacher_kappa_on(idxs: np.ndarray) -> float:
        return _cohen_kappa(ta_role[idxs], tb_role[idxs], n_roles)

    def _mv84_kappa_on(idxs: np.ndarray, pred_arr: np.ndarray = role_pred_15) -> float:
        sub = idxs[agreed_mask[idxs]]
        if len(sub) == 0:
            return float('nan')
        return _cohen_kappa(y_role[sub], pred_arr[sub], n_roles)

    def _mv84_acc_on(idxs: np.ndarray, pred_arr: np.ndarray = role_pred_15) -> float:
        sub = idxs[agreed_mask[idxs]]
        if len(sub) == 0:
            return float('nan')
        return float(np.mean(y_role[sub] == pred_arr[sub]))

    all_idx = np.arange(n_eval, dtype=np.int64)
    teacher_role_kappa = _teacher_kappa_on(all_idx)
    teacher_role_ci = _cluster_bootstrap_ci(docs, _teacher_kappa_on, draws=bootstrap_draws, seed=bootstrap_seed)

    mv84_role_kappa = _mv84_kappa_on(all_idx)
    mv84_role_acc = _mv84_acc_on(all_idx)
    mv84_role_ci = _cluster_bootstrap_ci(docs, _mv84_kappa_on, draws=bootstrap_draws, seed=bootstrap_seed + 1)
    mv84_fold0_kappa = _mv84_kappa_on(all_idx, pred_arr=role_pred_fold0)

    # Per-domain and super-domain breakdowns
    teacher_per_domain = {}
    mv84_per_domain = {}
    for dom in DOMAIN_STRATA:
        d_idx = np.asarray([i for i, d in enumerate(domains) if d == dom], dtype=np.int64)
        teacher_per_domain[dom] = {
            'n_sentences': int(len(d_idx)),
            'role_kappa': _teacher_kappa_on(d_idx),
            'outside_rate': float(0.5 * (np.mean(ta_role[d_idx] == outside_idx) + np.mean(tb_role[d_idx] == outside_idx))) if len(d_idx) else float('nan'),
        }
        mv84_per_domain[dom] = {
            'n_agreed': int(agreed_mask[d_idx].sum()),
            'role_kappa': _mv84_kappa_on(d_idx),
            'role_acc': _mv84_acc_on(d_idx),
            'fold0_role_kappa': _mv84_kappa_on(d_idx, pred_arr=role_pred_fold0),
        }

    teacher_per_super = {}
    mv84_per_super = {}
    for sd in ('stem_arxiv', 'gutenberg_prose'):
        s_idx = np.asarray([i for i, s in enumerate(supers) if s == sd], dtype=np.int64)
        teacher_per_super[sd] = {
            'n_sentences': int(len(s_idx)),
            'role_kappa': _teacher_kappa_on(s_idx),
            'outside_rate': float(0.5 * (np.mean(ta_role[s_idx] == outside_idx) + np.mean(tb_role[s_idx] == outside_idx))) if len(s_idx) else float('nan'),
        }
        mv84_per_super[sd] = {
            'n_agreed': int(agreed_mask[s_idx].sum()),
            'role_kappa': _mv84_kappa_on(s_idx),
            'role_acc': _mv84_acc_on(s_idx),
        }

    # STEM minus prose paired cluster bootstrap CI
    is_stem = np.asarray([s == 'stem_arxiv' for s in supers], dtype=bool)
    is_prose = np.asarray([s == 'gutenberg_prose' for s in supers], dtype=bool)

    def _stem_minus_prose_on(idxs: np.ndarray) -> float:
        st_sub = idxs[is_stem[idxs] & agreed_mask[idxs]]
        pr_sub = idxs[is_prose[idxs] & agreed_mask[idxs]]
        if len(st_sub) == 0 or len(pr_sub) == 0:
            return float('nan')
        return _cohen_kappa(y_role[st_sub], role_pred_15[st_sub], n_roles) - _cohen_kappa(
            y_role[pr_sub], role_pred_15[pr_sub], n_roles
        )

    stem_minus_prose = float(mv84_per_super['stem_arxiv']['role_kappa'] - mv84_per_super['gutenberg_prose']['role_kappa'])
    stem_minus_prose_ci = _cluster_bootstrap_ci(
        docs, _stem_minus_prose_on, draws=bootstrap_draws, seed=bootstrap_seed + 2
    )

    # All 9 marks (at 0.50 and frozen t_in_domain + PR-AUC / ROC-AUC)
    t_in_domain = _extract_in_domain_mark_thresholds(mv84_dir, mv90_results_path)
    teacher_marks = {}
    mv84_marks = {}
    for m_idx, m in enumerate(D112_V3_MARKS):
        ma = np.asarray([1 if r['marks'][m]['A'] == 'yes' else 0 for r in rows], dtype=np.int64)
        mb = np.asarray([1 if r['marks'][m]['B'] == 'yes' else 0 for r in rows], dtype=np.int64)
        teacher_marks[m] = {'kappa': _cohen_kappa(ma, mb, 2)}

        m_ag = np.asarray([r['agreed_marks'][m] in ('yes', 'no') for r in rows], dtype=bool)
        y_m = np.asarray([1 if r['agreed_marks'][m] == 'yes' else 0 for r in rows], dtype=np.int64)
        p_m = preds[f'shared__{m}'].mean(axis=(0, 1))[:, 1]
        t_m = float(t_in_domain[m])
        pred_050 = (p_m >= 0.50).astype(np.int64)
        pred_t = (p_m >= t_m).astype(np.int64)

        ag_idx = np.flatnonzero(m_ag)
        k_050 = _cohen_kappa(y_m[ag_idx], pred_050[ag_idx], 2)
        k_t = _cohen_kappa(y_m[ag_idx], pred_t[ag_idx], 2)
        ci_050 = _cluster_bootstrap_ci(
            docs,
            lambda idxs, ym=y_m, pm=pred_050, mask=m_ag: _cohen_kappa(ym[idxs[mask[idxs]]], pm[idxs[mask[idxs]]], 2),
            draws=bootstrap_draws,
            seed=bootstrap_seed + 10 + m_idx,
        )
        mv84_marks[m] = {
            'n_agreed': int(len(ag_idx)),
            'n_pos': int(y_m[ag_idx].sum()),
            't_in_domain': t_m,
            'kappa_050': k_050,
            'kappa_050_ci': ci_050,
            'kappa_t_in_domain': k_t,
            'pr_auc': _binary_pr_auc(y_m[ag_idx], p_m[ag_idx]),
            'roc_auc': _binary_roc_auc(y_m[ag_idx], p_m[ag_idx]),
        }

    # max_prob error-detection AUROC & selective triage at cov=0.70
    ag_all = np.flatnonzero(agreed_mask)
    is_err = (role_pred_15[ag_all] != y_role[ag_all]).astype(np.int64)
    err_auroc = _binary_roc_auc(is_err, 1.0 - role_max_prob[ag_all])
    k70 = max(1, int(round(0.70 * len(ag_all))))
    top70 = ag_all[np.argsort(-role_max_prob[ag_all], kind='mergesort')[:k70]]
    triage = {
        'error_auroc': err_auroc,
        'cov_070': {
            'n_accepted': int(len(top70)),
            'accepted_err': float(np.mean(role_pred_15[top70] != y_role[top70])),
            'accepted_kappa': _cohen_kappa(y_role[top70], role_pred_15[top70], n_roles),
        },
    }

    passing_kappas = {m: mv84_marks[m]['kappa_050'] for m in PASSING_MARKS}
    verdicts = evaluate_verdicts(
        teacher_role_kappa=teacher_role_kappa,
        teacher_role_kappa_ci_lo=teacher_role_ci['lo'],
        outside_rate=outside_rate,
        mv84_role_kappa=mv84_role_kappa,
        mv84_role_kappa_ci_lo=mv84_role_ci['lo'],
        passing_mark_kappas=passing_kappas,
        gutenberg_role_kappa=mv84_per_super['gutenberg_prose']['role_kappa'],
        stem_minus_prose_ci_lo=stem_minus_prose_ci['lo'],
        stem_minus_prose_ci_hi=stem_minus_prose_ci['hi'],
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'n_eval_sentences': n_eval,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed': bootstrap_seed,
        'teacher_agreement': {
            'overall_role_kappa': teacher_role_kappa,
            'overall_role_kappa_ci': teacher_role_ci,
            'outside_rate': outside_rate,
            'per_domain': teacher_per_domain,
            'per_super_domain': teacher_per_super,
            'marks': teacher_marks,
        },
        'mv84_zero_shot': {
            'overall_role_kappa': mv84_role_kappa,
            'overall_role_kappa_ci': mv84_role_ci,
            'overall_role_acc': mv84_role_acc,
            'fold0_3seed_role_kappa': mv84_fold0_kappa,
            'per_domain': mv84_per_domain,
            'per_super_domain': mv84_per_super,
            'stem_minus_prose_role_kappa': stem_minus_prose,
            'stem_minus_prose_role_kappa_ci': stem_minus_prose_ci,
            'marks': mv84_marks,
        },
        'triage': triage,
        'verdicts': verdicts,
    }
    _atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='OOD-01 (D-116) Cross-domain public OOD evaluation')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_fetch = sub.add_parser('fetch', help='Fetch verified CC-BY arXiv + Project Gutenberg OOD pool (requires --allow-network)')
    p_fetch.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p_fetch.add_argument('--allow-network', action='store_true', default=False)
    p_fetch.add_argument('--target-per-stratum', type=int, default=TARGET_PER_STRATUM_DEFAULT)
    p_fetch.add_argument('--min-docs', type=int, default=MIN_DOCS_DEFAULT)
    p_fetch.add_argument('--min-per-stratum', type=int, default=MIN_PER_STRATUM_DEFAULT)
    p_fetch.add_argument('--pause', type=float, default=0.6)

    p_frz = sub.add_parser('freeze', help='Step 1 D-034 freeze (pure CPU, strict blindness)')
    p_frz.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p_frz.add_argument('--mv84-dir', type=Path, default=DEFAULT_MV84_DIR)
    p_frz.add_argument('--record', type=Path, default=DEFAULT_RECORD)
    p_frz.add_argument('--target-sents-per-doc', type=int, default=TARGET_SENTS_PER_DOC)

    p_vf = sub.add_parser('verify-freeze', help='Verify Step 1 freeze hashes fail-closed')
    p_vf.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p_vf.add_argument('--mv84-dir', type=Path, default=DEFAULT_MV84_DIR)
    p_vf.add_argument('--record', type=Path, default=DEFAULT_RECORD)

    p_lbl = sub.add_parser('label', help='Step 2 dual-teacher closed-labelling (D-112 v3)')
    p_lbl.add_argument('--reader', choices=('A', 'B'), required=True)
    p_lbl.add_argument('--model', type=str, default=None)
    p_lbl.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p_lbl.add_argument('--mv84-dir', type=Path, default=DEFAULT_MV84_DIR)
    p_lbl.add_argument('--record', type=Path, default=DEFAULT_RECORD)
    p_lbl.add_argument('--base-url', type=str, default=None)
    p_lbl.add_argument('--relabel', action='store_true', default=False)

    p_sc = sub.add_parser('score', help='Step 2 MV-84 15-checkpoint zero-shot offline scoring')
    p_sc.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p_sc.add_argument('--mv84-dir', type=Path, default=DEFAULT_MV84_DIR)
    p_sc.add_argument('--record', type=Path, default=DEFAULT_RECORD)
    p_sc.add_argument('--device', type=str, default=None)

    p_ev = sub.add_parser('evaluate', help='Step 2 offline evaluation + bootstrap CIs + verdicts')
    p_ev.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p_ev.add_argument('--mv84-dir', type=Path, default=DEFAULT_MV84_DIR)
    p_ev.add_argument('--record', type=Path, default=DEFAULT_RECORD)
    p_ev.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == 'fetch':
        res = fetch(
            out=args.out,
            allow_network=args.allow_network,
            target_per_stratum=args.target_per_stratum,
            min_docs=args.min_docs,
            min_per_stratum=args.min_per_stratum,
            pause_seconds=args.pause,
        )
    elif args.cmd == 'freeze':
        res = freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            record_path=args.record,
            target_sents_per_doc=args.target_sents_per_doc,
        )
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(out=args.out, mv84_dir=args.mv84_dir, record_path=args.record)
        res = {'ok': res['ok'], 'row': res['row'], 'freeze_sha256': res['freeze_sha256'], 'population': res['population']}
    elif args.cmd == 'label':
        res = label(
            out=args.out,
            reader=args.reader,
            model=args.model,
            mv84_dir=args.mv84_dir,
            record_path=args.record,
            base_url=args.base_url,
            relabel=args.relabel,
        )
    elif args.cmd == 'score':
        res = score(out=args.out, mv84_dir=args.mv84_dir, record_path=args.record, device=args.device)
    elif args.cmd == 'evaluate':
        res = evaluate(
            out=args.out,
            mv84_dir=args.mv84_dir,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
    else:
        raise SystemExit(f'unknown command: {args.cmd}')

    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
