"""D-201 / D-202: Public-only dual-teacher labelling pipeline (gemma-26b + qwen3.8-27b-hq).

Caller: its own command line (unwired in product code by design; changes zero flags, gates, or
defaults per I6; offline local models only per I9; $0.00 USD cloud spend)::

    python -m experiments.d201_public_dual_teacher_label freeze [--out DIR] [--seed 20261226]
    python -m experiments.d201_public_dual_teacher_label label --out DIR --reader gemma26b --model "$GQ_MODEL"
    python -m experiments.d201_public_dual_teacher_label build-table --out DIR

Strict provenance & isolation (D-201 item 1):
- Reads ONLY open-license documents from ``/work/embed-write/output/public-mv127`` (verified open
  licenses in ``manifest.json``: ``CC BY 4.0``, ``CC BY-SA 4.0``, ``Public Domain (Project Gutenberg)``).
- Programmatically verifies ``0`` document-ID overlap against
  ``/work/embed-write/output/public-ood-eval/sections.jsonl`` before writing any output.
- Never opens, imports, or references any private Discovery corpus, ``test_half``, or ``MV-33``.
- Basis: LLM-built / public-only provisional (``expert_count = 0``, ``cloud_spend_usd = 0.0``).
- Reuses frozen D-161 / MV-135 wording verbatim:
  - Role (8 D-161 roles + ``other``): ``d132.build_arms()['M']``, ``d132.role_prompt('M', ...)``,
    ``v3.parse_roles``.
  - 7 ``PASSING_MARKS``: ``d132.seven_marks()``, ``v3.build_mark_prompt``, ``v3.parse_marks``.
  - ``states_own_conclusion``: ``d159.mark_texts()``, ``v3.build_mark_prompt``, ``v3.parse_marks``.
- Scale: streams one section/chunk at a time during labelling and flushes/fsyncs the resumable
  JSONL journal after every completed job.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d132_definition_round as d132
from experiments import d159_relabel as d159
from experiments import zone_reader_local as zrl
from service.network_guard import NetworkPolicy, check_url
from service.segment import segment_sentences

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_PUBLIC_DIR = MAIN_OUTPUT / 'public-mv127'
DEFAULT_OOD_SECTIONS = MAIN_OUTPUT / 'public-ood-eval' / 'sections.jsonl'
DEFAULT_OUT_DIR = MAIN_OUTPUT / 'd201-public-labels-r313'

DEFAULT_SEED = 20261226
CHUNK = 10
MAX_TOKENS = 4096
TIMEOUT_S = 300.0
MAX_PARSE_RETRIES = 1
MAX_TRANSIENT_RETRIES = 2
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261227

DEFAULT_GATEWAY_URL = 'http://192.168.0.94:9292/v1'
ALLOWED_REMOTE_HOST = '192.168.0.94'
ALLOWED_LICENSES = frozenset({
    'CC BY 4.0',
    'CC BY-SA 4.0',
    'Public Domain (Project Gutenberg)',
})
PRIVATE_DOC_MARKERS = ('test_half', 'mv33', 'mv-33', 'private')

ROLES: tuple[str, ...] = tuple(d132.ROLES)
ROLE_NAMES: tuple[str, ...] = tuple(d132.NAMES)  # ('other', *ROLES)
PASSING_MARKS: tuple[str, ...] = tuple(d132.SEVEN_MARKS)
OWN_CONCLUSION_MARK: str = d159.MARK
ALL_MARKS: tuple[str, ...] = (*PASSING_MARKS, OWN_CONCLUSION_MARK)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def _write_atomic(path: Path, data: bytes, *, mode: int = 0o600) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_name(path.name + f'.part.{os.getpid()}')
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    return _sha256_bytes(data)


def _append_jsonl_0600(path: Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    with os.fdopen(fd, 'ab') as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _active_lease_id() -> str | None:
    for key in ('GQ_LEASE_ID', 'GQ_LEASE'):
        val = (os.environ.get(key) or '').strip()
        if val:
            return val
    return None


def validate_model_id(model: str) -> str:
    """Validate local model ID per D-196: accepts plain ($GQ_MODEL) or card-prefixed names."""
    if not isinstance(model, str) or not model.strip():
        raise SystemExit('refused: --model must be a non-empty string (use "$GQ_MODEL")')
    cleaned = model.strip()
    if 'split' in cleaned.lower():
        raise SystemExit(f'refused: split model alias {cleaned!r} is not allowed')
    return cleaned


def _check_public_doc_id(doc_id: str) -> None:
    low = doc_id.lower()
    if any(marker in low for marker in PRIVATE_DOC_MARKERS):
        raise SystemExit(f'refused: private document marker detected in doc_id {doc_id!r}')


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open('r', encoding='utf-8') as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


# --- Exact frozen wording reuse (D-161 / MV-135) ------------------------------------------------------------------

def load_frozen_scheme() -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (arms_M, marks_by_name) reusing frozen D-161 / MV-135 wordings verbatim."""
    arms = {'M': d132.build_arms()['M']}
    marks = {m['name']: m for m in d132.seven_marks()}
    marks.update(d159.mark_texts())
    if tuple(marks.keys()) != ALL_MARKS:
        marks = {name: marks[name] for name in ALL_MARKS}
    return arms, marks


def build_task_prompt(
    view: dict[str, Any],
    chunk: tuple[int, int],
    task: str,
    arms: dict[str, dict],
    marks: dict[str, dict],
) -> str:
    if task == 'role':
        return d132.role_prompt('M', view, chunk, arms)
    if task.startswith('mark:'):
        mark_name = task.split(':', 1)[1]
        if mark_name not in marks:
            raise ValueError(f'unknown mark task: {task!r}')
        return v3.build_mark_prompt(view, chunk, marks[mark_name])
    raise ValueError(f'unknown task: {task!r}')


def parse_task_reply(reply: str, n: int, task: str) -> list[str | None]:
    """Parse gateway reply using verbatim D-112 parsers; role codes mapped to ROLE_NAMES."""
    if task == 'role':
        codes = v3.parse_roles(reply or '', n, ROLES)
        return [None if c is None else ROLE_NAMES[c] for c in codes]
    if task.startswith('mark:'):
        return list(v3.parse_marks(reply or '', n))
    raise ValueError(f'unknown task: {task!r}')


# --- Local Gateway Client (D-196 plain $GQ_MODEL, local-only) -----------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, 'redirect refused', headers, fp)


class _TransientGatewayError(RuntimeError):
    pass


def _resolve_api_key(explicit_key: str | None = None) -> str | None:
    if explicit_key is not None:
        return explicit_key.strip() or None
    env_key = (os.environ.get('LOCAL_LLM_API_KEY') or '').strip()
    if env_key:
        return env_key
    for candidate in (Path('/work/embed-write/.env'), REPO / '.env'):
        if candidate.is_file():
            key = zrl.read_key(candidate)
            if key:
                return key
    return None


def _validate_local_base_url(base_url: str) -> tuple[str, bool]:
    parsed = urllib.parse.urlsplit(base_url.strip())
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise SystemExit(f'refused: invalid gateway base URL {base_url!r}')
    host = parsed.hostname.lower()
    is_loopback = host in ('127.0.0.1', 'localhost', '::1')
    if not is_loopback and host != ALLOWED_REMOTE_HOST:
        raise SystemExit(f'refused: non-local gateway host {host!r} (only loopback or {ALLOWED_REMOTE_HOST} allowed)')
    check_url(base_url, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))
    return base_url.rstrip('/'), is_loopback


class LocalGatewayClient:
    """Local-only OpenAI-compatible client accepting plain $GQ_MODEL IDs (D-196)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> None:
        raw_url = base_url or os.environ.get('LOCAL_LLM_BASE_URL') or DEFAULT_GATEWAY_URL
        self.base_url, self.is_loopback = _validate_local_base_url(raw_url)
        self.endpoint = (
            self.base_url
            if self.base_url.endswith('/chat/completions')
            else f'{self.base_url}/chat/completions'
        )
        self.api_key = _resolve_api_key(api_key)
        if not self.is_loopback and not self.api_key and transport is None:
            raise SystemExit('refused: LOCAL_LLM_API_KEY missing; cannot call local gateway')
        self._transport = transport
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def chat(
        self,
        model: str,
        prompt: str,
        *,
        max_tokens: int = MAX_TOKENS,
        timeout: float = TIMEOUT_S,
    ) -> dict[str, Any]:
        model_id = validate_model_id(model)
        check_url(self.endpoint, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))
        payload = {
            'model': model_id,
            'temperature': 0.0,
            'max_tokens': int(max_tokens),
            'presence_penalty': 0,
            'messages': [{'role': 'user', 'content': prompt}],
        }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        headers = {'Content-Type': 'application/json'}
        if self.api_key and not self.is_loopback:
            headers['Authorization'] = f'Bearer {self.api_key}'
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method='POST')
        t0 = time.monotonic()
        if self._transport is not None:
            raw = self._transport(req, float(timeout))
        else:
            try:
                with self._opener.open(req, timeout=float(timeout)) as resp:
                    raw = resp.read()
            except urllib.error.HTTPError as exc:
                raise _TransientGatewayError(f'http {exc.code}') from None
            except Exception as exc:
                kind = 'timeout' if isinstance(exc, TimeoutError) or 'timed out' in str(exc).lower() else 'connection'
                raise _TransientGatewayError(kind) from None
        elapsed = time.monotonic() - t0
        try:
            data = json.loads(raw.decode('utf-8'))
            choice = data['choices'][0]
            content = choice['message']['content']
            if not isinstance(content, str):
                raise ValueError('content is not str')
        except (UnicodeDecodeError, ValueError, KeyError, IndexError, TypeError):
            return {
                'text': None,
                'finish_reason': None,
                'model': None,
                'seconds': elapsed,
            }
        return {
            'text': content,
            'finish_reason': choice.get('finish_reason'),
            'model': data.get('model'),
            'seconds': elapsed,
        }


# --- Subcommand 1: freeze -----------------------------------------------------------------------------------------

def _resegment_section(sec: dict[str, Any]) -> dict[str, Any]:
    """Re-segment every paragraph of a section using service.segment.segment_sentences."""
    new_paras = []
    for idx, p in enumerate(sec.get('paragraphs', [])):
        text = p.get('text', '')
        frames = list(segment_sentences(text))
        new_paras.append({
            'paragraph': p.get('paragraph', idx),
            'text': text,
            'frame': frames,
        })
    return {
        'doc': sec['doc'],
        'section': sec['section'],
        'heading': sec.get('heading') or '',
        'paragraphs': new_paras,
        'area': sec.get('domain') or sec.get('area') or '',
        'domain': sec.get('domain') or sec.get('area') or '',
        'super_domain': sec.get('super_domain') or '',
        'source': sec.get('source') or '',
    }


def _section_sentences(sec: dict[str, Any]) -> list[str]:
    return [s for p in sec['paragraphs'] for s in p['frame']]


def _select_doc_sections(
    doc_sections: list[dict[str, Any]],
    rng: np.random.Generator,
    arms: dict[str, dict],
) -> list[dict[str, Any]]:
    """Select complete sections (preferring 5 <= n_sents <= 60) until >= 60 sents (cap <= 80 when possible)."""
    valid: list[tuple[dict[str, Any], int]] = []
    for sec in doc_sections:
        sents = _section_sentences(sec)
        n = len(sents)
        if n == 0:
            continue
        # Ensure the section fits safely under the prompt byte limit for a 10-sentence chunk
        sample_chunk = (0, min(CHUNK, n))
        p_bytes = len(d132.role_prompt('M', sec, sample_chunk, arms).encode('utf-8'))
        if p_bytes > d132.MAX_PROMPT_BYTES:
            continue
        valid.append((sec, n))

    if not valid:
        raise SystemExit(f"refused: document {doc_sections[0]['doc']!r} has no valid sections within prompt limit")

    preferred = [item for item in valid if 5 <= item[1] <= 60]
    others = [item for item in valid if not (5 <= item[1] <= 60)]

    order = rng.permutation(len(preferred)) if preferred else []
    shuffled_pref = [preferred[int(i)] for i in order]

    chosen: list[tuple[dict[str, Any], int, int]] = []  # (sec, start, end)
    chosen_ids: set[str] = set()
    total = 0

    # Pass 1: greedily add preferred sections while keeping total <= 80
    remaining_pref: list[tuple[dict[str, Any], int]] = []
    for sec, n in shuffled_pref:
        if total >= 60:
            break
        if total + n <= 80:
            chosen.append((sec, 0, n))
            chosen_ids.add(sec['section'])
            total += n
        else:
            remaining_pref.append((sec, n))

    # Pass 2: if still < 60, add smallest remaining preferred section
    if total < 60 and remaining_pref:
        remaining_pref.sort(key=lambda x: x[1])
        for sec, n in remaining_pref:
            if total >= 60:
                break
            chosen.append((sec, 0, n))
            chosen_ids.add(sec['section'])
            total += n

    # Pass 3: if still < 60, use non-preferred sections (shortest first); if only longer sections exist, cap at 60
    if total < 60 and others:
        others.sort(key=lambda x: x[1])
        for sec, n in others:
            if total >= 60:
                break
            if total == 0 and n > 60:
                cap = min(60, n)
                chosen.append((sec, 0, cap))
                chosen_ids.add(sec['section'])
                total += cap
            elif n <= 60:
                chosen.append((sec, 0, n))
                chosen_ids.add(sec['section'])
                total += n
            else:
                need = max(1, 60 - total)
                chosen.append((sec, 0, min(need, n)))
                chosen_ids.add(sec['section'])
                total += min(need, n)

    # Preserve natural document section order
    sec_pos = {s['section']: idx for idx, s in enumerate(doc_sections)}
    chosen.sort(key=lambda item: sec_pos[item[0]['section']])
    out = []
    for sec, a, b in chosen:
        row = dict(sec)
        row['stretch'] = [int(a), int(b)]
        out.append(row)
    return out


def _build_jobs_from_rows(
    rows: list[dict[str, Any]],
    repeat_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic chunk jobs: main pass then repeat pass (role + 7 passing marks + own_conc)."""
    tasks = [('role', 'role'), *((f'mark:{m}', 'marks7') for m in PASSING_MARKS), (f'mark:{OWN_CONCLUSION_MARK}', 'own_conc')]
    jobs: list[dict[str, Any]] = []

    for row_idx, row in enumerate(rows):
        a, b = row['stretch']
        for start in range(a, b, CHUNK):
            end = min(start + CHUNK, b)
            for task, group in tasks:
                jobs.append({
                    'job_key': f'main:{row_idx}:{start}:{end}:{task}',
                    'stage': 'main',
                    'row_idx': row_idx,
                    'doc': row['doc'],
                    'section': row['section'],
                    'chunk': [start, end],
                    'task': task,
                    'group': group,
                })

    for rep in repeat_chunks:
        row_idx = int(rep['row_idx'])
        start, end = int(rep['chunk'][0]), int(rep['chunk'][1])
        row = rows[row_idx]
        for task, group in tasks:
            jobs.append({
                'job_key': f'repeat:{row_idx}:{start}:{end}:{task}',
                'stage': 'repeat',
                'row_idx': row_idx,
                'doc': row['doc'],
                'section': row['section'],
                'chunk': [start, end],
                'task': task,
                'group': group,
            })

    return jobs


def freeze(
    *,
    pub_dir: Path = DEFAULT_PUBLIC_DIR,
    ood_sections: Path = DEFAULT_OOD_SECTIONS,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Deterministically freeze stratified public sample, doc-level split, and self-repeat subset."""
    pub_dir = Path(pub_dir)
    ood_sections = Path(ood_sections)
    out_dir = Path(out_dir)

    manifest_path = pub_dir / 'manifest.json'
    sections_path = pub_dir / 'sections.jsonl'
    if not manifest_path.is_file() or not sections_path.is_file():
        raise SystemExit(f'refused: missing manifest.json or sections.jsonl in {pub_dir}')
    if not ood_sections.is_file():
        raise SystemExit(f'refused: missing public-ood-eval sections file {ood_sections}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    doc_meta: dict[str, dict[str, Any]] = {}
    for entry in manifest.get('documents', []):
        doc_id = entry['doc_id']
        _check_public_doc_id(doc_id)
        lic = entry.get('license', '')
        if lic not in ALLOWED_LICENSES:
            raise SystemExit(f'refused: document {doc_id!r} has non-open or unverified license {lic!r}')
        doc_meta[doc_id] = entry

    ood_docs = {row['doc'] for row in _load_jsonl(ood_sections)}
    overlap = sorted(set(doc_meta) & ood_docs)
    if overlap:
        raise SystemExit(f'refused: {len(overlap)} document ID overlap(s) with public-ood-eval: {overlap[:5]}')

    raw_sections = _load_jsonl(sections_path)
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sec in raw_sections:
        doc_id = sec['doc']
        _check_public_doc_id(doc_id)
        if doc_id not in doc_meta:
            raise SystemExit(f'refused: section doc {doc_id!r} missing from verified manifest.json')
        by_doc[doc_id].append(_resegment_section(sec))

    missing_docs = sorted(set(doc_meta) - set(by_doc))
    if missing_docs:
        raise SystemExit(f'refused: {len(missing_docs)} manifest docs missing from sections.jsonl')

    arms, marks = load_frozen_scheme()
    rng = np.random.default_rng(int(seed))

    # Deterministic document-level split: 1 doc per stratum -> cal_val, rest -> train
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for doc_id, meta in sorted(doc_meta.items()):
        by_stratum[meta['domain']].append(doc_id)

    split_by_doc: dict[str, str] = {}
    for stratum in sorted(by_stratum):
        docs = sorted(by_stratum[stratum])
        if len(docs) < 2:
            raise SystemExit(f'refused: stratum {stratum!r} has fewer than 2 documents')
        val_idx = int(rng.integers(0, len(docs)))
        for idx, doc_id in enumerate(docs):
            split_by_doc[doc_id] = 'cal_val' if idx == val_idx else 'train'

    # Deterministic section selection per document
    rows: list[dict[str, Any]] = []
    for doc_id in sorted(by_doc):
        meta = doc_meta[doc_id]
        selected = _select_doc_sections(by_doc[doc_id], rng, arms)
        for sec in selected:
            sec['license'] = meta['license']
            sec['split'] = split_by_doc[doc_id]
            sec['area'] = meta['domain']
            sec['domain'] = meta['domain']
            sec['super_domain'] = meta.get('super_domain', sec.get('super_domain', ''))
            sec['source'] = meta.get('source', sec.get('source', ''))
            rows.append(sec)

    # Deterministic self-repeat subset: 1 exact 10-sentence main chunk per stratum
    repeat_chunks: list[dict[str, Any]] = []
    rows_by_stratum: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        rows_by_stratum[row['area']].append((idx, row))

    for stratum in sorted(rows_by_stratum):
        candidates_full = []
        candidates_any = []
        for row_idx, row in rows_by_stratum[stratum]:
            a, b = row['stretch']
            if b - a >= CHUNK:
                candidates_full.append((row_idx, row, [a, a + CHUNK]))
            elif b > a:
                candidates_any.append((row_idx, row, [a, b]))
        pool = candidates_full or candidates_any
        pick = pool[int(rng.integers(0, len(pool)))]
        row_idx, row, chunk = pick
        repeat_chunks.append({
            'stratum': stratum,
            'row_idx': row_idx,
            'doc': row['doc'],
            'section': row['section'],
            'chunk': chunk,
        })

    jobs = _build_jobs_from_rows(rows, repeat_chunks)

    wording_sha = {
        'arm_M': _sha256_bytes(json.dumps(arms['M'], sort_keys=True, ensure_ascii=False).encode('utf-8')),
        'all_marks': _sha256_bytes(json.dumps(marks, sort_keys=True, ensure_ascii=False).encode('utf-8')),
    }

    sample_obj = {
        'schema_version': 'd201-public-labels-v1',
        'seed': int(seed),
        'basis': 'LLM-built / public-only provisional',
        'expert_count': 0,
        'cloud_spend_usd': 0.0,
        'ood_eval_doc_overlap': 0,
        'roles': list(ROLES),
        'passing_marks': list(PASSING_MARKS),
        'own_conclusion_mark': OWN_CONCLUSION_MARK,
        'all_marks': list(ALL_MARKS),
        'wording_sha256': wording_sha,
        'split_by_doc': split_by_doc,
        'repeat_chunks': repeat_chunks,
        'rows': rows,
        'jobs': jobs,
    }
    sample_sha = _write_atomic(out_dir / 'sample.json', _json_bytes(sample_obj), mode=0o600)

    split_counts = {
        sp: {
            'docs': sum(1 for v in split_by_doc.values() if v == sp),
            'sections': sum(1 for r in rows if r['split'] == sp),
            'sentences': sum(r['stretch'][1] - r['stretch'][0] for r in rows if r['split'] == sp),
        }
        for sp in ('train', 'cal_val')
    }
    stratum_counts = {
        st: {
            'docs': len(docs),
            'sentences': sum(r['stretch'][1] - r['stretch'][0] for r in rows if r['area'] == st),
        }
        for st, docs in sorted(by_stratum.items())
    }
    license_counts = dict(sorted(Counter(meta['license'] for meta in doc_meta.values()).items()))
    doc_sent_counts = [
        sum(r['stretch'][1] - r['stretch'][0] for r in rows if r['doc'] == d)
        for d in sorted(doc_meta)
    ]

    meta_obj = {
        'schema_version': 'd201-public-labels-v1',
        'seed': int(seed),
        'created_utc': _utc_now(),
        'basis': 'LLM-built / public-only provisional',
        'expert_count': 0,
        'cloud_spend_usd': 0.0,
        'private_data_used': False,
        'ood_eval_doc_overlap': 0,
        'ood_eval_docs_checked': len(ood_docs),
        'n_docs': len(doc_meta),
        'n_sections': len(rows),
        'n_sentences': sum(doc_sent_counts),
        'doc_sentences_min': min(doc_sent_counts),
        'doc_sentences_median': int(np.median(doc_sent_counts)),
        'doc_sentences_max': max(doc_sent_counts),
        'split_counts': split_counts,
        'stratum_counts': stratum_counts,
        'license_counts': license_counts,
        'n_repeat_chunks': len(repeat_chunks),
        'n_repeat_sentences': sum(rc['chunk'][1] - rc['chunk'][0] for rc in repeat_chunks),
        'n_jobs': len(jobs),
        'n_main_jobs': sum(1 for j in jobs if j['stage'] == 'main'),
        'n_repeat_jobs': sum(1 for j in jobs if j['stage'] == 'repeat'),
        'sample_sha256': sample_sha,
        'wording_sha256': wording_sha,
    }
    _write_atomic(out_dir / 'freeze_meta.json', _json_bytes(meta_obj), mode=0o600)
    return meta_obj


# --- Subcommand 2: label ------------------------------------------------------------------------------------------

def _load_journal(path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    jobs: dict[str, dict[str, Any]] = {}
    headers: list[dict[str, Any]] = []
    if not path.is_file():
        return jobs, headers
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        # Crash-safe: truncate incomplete trailing line before resuming
        cut = data.rfind(b'\n') + 1
        os.truncate(path, cut)
        data = data[:cut]
    for raw_line in data.decode('utf-8').splitlines():
        s = raw_line.strip()
        if not s:
            continue
        rec = json.loads(s)
        if rec.get('event') == 'header':
            headers.append(rec)
        elif rec.get('event') == 'job' and 'job_key' in rec:
            jobs[rec['job_key']] = rec
    return jobs, headers


def run_label(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    reader: str,
    model: str,
    base_url: str | None = None,
    timeout: float = TIMEOUT_S,
    client: Any = None,
    lease_id: str | None = None,
    pause_s: float = 2.0,
) -> dict[str, Any]:
    """Run resumable local-gateway labelling for one reader into out_dir/run/<reader>.jsonl."""
    out_dir = Path(out_dir)
    model_id = validate_model_id(model)
    sample_path = out_dir / 'sample.json'
    if not sample_path.is_file():
        raise SystemExit(f'refused: {sample_path} is missing; run freeze first')

    resolved_lease = lease_id or _active_lease_id()
    if client is None and not resolved_lease:
        raise SystemExit('refused: active gq lease required (GQ_LEASE_ID / GQ_LEASE missing)')

    sample = json.loads(sample_path.read_text(encoding='utf-8'))
    sample_sha = _sha256_file(sample_path)
    rows = sample['rows']
    jobs = sample['jobs']
    arms, marks = load_frozen_scheme()

    gw = client if client is not None else LocalGatewayClient(base_url=base_url)
    journal_path = out_dir / 'run' / f'{reader}.jsonl'
    done, _ = _load_journal(journal_path)

    _append_jsonl_0600(journal_path, {
        'event': 'header',
        'reader': reader,
        'model': model_id,
        'lease_id': resolved_lease,
        'sample_sha256': sample_sha,
        'started_at': _utc_now(),
    })

    skipped_resume = 0
    executed = 0
    t_start = time.monotonic()

    for idx, job in enumerate(jobs, 1):
        key = job['job_key']
        if key in done:
            skipped_resume += 1
            continue

        view = rows[job['row_idx']]
        chunk = (int(job['chunk'][0]), int(job['chunk'][1]))
        n = chunk[1] - chunk[0]
        task = job['task']
        prompt = build_task_prompt(view, chunk, task, arms, marks)

        labels: list[str | None] = [None] * n
        attempts = 0
        total_seconds = 0.0
        finish_reason = None
        last_error = None
        returned_model = None

        for parse_try in range(MAX_PARSE_RETRIES + 1):
            resp = None
            for net_try in range(MAX_TRANSIENT_RETRIES + 1):
                attempts += 1
                try:
                    resp = gw.chat(model_id, prompt, max_tokens=MAX_TOKENS, timeout=timeout)
                    last_error = None
                    break
                except _TransientGatewayError as exc:
                    last_error = str(exc)
                    if net_try < MAX_TRANSIENT_RETRIES:
                        time.sleep(pause_s * (net_try + 1))
            if resp is None:
                break
            total_seconds += float(resp.get('seconds') or 0.0)
            finish_reason = resp.get('finish_reason')
            returned_model = resp.get('model')
            labels = parse_task_reply(resp.get('text') or '', n, task)
            if None not in labels:
                break

        status = 'ok' if (len(labels) == n and None not in labels) else 'unanswered'
        record = {
            'event': 'job',
            'job_key': key,
            'stage': job['stage'],
            'row_idx': job['row_idx'],
            'doc': job['doc'],
            'section': job['section'],
            'chunk': list(chunk),
            'task': task,
            'group': job['group'],
            'status': status,
            'labels': labels,
            'attempts': attempts,
            'seconds': round(total_seconds, 4),
            'finish_reason': finish_reason,
            'error': last_error,
            'model': model_id,
            'returned_model': returned_model,
            'lease_id': resolved_lease,
        }
        _append_jsonl_0600(journal_path, record)
        done[key] = record
        executed += 1

        if executed % 200 == 0 or idx == len(jobs):
            elapsed = time.monotonic() - t_start
            rate = executed / elapsed if elapsed > 0 else 0.0
            rem = (len(jobs) - idx) / rate if rate > 0 else 0.0
            print(
                f'[{reader}] {idx}/{len(jobs)} jobs (executed={executed}, skipped={skipped_resume}, '
                f'elapsed={elapsed:.1f}s, eta={rem:.1f}s)',
                flush=True,
            )

    all_recs = [done[j['job_key']] for j in jobs]
    n_ok = sum(1 for r in all_recs if r['status'] == 'ok')
    n_unanswered = len(all_recs) - n_ok
    return {
        'reader': reader,
        'model': model_id,
        'lease_id': resolved_lease,
        'jobs_total': len(jobs),
        'jobs_executed': executed,
        'jobs_skipped_resume': skipped_resume,
        'jobs_ok': n_ok,
        'jobs_unanswered': n_unanswered,
        'total_seconds': round(sum(float(r.get('seconds') or 0.0) for r in all_recs), 3),
    }


# --- Subcommand 3: build-table ------------------------------------------------------------------------------------

def _make_cell(kind: str, a: str | None, b: str | None) -> dict[str, Any]:
    """Exact d159_relabel.label_cell plus {a, b, agreed, state} fields."""
    base = d159.label_cell(kind, a, b)
    return {
        **base,
        'a': a,
        'b': b,
        'agreed': d159.agreed(base),
        'state': d159.state(base),
    }


def _collect_reader_answers(
    sample: dict[str, Any],
    journal_jobs: dict[str, dict[str, Any]],
    reader: str,
) -> tuple[dict[tuple[int, int], dict[str, str | None]], dict[str, list[tuple[str | None, str | None]]]]:
    """Verify journal completeness and extract per-sentence main answers + repeat pairs."""
    jobs = sample['jobs']
    missing = [j['job_key'] for j in jobs if j['job_key'] not in journal_jobs]
    if missing:
        raise SystemExit(
            f'refused: journal for {reader!r} is incomplete ({len(missing)} missing jobs, first={missing[0]!r})'
        )

    main_ans: dict[tuple[int, int], dict[str, str | None]] = defaultdict(dict)
    repeat_pairs: dict[str, list[tuple[str | None, str | None]]] = defaultdict(list)

    for job in jobs:
        rec = journal_jobs[job['job_key']]
        a, b = int(job['chunk'][0]), int(job['chunk'][1])
        labels = rec['labels']
        if len(labels) != b - a:
            raise SystemExit(f'refused: label length mismatch for {job["job_key"]}')
        if job['stage'] == 'main':
            for offset, val in enumerate(labels):
                main_ans[(int(job['row_idx']), a + offset)][job['task']] = val
        else:
            for offset, val in enumerate(labels):
                first_val = main_ans[(int(job['row_idx']), a + offset)].get(job['task'])
                repeat_pairs[job['task']].append((first_val, val))

    return main_ans, repeat_pairs


def _bootstrap_kappa(
    docs: list[str],
    sources: list[str],
    vals_a: list[str | None],
    vals_b: list[str | None],
    *,
    kind: str,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Cohen's kappa + 95% doc-bootstrap CI using d132.Sample and d132.kappas."""
    code_map = {name: i for i, name in enumerate(ROLE_NAMES if kind == 'role' else ('no', 'yes'))}
    arr_a = np.array([code_map.get(v, -1) for v in vals_a], dtype=int)
    arr_b = np.array([code_map.get(v, -1) for v in vals_b], dtype=int)
    both_valid = (arr_a >= 0) & (arr_b >= 0)
    n_both = int(both_valid.sum())
    raw_agree = float((arr_a[both_valid] == arr_b[both_valid]).mean()) if n_both else None

    sample = d132.Sample(docs, sources, {'x': (arr_a, arr_b)})
    per_doc = sample.confusion('x')
    point_overall, point_per_class = d132.kappas(per_doc.sum(0))
    weights = sample.weights(draws, BOOTSTRAP_SEED)
    boot_conf = (weights @ per_doc.reshape(len(per_doc), 81)).reshape(-1, 9, 9)
    boot_overall, boot_per_class = d132.kappas(boot_conf)

    out: dict[str, Any] = {
        'n_both_answered': n_both,
        'raw_agreement': d132._num(raw_agree),
        'kappa': d132._num(point_overall),
        'ci95': d132._ci(boot_overall),
    }
    if kind == 'role':
        by_role = {}
        for idx, name in enumerate(ROLE_NAMES):
            a_cnt = sum(v == name for v in vals_a)
            b_cnt = sum(v == name for v in vals_b)
            ag_cnt = sum(va == name and vb == name for va, vb in zip(vals_a, vals_b))
            by_role[name] = {
                'a_count': int(a_cnt),
                'b_count': int(b_cnt),
                'agreed_count': int(ag_cnt),
                'kappa': d132._num(point_per_class[idx]),
                'ci95': d132._ci(boot_per_class[:, idx]),
            }
        out['by_role'] = by_role
    return out


def _reader_validity(
    reader_name: str,
    jobs: list[dict[str, Any]],
    journal_jobs: dict[str, dict[str, Any]],
    headers: list[dict[str, Any]],
    repeat_pairs: dict[str, list[tuple[str | None, str | None]]],
    n_sentences: int,
) -> dict[str, Any]:
    main_jobs = [journal_jobs[j['job_key']] for j in jobs if j['stage'] == 'main']
    all_jobs = [journal_jobs[j['job_key']] for j in jobs]
    parse_errors = sum(1 for r in all_jobs if r.get('status') != 'ok')
    total_seconds = sum(float(r.get('seconds') or 0.0) for r in all_jobs)

    # Answered rate per task on main pass (excluding None and 'unsure')
    answered_by_task: dict[str, dict[str, Any]] = {}
    for task in ('role', *(f'mark:{m}' for m in ALL_MARKS)):
        vals = [v for r in main_jobs if r['task'] == task for v in r['labels']]
        n_ans = sum(1 for v in vals if v is not None and v != 'unsure')
        label = 'role' if task == 'role' else task.split(':', 1)[1]
        answered_by_task[label] = {
            'answered': n_ans,
            'total': len(vals),
            'rate': round(n_ans / len(vals), 6) if vals else None,
        }

    # Self-repeat consistency
    repeat_same: dict[str, float | None] = {}
    for task, pairs in repeat_pairs.items():
        valid = [(x, y) for x, y in pairs if x is not None and x != 'unsure' and y is not None and y != 'unsure']
        label = 'role' if task == 'role' else task.split(':', 1)[1]
        repeat_same[label] = round(sum(x == y for x, y in valid) / len(valid), 6) if valid else None

    models_used = sorted({r.get('model') for r in all_jobs if r.get('model')})
    lease_ids = sorted({str(r.get('lease_id')) for r in (*headers, *all_jobs) if r.get('lease_id')})

    return {
        'reader': reader_name,
        'models_used': models_used,
        'lease_ids': lease_ids,
        'jobs_total': len(all_jobs),
        'jobs_parse_error': parse_errors,
        'parse_error_rate': round(parse_errors / len(all_jobs), 6) if all_jobs else 0.0,
        'total_seconds': round(total_seconds, 3),
        's_per_sent': round(total_seconds / n_sentences, 4) if n_sentences else None,
        'answered': answered_by_task,
        'repeat_same': repeat_same,
    }


def build_table(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    reader_a: str = 'gemma26b',
    reader_b: str = 'qwen27b',
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Combine both teacher journals into table-public-train.jsonl, sections-selected.jsonl, summary.json."""
    out_dir = Path(out_dir)
    sample_path = out_dir / 'sample.json'
    if not sample_path.is_file():
        raise SystemExit(f'refused: {sample_path} is missing')

    sample = json.loads(sample_path.read_text(encoding='utf-8'))
    sample_sha = _sha256_file(sample_path)
    rows = sample['rows']
    jobs = sample['jobs']

    jobs_a, heads_a = _load_journal(out_dir / 'run' / f'{reader_a}.jsonl')
    jobs_b, heads_b = _load_journal(out_dir / 'run' / f'{reader_b}.jsonl')

    ans_a, rep_a = _collect_reader_answers(sample, jobs_a, reader_a)
    ans_b, rep_b = _collect_reader_answers(sample, jobs_b, reader_b)

    table_lines: list[str] = []
    docs: list[str] = []
    sources: list[str] = []
    role_a_vals: list[str | None] = []
    role_b_vals: list[str | None] = []
    role_states: Counter[str] = Counter()
    mark_a_vals: dict[str, list[str | None]] = {m: [] for m in ALL_MARKS}
    mark_b_vals: dict[str, list[str | None]] = {m: [] for m in ALL_MARKS}
    mark_cells: dict[str, list[dict[str, Any]]] = {m: [] for m in ALL_MARKS}

    for row_idx, row in enumerate(rows):
        sents = _section_sentences(row)
        a_idx, b_idx = int(row['stretch'][0]), int(row['stretch'][1])
        for s_idx in range(a_idx, b_idx):
            la = ans_a[(row_idx, s_idx)]
            lb = ans_b[(row_idx, s_idx)]
            ra, rb = la.get('role'), lb.get('role')
            rcell = _make_cell('role', ra, rb)
            role_a_vals.append(ra)
            role_b_vals.append(rb)
            role_states[rcell['state']] += 1

            mcells: dict[str, dict[str, Any]] = {}
            for m in ALL_MARKS:
                ma, mb = la.get(f'mark:{m}'), lb.get(f'mark:{m}')
                mc = _make_cell('mark', ma, mb)
                mcells[m] = mc
                mark_a_vals[m].append(ma)
                mark_b_vals[m].append(mb)
                mark_cells[m].append(mc)

            docs.append(row['doc'])
            sources.append(row['source'])

            record = {
                'doc': row['doc'],
                'section': row['section'],
                'sentence': s_idx,
                'heading': row.get('heading') or '',
                'text': sents[s_idx],
                'area': row['area'],
                'source': row['source'],
                'license': row['license'],
                'split': row['split'],
                'use': 'main',
                'counts': True,
                'top_up': [],
                'role': rcell,
                'marks': mcells,
            }
            table_lines.append(json.dumps(record, ensure_ascii=False, allow_nan=False))

    table_bytes = ('\n'.join(table_lines) + '\n').encode('utf-8')
    table_sha = _write_atomic(out_dir / 'table-public-train.jsonl', table_bytes, mode=0o600)

    sec_lines = [json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows]
    sec_bytes = ('\n'.join(sec_lines) + '\n').encode('utf-8')
    sec_sha = _write_atomic(out_dir / 'sections-selected.jsonl', sec_bytes, mode=0o600)

    n_sentences = len(table_lines)
    role_ag = _bootstrap_kappa(docs, sources, role_a_vals, role_b_vals, kind='role', draws=bootstrap_draws)
    role_ag['states'] = {k: int(role_states[k]) for k in ('agreed', 'split', 'none')}

    marks_ag: dict[str, Any] = {}
    for m in ALL_MARKS:
        ag = _bootstrap_kappa(docs, sources, mark_a_vals[m], mark_b_vals[m], kind='mark', draws=bootstrap_draws)
        cells = mark_cells[m]
        st = Counter(c['state'] for c in cells)
        a_ans = [v for v in mark_a_vals[m] if v in ('yes', 'no')]
        b_ans = [v for v in mark_b_vals[m] if v in ('yes', 'no')]
        both_yes = sum(1 for c in cells if c['a'] == 'yes' and c['b'] == 'yes')
        both_no = sum(1 for c in cells if c['a'] == 'no' and c['b'] == 'no')
        ag['both_yes'] = both_yes
        ag['both_no'] = both_no
        ag['states'] = {k: int(st[k]) for k in ('agreed', 'split', 'none')}
        ag['a_pos_rate'] = round(sum(v == 'yes' for v in a_ans) / len(a_ans), 6) if a_ans else None
        ag['b_pos_rate'] = round(sum(v == 'yes' for v in b_ans) / len(b_ans), 6) if b_ans else None
        ag['agreed_pos_rate'] = round(both_yes / (both_yes + both_no), 6) if (both_yes + both_no) else None
        marks_ag[m] = ag

    split_by_doc = sample['split_by_doc']
    split_counts = {
        sp: {
            'docs': sum(1 for v in split_by_doc.values() if v == sp),
            'sections': sum(1 for r in rows if r['split'] == sp),
            'sentences': sum(r['stretch'][1] - r['stretch'][0] for r in rows if r['split'] == sp),
        }
        for sp in ('train', 'cal_val')
    }
    license_counts = dict(sorted(Counter(
        {r['doc']: r['license'] for r in rows}.values()
    ).items()))
    stratum_counts = {
        st: {
            'docs': len({r['doc'] for r in rows if r['area'] == st}),
            'sentences': sum(r['stretch'][1] - r['stretch'][0] for r in rows if r['area'] == st),
        }
        for st in sorted({r['area'] for r in rows})
    }

    summary = {
        'schema_version': 'd201-public-labels-v1',
        'created_utc': _utc_now(),
        'basis': 'LLM-built / public-only provisional',
        'expert_count': 0,
        'cloud_spend_usd': 0.0,
        'private_data_used': False,
        'ood_eval_doc_overlap': int(sample['ood_eval_doc_overlap']),
        'n_docs': len(split_by_doc),
        'n_sections': len(rows),
        'n_sentences': n_sentences,
        'split_counts': split_counts,
        'license_counts': license_counts,
        'stratum_counts': stratum_counts,
        'bootstrap_draws': int(bootstrap_draws),
        'readers': {
            reader_a: _reader_validity(reader_a, jobs, jobs_a, heads_a, rep_a, n_sentences),
            reader_b: _reader_validity(reader_b, jobs, jobs_b, heads_b, rep_b, n_sentences),
        },
        'agreement': {
            'role': role_ag,
            'marks': marks_ag,
        },
        'sha256': {
            'table_sha256': table_sha,
            'sections_selected_sha256': sec_sha,
            'sample_sha256': sample_sha,
        },
    }
    _write_atomic(out_dir / 'summary.json', _json_bytes(summary), mode=0o600)
    return summary


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='D-201/D-202 public-only dual-teacher labelling pipeline')
    sub = ap.add_subparsers(dest='command', required=True)

    p_freeze = sub.add_parser('freeze', help='Freeze deterministic stratified public sample')
    p_freeze.add_argument('--pub-dir', type=Path, default=DEFAULT_PUBLIC_DIR)
    p_freeze.add_argument('--ood-sections', type=Path, default=DEFAULT_OOD_SECTIONS)
    p_freeze.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_freeze.add_argument('--seed', type=int, default=DEFAULT_SEED)

    p_label = sub.add_parser('label', help='Run resumable local-gateway labelling for one reader')
    p_label.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_label.add_argument('--reader', required=True)
    p_label.add_argument('--model', required=True)
    p_label.add_argument('--base-url', default=None)
    p_label.add_argument('--timeout', type=float, default=TIMEOUT_S)

    p_build = sub.add_parser('build-table', help='Assemble table-public-train.jsonl and summary.json')
    p_build.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_build.add_argument('--reader-a', default='gemma26b')
    p_build.add_argument('--reader-b', default='qwen27b')
    p_build.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = ap.parse_args(argv)
    if args.command == 'freeze':
        res = freeze(pub_dir=args.pub_dir, ood_sections=args.ood_sections, out_dir=args.out, seed=args.seed)
    elif args.command == 'label':
        res = run_label(out_dir=args.out, reader=args.reader, model=args.model, base_url=args.base_url, timeout=args.timeout)
    else:
        res = build_table(
            out_dir=args.out,
            reader_a=args.reader_a,
            reader_b=args.reader_b,
            bootstrap_draws=args.bootstrap_draws,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
