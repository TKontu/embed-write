"""D-202: Apache-2.0-first single-3090 teacher screen on open-license public documents (R313/A813).

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d202_apache2_teacher_screen freeze --public-dir /work/embed-write/output/public-mv127 --out OUT
    python -m experiments.d202_apache2_teacher_screen read --out OUT --reader qwen3.8-27b-hq --model "$GQ_MODEL"
    python -m experiments.d202_apache2_teacher_screen score --out OUT

Strict public-only isolation (D-201 item 1 / I9):
- Reads ONLY from ``--public-dir`` after verifying every document license is in ``ALLOWED_LICENSES`` and refusing
  any path or identifier containing private corpus tokens.
- Uses the frozen D-161 wording M role prompt (``d132.build_arms()['M']``, ``d132.role_prompt``) and parser
  (``v3.parse_roles`` / ``closed_labelling._own.parse_roles``) verbatim.
- Calls only the local-only OpenAI-compatible gateway (``d114.LocalClient``, $0.00 USD, zero cloud API calls).
- Writes ``summary.json`` with mode ``0o600`` containing counts and metrics only (zero raw text).
- LLM-built and provisional (``expert_count = 0``).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d159_relabel
from experiments import moves_inventory as mi

LOCAL_MODEL_RE = re.compile(r'^(?:c[02]\.)?[A-Za-z0-9][A-Za-z0-9._-]*$')

DEFAULT_PUBLIC_DIR = Path('/work/embed-write/output/public-mv127')
DEFAULT_OUT_DIR = Path('/work/embed-write/output/d202-apache2-teacher-screen-r313')

ALLOWED_LICENSES = frozenset({
    'CC BY 4.0',
    'CC BY-SA 4.0',
    'Public Domain (Project Gutenberg)',
})
PRIVATE_TOKENS = ('discovery', 'test_half', 'mv33', 'private')

SEED = 20261226
BOOT_SEED = 20261227
SECTIONS_PER_STRATUM = 2
MAX_SENTS_PER_SECTION = 15
REPEAT_FRACTION = 0.20
CHUNK = d132.CHUNK  # 10
MAX_TOKENS = d132.MAX_TOKENS  # 4096
TIMEOUT = d132.TIMEOUT  # 300.0
ATTEMPTS = d132.ATTEMPTS  # 3
DRAWS = 2000

READERS = ('qwen3.8-27b-hq', 'ministral-3-14b', 'granite-4.1-30b')
APACHE2_PAIRS = (
    ('qwen3.8-27b-hq', 'ministral-3-14b'),
    ('qwen3.8-27b-hq', 'granite-4.1-30b'),
)
D202_KAPPA_BAR = 0.55
BARS = dict(d159_relabel.BARS)  # {'answered': 0.95, 'twice': 0.95, 'same': 0.9}


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _has_private_token(text: str | None) -> str | None:
    if not text:
        return None
    low = str(text).lower()
    for tok in PRIVATE_TOKENS:
        if tok in low:
            return tok
    return None


def _write_private_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)
    return hashlib.sha256(data).hexdigest()


def _write_private_json(path: Path, payload: dict) -> str:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    return _write_private_bytes(path, raw)


def _append_private_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, sort_keys=True) + '\n').encode('utf-8')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


# --- 1. Strict public-only corpus loading ---------------------------------------------------------

def load_public_corpus(public_dir: Path) -> tuple[dict, list[dict]]:
    """Load and validate an open-license public corpus; refuse non-open licenses or private tokens."""
    public_dir = Path(public_dir)
    bad = _has_private_token(str(public_dir))
    if bad:
        raise _refuse(f'public_dir path contains private token {bad!r}: {public_dir}')
    manifest_path = public_dir / 'manifest.json'
    sections_path = public_dir / 'sections.jsonl'
    if not manifest_path.is_file() or not sections_path.is_file():
        raise _refuse(f'missing manifest.json or sections.jsonl in {public_dir}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    docs = manifest.get('documents')
    if not isinstance(docs, list) or not docs:
        raise _refuse('manifest.json contains no documents list')

    valid_doc_ids: set[str] = set()
    for doc in docs:
        doc_id = str(doc.get('doc_id') or '')
        lic = doc.get('license')
        if lic not in ALLOWED_LICENSES:
            raise _refuse(f'disallowed license {lic!r} on document {doc_id!r}')
        for field in ('doc_id', 'raw_path', 'source', 'url', 'abs_url'):
            tok = _has_private_token(doc.get(field))
            if tok:
                raise _refuse(f'private token {tok!r} in manifest field {field!r} of {doc_id!r}')
        valid_doc_ids.add(doc_id)

    sections: list[dict] = []
    with sections_path.open('r', encoding='utf-8') as handle:
        for line_no, raw in enumerate(handle, 1):
            raw = raw.strip()
            if not raw:
                continue
            sec = json.loads(raw)
            doc_id = str(sec.get('doc') or '')
            if doc_id not in valid_doc_ids:
                raise _refuse(f'section line {line_no} references unverified doc {doc_id!r}')
            for field in ('doc', 'source', 'domain'):
                tok = _has_private_token(sec.get(field))
                if tok:
                    raise _refuse(f'private token {tok!r} in section line {line_no} field {field!r}')
            sections.append(sec)

    if not sections:
        raise _refuse('sections.jsonl contains no sections')
    return manifest, sections


# --- 2. Deterministic stratified sampling & repeat slice ------------------------------------------

def freeze_sample(
    public_dir: Path = DEFAULT_PUBLIC_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    seed: int = SEED,
    sections_per_stratum: int = SECTIONS_PER_STRATUM,
    max_sents_per_section: int = MAX_SENTS_PER_SECTION,
) -> dict:
    """Deterministically sample 2 sections per stratum (up to 15 sents each) plus a 20% repeat slice."""
    manifest, sections = load_public_corpus(public_dir)
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for sec in sections:
        by_stratum[str(sec['domain'])].append(sec)

    rng = np.random.default_rng(seed)
    selected_rows: list[dict] = []
    sections_per_stratum_counts: dict[str, int] = {}

    for stratum in sorted(by_stratum):
        pool = by_stratum[stratum]
        # Prefer sections with at least max_sents_per_section sentences, else >= CHUNK, else any
        for min_len in (max_sents_per_section, CHUNK, 1):
            eligible = [s for s in pool if len(d132._frames(s)) >= min_len]
            if len(eligible) >= sections_per_stratum:
                break
        by_doc: dict[str, list[dict]] = defaultdict(list)
        for sec in eligible:
            by_doc[sec['doc']].append(sec)
        doc_ids = sorted(by_doc)
        order = rng.permutation(len(doc_ids))
        chosen_secs: list[dict] = []
        for idx in order:
            if len(chosen_secs) >= sections_per_stratum:
                break
            doc_secs = sorted(by_doc[doc_ids[int(idx)]], key=lambda s: str(s['section']))
            pick = doc_secs[int(rng.integers(0, len(doc_secs)))]
            chosen_secs.append(pick)
        # Fallback if a stratum has fewer distinct docs than sections_per_stratum
        if len(chosen_secs) < sections_per_stratum:
            chosen_keys = {(s['doc'], s['section']) for s in chosen_secs}
            rem = [s for s in sorted(eligible, key=lambda x: (x['doc'], str(x['section'])))
                   if (s['doc'], s['section']) not in chosen_keys]
            for idx in rng.permutation(len(rem)):
                if len(chosen_secs) >= sections_per_stratum:
                    break
                chosen_secs.append(rem[int(idx)])

        sections_per_stratum_counts[stratum] = len(chosen_secs)
        for sec in chosen_secs:
            n_sents = min(len(d132._frames(sec)), max_sents_per_section)
            selected_rows.append(d132._row(sec, (0, n_sents), sec.get('source', 'public')))

    main_jobs: list[dict] = []
    repeat_jobs: list[dict] = []
    total_unique = 0
    total_repeat = 0
    for row_idx, row in enumerate(selected_rows):
        a0, b0 = row['stretch']
        n = b0 - a0
        total_unique += n
        for start in range(a0, b0, CHUNK):
            end = min(start + CHUNK, b0)
            main_jobs.append({
                'job_key': f'main:r{row_idx:02d}:{start}:{end}',
                'kind': 'main',
                'row': row_idx,
                'doc': row['doc'],
                'section': row['section'],
                'stratum': row['area'],
                'chunk': [start, end],
            })
        rep_n = max(1, int(round(REPEAT_FRACTION * n)))
        rep_start = a0 + int(rng.integers(0, max(1, n - rep_n + 1)))
        rep_end = min(rep_start + rep_n, b0)
        total_repeat += rep_end - rep_start
        repeat_jobs.append({
            'job_key': f'repeat:r{row_idx:02d}:{rep_start}:{rep_end}',
            'kind': 'repeat',
            'row': row_idx,
            'doc': row['doc'],
            'section': row['section'],
            'stratum': row['area'],
            'chunk': [rep_start, rep_end],
        })

    doc_licenses = {d['doc_id']: d['license'] for d in manifest['documents']}
    sample_payload = {
        'decision': 'D-202',
        'wording': 'M',
        'seed': seed,
        'public_dir': str(public_dir),
        'n_sections': len(selected_rows),
        'n_documents': len({r['doc'] for r in selected_rows}),
        'n_strata': len(sections_per_stratum_counts),
        'sections_per_stratum': sections_per_stratum_counts,
        'license_counts_selected': dict(sorted(Counter(doc_licenses[r['doc']] for r in selected_rows).items())),
        'n_unique_sentences': total_unique,
        'n_repeat_sentences': total_repeat,
        'chunk_size': CHUNK,
        'rows': selected_rows,
        'main_jobs': main_jobs,
        'repeat_jobs': repeat_jobs,
    }
    out_dir = Path(out_dir)
    sample_sha = _write_private_json(out_dir / 'sample.json', sample_payload)
    sample_payload['sample_sha256'] = sample_sha

    meta = {k: v for k, v in sample_payload.items() if k != 'rows'}
    _write_private_json(out_dir / 'freeze_meta.json', meta)
    return sample_payload


# --- 3. Exact D-161 wording M prompt & parser -----------------------------------------------------

_ARMS_CACHE: dict | None = None


def _arms_m() -> dict:
    global _ARMS_CACHE
    if _ARMS_CACHE is None:
        _ARMS_CACHE = {'M': d132.build_arms()['M']}
    return _ARMS_CACHE


def build_wording_m_prompt(row: dict, chunk: tuple[int, int]) -> str:
    """Build the exact D-161 wording M role prompt via d132.role_prompt."""
    return d132.role_prompt('M', row, tuple(chunk), _arms_m())


def parse_role_reply(reply: str, n: int) -> list[str | None]:
    """Parse numbered role labels via v3.parse_roles (exact d132 parser); returns role names or None."""
    codes = v3.parse_roles(reply or '', n, d132.ROLES)
    return [None if c is None else d132.NAMES[c] for c in codes]


# --- 4. Resumable local-only reader runner --------------------------------------------------------

def _journal_path(out_dir: Path, reader: str) -> Path:
    return Path(out_dir) / 'run' / f'{reader}.jsonl'


def load_journal(path: Path) -> tuple[dict[str, dict], list[dict]]:
    done: dict[str, dict] = {}
    headers: list[dict] = []
    if not path.is_file():
        return done, headers
    with path.open('r', encoding='utf-8') as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            ev = rec.get('event')
            if ev == 'header':
                headers.append(rec)
            elif ev == 'job':
                done[rec['job_key']] = rec
    return done, headers


def _request_chunk(
    client,
    model: str,
    prompt: str,
    n: int,
    pause: float,
    log: dict,
) -> list[str | None]:
    answer: list[str | None] = [None] * n
    replied = False
    for attempt in range(1, ATTEMPTS + 1):
        log['requests'] += 1
        try:
            resp = client.chat(model, prompt, max_tokens=MAX_TOKENS, timeout=TIMEOUT)
        except d114._TransientError as exc:
            log['error'] = str(exc)
            if pause > 0:
                time.sleep(pause * attempt)
            continue
        replied = True
        log['seconds'] += float(resp.get('seconds') or 0.0)
        log['finish_reason'] = resp.get('finish_reason')
        log['cut'] = bool(log['cut'] or resp.get('cut'))
        log['returned_model'] = resp.get('model')
        answer = parse_role_reply(resp.get('text') or '', n)
        if None not in answer:
            break
        log['parse_errors'] += 1
    if not replied:
        raise _refuse(f'gateway gave no reply for {model} after {ATTEMPTS} attempts')
    return answer


class LocalGatewayClient(d114.LocalClient):
    """Local-only llama-swap client supporting plain D-196 $GQ_MODEL names as well as c0./c2. aliases."""

    def chat(self, alias: str, prompt: str, *, max_tokens: int, timeout: float) -> dict:
        if 'split' in alias.lower() or not LOCAL_MODEL_RE.match(alias):
            raise _refuse(f'invalid local model id {alias!r}')
        body = json.dumps({
            'model': alias,
            'temperature': 0,
            'max_tokens': max_tokens,
            'presence_penalty': 0,
            'messages': [{'role': 'user', 'content': prompt}],
        }).encode('utf-8')
        t0 = time.monotonic()
        _, raw = self._request(self.ep['v1'] + '/chat/completions', body, timeout=timeout)
        elapsed = time.monotonic() - t0
        try:
            data = json.loads(raw)
            choice = data['choices'][0]
            content = choice['message']['content']
            if not isinstance(content, str):
                raise ValueError('content is not str')
        except (ValueError, KeyError, IndexError, TypeError):
            return {
                'text': None,
                'finish_reason': None,
                'cut': False,
                'model': None,
                'seconds': elapsed,
                'prompt_tokens': None,
                'completion_tokens': None,
            }
        text = d114.zrl._THINK.sub('', content).strip()
        if self.key:
            text = text.replace(self.key, '[REDACTED]')
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
        finish_reason = choice.get('finish_reason') if isinstance(choice.get('finish_reason'), str) else None
        return {
            'text': text,
            'finish_reason': finish_reason,
            'cut': finish_reason == 'length',
            'model': data.get('model') if isinstance(data.get('model'), str) else None,
            'seconds': elapsed,
            'prompt_tokens': usage.get('prompt_tokens'),
            'completion_tokens': usage.get('completion_tokens'),
        }


def read_reader(
    out_dir: Path,
    *,
    reader: str,
    model: str,
    client=None,
    lease_id: str | None = None,
    base_url: str | None = None,
    pause: float = 2.0,
) -> dict:
    """Run all frozen main + repeat jobs for one Apache-2.0 reader; resumable JSONL log (0o600)."""
    if reader not in READERS:
        raise _refuse(f'unknown reader {reader!r}; expected one of {READERS}')
    out_dir = Path(out_dir)
    sample_path = out_dir / 'sample.json'
    if not sample_path.is_file():
        raise _refuse(f'missing frozen sample at {sample_path}; run freeze first')
    sample = json.loads(sample_path.read_text(encoding='utf-8'))

    resolved_lease = lease_id or d114._active_lease_id()
    if client is None and not resolved_lease:
        raise _refuse('an active gq lease is required for live reading')
    client = client or LocalGatewayClient(base_url=base_url)

    journal = _journal_path(out_dir, reader)
    if journal.is_file():
        data = journal.read_bytes()
        if data and not data.endswith(b'\n'):
            os.truncate(journal, data.rfind(b'\n') + 1)
    done, _ = load_journal(journal)
    _append_private_jsonl(journal, {
        'event': 'header',
        'reader': reader,
        'model': model,
        'lease_id': resolved_lease,
        'started_at': d114._utc_now(),
    })

    rows = sample['rows']
    jobs = list(sample['main_jobs']) + list(sample['repeat_jobs'])
    wall_t0 = time.monotonic()
    for job in jobs:
        if job['job_key'] in done:
            continue
        row = rows[job['row']]
        log = {
            'requests': 0,
            'parse_errors': 0,
            'seconds': 0.0,
            'error': None,
            'finish_reason': None,
            'cut': False,
            'returned_model': None,
        }

        def _req(chunk_pair: tuple[int, int]) -> list[str | None]:
            prompt = build_wording_m_prompt(row, chunk_pair)
            return _request_chunk(client, model, prompt, chunk_pair[1] - chunk_pair[0], pause, log)

        labels, status = d132._ask(_req, tuple(job['chunk']))
        log['seconds'] = round(log['seconds'], 3)
        rec = {
            **job,
            'event': 'job',
            'reader': reader,
            'model': model,
            'lease_id': resolved_lease,
            'status': status,
            'labels': labels,
            **log,
        }
        done[job['job_key']] = rec
        _append_private_jsonl(journal, rec)

    wall_seconds = round(time.monotonic() - wall_t0, 3)
    statuses = Counter(done[j['job_key']]['status'] for j in jobs)
    return {
        'reader': reader,
        'model': model,
        'lease_id': resolved_lease,
        'jobs_total': len(jobs),
        'jobs_completed': len(done),
        'ok': statuses['ok'],
        'split': statuses['split'],
        'unanswered': statuses['unanswered'],
        'sentences_unanswered': sum(x is None for j in jobs for x in done[j['job_key']]['labels']),
        'wall_seconds': wall_seconds,
    }


# --- 5. Scoring & D-202 decision ------------------------------------------------------------------

def _num(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    return round(float(val), 6)


def _extract_reader_labels(sample: dict, done: dict[str, dict]) -> tuple[dict[tuple[int, int], str | None], list[tuple[tuple[int, int], str | None]]]:
    main_map: dict[tuple[int, int], str | None] = {}
    for job in sample['main_jobs']:
        rec = done.get(job['job_key'])
        a, b = job['chunk']
        labels = rec['labels'] if rec is not None else [None] * (b - a)
        for offset, lbl in enumerate(labels):
            main_map[(job['row'], a + offset)] = lbl

    repeat_list: list[tuple[tuple[int, int], str | None]] = []
    for job in sample['repeat_jobs']:
        rec = done.get(job['job_key'])
        a, b = job['chunk']
        labels = rec['labels'] if rec is not None else [None] * (b - a)
        for offset, lbl in enumerate(labels):
            repeat_list.append(((job['row'], a + offset), lbl))
    return main_map, repeat_list


def _score_single_reader(sample: dict, reader: str, done: dict[str, dict], headers: list[dict]) -> dict:
    main_map, repeat_list = _extract_reader_labels(sample, done)
    n_sentences = len(main_map)
    answered_labels = [lbl for lbl in main_map.values() if lbl is not None]
    answered = len(answered_labels)
    answered_rate = answered / n_sentences if n_sentences else 0.0

    n_repeated = len(repeat_list)
    twice_pairs = [
        (main_map.get(key), rep_lbl)
        for key, rep_lbl in repeat_list
        if main_map.get(key) is not None and rep_lbl is not None
    ]
    twice = len(twice_pairs)
    repeat_answered_rate = twice / n_repeated if n_repeated else 0.0
    same = sum(1 for a, b in twice_pairs if a == b)
    self_repeat_agreement = same / twice if twice else None

    role_counts = Counter(answered_labels)
    counts_full = {name: int(role_counts.get(name, 0)) for name in d132.NAMES}
    other_share = (role_counts.get('other', 0) / answered) if answered else None
    max_role_share = (max(role_counts.values()) / answered) if answered else None

    all_jobs = list(sample['main_jobs']) + list(sample['repeat_jobs'])
    recs = [done[j['job_key']] for j in all_jobs if j['job_key'] in done]
    total_requests = sum(int(r.get('requests', 0)) for r in recs)
    total_parse_errors = sum(int(r.get('parse_errors', 0)) for r in recs)
    total_seconds = sum(float(r.get('seconds', 0.0)) for r in recs)
    total_sent_reads = n_sentences + n_repeated
    unanswered_rate = 1.0 - answered_rate
    parse_error_rate = (total_parse_errors / total_requests) if total_requests else 0.0

    passes = (
        answered_rate >= BARS['answered']
        and repeat_answered_rate >= BARS['twice']
        and (self_repeat_agreement is not None and self_repeat_agreement >= BARS['same'])
    )

    lease_ids = sorted({str(h['lease_id']) for h in headers if h.get('lease_id')})
    models_used = sorted({str(r['model']) for r in recs if r.get('model')})

    return {
        'reader': reader,
        'n_sentences': n_sentences,
        'answered': answered,
        'answered_rate': _num(answered_rate),
        'n_repeated': n_repeated,
        'twice': twice,
        'repeat_answered_rate': _num(repeat_answered_rate),
        'same': same,
        'self_repeat_agreement': _num(self_repeat_agreement),
        'reader_passes_bars': bool(passes),
        'unanswered_rate': _num(unanswered_rate),
        'parse_error_rate': _num(parse_error_rate),
        'total_requests': total_requests,
        'total_parse_errors': total_parse_errors,
        'other_share': _num(other_share),
        'max_role_share': _num(max_role_share),
        'total_seconds': round(total_seconds, 3),
        'seconds_per_sentence': _num(total_seconds / total_sent_reads) if total_sent_reads else None,
        'role_counts': counts_full,
        'lease_ids': lease_ids,
        'models_used': models_used,
    }


def _bootstrap_kappa_ci(
    a_labels: list[str],
    b_labels: list[str],
    doc_ids: list[str],
    *,
    draws: int = DRAWS,
    seed: int = BOOT_SEED,
) -> tuple[list[float | None], int]:
    if not a_labels:
        return [None, None], draws
    unique_docs = sorted(set(doc_ids))
    doc_to_idx = {d: i for i, d in enumerate(unique_docs)}
    item_doc_idx = np.array([doc_to_idx[d] for d in doc_ids], dtype=int)
    n_docs = len(unique_docs)
    a_arr = np.asarray(a_labels, object)
    b_arr = np.asarray(b_labels, object)
    rng = np.random.default_rng(seed)
    vals = np.empty(draws, dtype=float)
    for d in range(draws):
        sampled_docs = rng.integers(0, n_docs, size=n_docs)
        doc_mult = np.bincount(sampled_docs, minlength=n_docs)
        weights = doc_mult[item_doc_idx]
        vals[d] = mi.kappa(a_arr, b_arr, w=weights)
    finite = vals[np.isfinite(vals)]
    dropped = int(draws - len(finite))
    if len(finite) == 0:
        return [None, None], dropped
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return [_num(float(lo)), _num(float(hi))], dropped


def _score_pair(
    sample: dict,
    reader_a: str,
    reader_b: str,
    map_a: dict[tuple[int, int], str | None],
    map_b: dict[tuple[int, int], str | None],
    metrics_a: dict,
    metrics_b: dict,
    *,
    bootstrap_draws: int = DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict:
    rows = sample['rows']
    keys = sorted(set(map_a) & set(map_b))
    a_list: list[str] = []
    b_list: list[str] = []
    docs_list: list[str] = []
    for key in keys:
        la, lb = map_a[key], map_b[key]
        if la is not None and lb is not None:
            a_list.append(la)
            b_list.append(lb)
            docs_list.append(rows[key[0]]['doc'])

    n_both = len(a_list)
    overall_kappa = mi.kappa(a_list, b_list) if n_both else float('nan')
    ci95, dropped = _bootstrap_kappa_ci(a_list, b_list, docs_list, draws=bootstrap_draws, seed=boot_seed)
    raw_agree = (sum(1 for x, y in zip(a_list, b_list) if x == y) / n_both) if n_both else None

    per_role: dict[str, dict] = {}
    for lbl in d132.NAMES:
        a_bin = [x == lbl for x in a_list]
        b_bin = [y == lbl for y in b_list]
        sup_a = sum(a_bin)
        sup_b = sum(b_bin)
        both = sum(1 for x, y in zip(a_bin, b_bin) if x and y)
        f1 = (2 * both / (sup_a + sup_b)) if (sup_a + sup_b) > 0 else None
        rk = mi.kappa(a_bin, b_bin) if n_both else float('nan')
        per_role[lbl] = {
            'kappa': _num(rk),
            'f1': _num(f1),
            'support_a': int(sup_a),
            'support_b': int(sup_b),
            'both': int(both),
        }

    clears = (
        math.isfinite(overall_kappa)
        and overall_kappa >= D202_KAPPA_BAR
        and bool(metrics_a['reader_passes_bars'])
        and bool(metrics_b['reader_passes_bars'])
    )

    return {
        'pair': [reader_a, reader_b],
        'n_both_answered': n_both,
        'n_documents': len(set(docs_list)),
        'role_kappa': _num(overall_kappa),
        'ci95': ci95,
        'bootstrap_draws': bootstrap_draws,
        'draws_without_kappa': dropped,
        'raw_agreement': _num(raw_agree),
        'per_role': per_role,
        'clears_d202_bar': bool(clears),
    }


def score_screen(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    bootstrap_draws: int = DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict:
    """Score all three readers and both Apache-2.0 pairs; emit D-202 recommendation and 0o600 summary.json."""
    out_dir = Path(out_dir)
    sample_path = out_dir / 'sample.json'
    if not sample_path.is_file():
        raise _refuse(f'missing frozen sample at {sample_path}')
    sample = json.loads(sample_path.read_text(encoding='utf-8'))

    reader_metrics: dict[str, dict] = {}
    reader_maps: dict[str, dict[tuple[int, int], str | None]] = {}
    for reader in READERS:
        done, headers = load_journal(_journal_path(out_dir, reader))
        if not done:
            raise _refuse(f'missing journal records for reader {reader!r}')
        reader_metrics[reader] = _score_single_reader(sample, reader, done, headers)
        reader_maps[reader], _ = _extract_reader_labels(sample, done)

    pairs_out: dict[str, dict] = {}
    for idx, (ra, rb) in enumerate(APACHE2_PAIRS):
        pair_key = f'{ra}__vs__{rb}'
        pairs_out[pair_key] = _score_pair(
            sample,
            ra,
            rb,
            reader_maps[ra],
            reader_maps[rb],
            reader_metrics[ra],
            reader_metrics[rb],
            bootstrap_draws=bootstrap_draws,
            boot_seed=boot_seed + idx,
        )

    passing = [p for p in pairs_out.values() if p['clears_d202_bar']]
    if passing:
        best = max(passing, key=lambda p: p['role_kappa'] if p['role_kappa'] is not None else -1.0)
        recommendation = {
            'status': 'apache2_pass',
            'pair': list(best['pair']),
            'license': 'apache-2.0',
            'role_kappa': best['role_kappa'],
            'rationale': (
                f"{best['pair'][0]} + {best['pair'][1]} cleared D-202 bar "
                f"(role_kappa={best['role_kappa']} >= {D202_KAPPA_BAR}, both readers passed validity/repeat bars)."
            ),
        }
    else:
        recommendation = {
            'status': 'gemma_fallback',
            'pair': ['gemma-26b', 'qwen3.8-27b-hq'],
            'license': 'other / gemma',
            'role_kappa': None,
            'rationale': (
                'Neither single-3090 Apache-2.0 pair cleared D-202 bar '
                f'(role_kappa >= {D202_KAPPA_BAR} and valid answered/twice/same bars); '
                'fall back to gemma-26b + qwen3.8-27b-hq with bundled Gemma NOTICE & Terms of Use (D-201).'
            ),
        }

    summary = {
        'decision': 'D-202',
        'wording': 'M (D-161)',
        'basis': 'LLM-built / public-OOD provisional (expert_count = 0, $0.00 USD, zero private data)',
        'bars': {
            'role_kappa': D202_KAPPA_BAR,
            **BARS,
        },
        'sample': {
            'seed': sample['seed'],
            'n_sections': sample['n_sections'],
            'n_documents': sample['n_documents'],
            'n_strata': sample['n_strata'],
            'sections_per_stratum': sample['sections_per_stratum'],
            'license_counts_selected': sample['license_counts_selected'],
            'n_unique_sentences': sample['n_unique_sentences'],
            'n_repeat_sentences': sample['n_repeat_sentences'],
        },
        'readers': reader_metrics,
        'pairs': pairs_out,
        'recommendation': recommendation,
    }
    summary_sha = _write_private_json(out_dir / 'summary.json', summary)
    summary['summary_sha256'] = summary_sha
    return summary


# --- CLI ------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='D-202 Apache-2.0 single-3090 teacher screen')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_freeze = sub.add_parser('freeze', aliases=['sample'], help='Freeze deterministic stratified public sample')
    p_freeze.add_argument('--public-dir', type=Path, default=DEFAULT_PUBLIC_DIR)
    p_freeze.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_freeze.add_argument('--seed', type=int, default=SEED)

    p_read = sub.add_parser('read', help='Run one Apache-2.0 reader over the frozen sample')
    p_read.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_read.add_argument('--reader', required=True, choices=READERS)
    p_read.add_argument('--model', required=True)
    p_read.add_argument('--base-url', default=None)
    p_read.add_argument('--pause', type=float, default=2.0)

    p_score = sub.add_parser('score', help='Score readers and emit D-202 recommendation')
    p_score.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_score.add_argument('--draws', type=int, default=DRAWS)

    args = parser.parse_args(argv)
    if args.cmd in ('freeze', 'sample'):
        res = freeze_sample(args.public_dir, args.out, seed=args.seed)
        print(json.dumps({k: v for k, v in res.items() if k not in ('rows', 'main_jobs', 'repeat_jobs')}, indent=2))
    elif args.cmd == 'read':
        res = read_reader(args.out, reader=args.reader, model=args.model, base_url=args.base_url, pause=args.pause)
        print(json.dumps(res, indent=2))
    elif args.cmd == 'score':
        res = score_screen(args.out, bootstrap_draws=args.draws)
        print(json.dumps({
            'summary_sha256': res['summary_sha256'],
            'recommendation': res['recommendation'],
            'pairs': {k: {'role_kappa': v['role_kappa'], 'ci95': v['ci95'], 'clears_d202_bar': v['clears_d202_bar']}
                      for k, v in res['pairs'].items()},
        }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
