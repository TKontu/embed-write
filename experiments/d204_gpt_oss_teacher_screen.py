"""D-204: Dual-GPU Apache-2.0 teacher screen (gpt-oss-120b) head-to-head against A814 (R313/A818).

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d204_gpt_oss_teacher_screen freeze \\
        --d201-dir /work/embed-write/output/d201-public-labels-r313 \\
        --out /work/embed-write/output/d204-gpt-oss-screen-r313
    python -m experiments.d204_gpt_oss_teacher_screen read \\
        --out /work/embed-write/output/d204-gpt-oss-screen-r313 --model "$GQ_MODEL"
    python -m experiments.d204_gpt_oss_teacher_screen score \\
        --d201-dir /work/embed-write/output/d201-public-labels-r313 \\
        --out /work/embed-write/output/d204-gpt-oss-screen-r313

Strict public-only isolation (D-201 item 1 / D-204 / I9):
- Reads ONLY from ``d201-public-labels-r313/sample.json``, ``run/gemma26b.jsonl``, and
  ``run/qwen27b.jsonl`` after verifying open licenses, zero OOD-eval overlap, and zero private tokens.
- Reuses the frozen D-161 wording M role prompt (``d132.build_arms()['M']``, ``d132.role_prompt``),
  ``v3.parse_roles``, ``v3.build_mark_prompt``, ``v3.parse_marks``, ``d135.OWN_CONCLUSION`` /
  ``d159_relabel.BARS``, and ``moves_inventory.kappa`` verbatim.
- Calls only the local-only OpenAI-compatible gateway (``d114.LocalClient``, $0.00 USD, zero cloud).
- Writes ``screen_sample.json``, ``run/gpt_oss_120b.jsonl``, and ``summary.json`` with mode ``0o600``;
  ``summary.json`` contains counts and metrics only (zero raw prose).
- Basis: LLM-built / public-only provisional (``expert_count = 0``).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import d159_relabel
from experiments import moves_inventory as mi

LOCAL_MODEL_RE = re.compile(r'^(?:c[02]\.)?[A-Za-z0-9][A-Za-z0-9._-]*$')

DEFAULT_D201_DIR = Path('/work/embed-write/output/d201-public-labels-r313')
DEFAULT_OUT_DIR = Path('/work/embed-write/output/d204-gpt-oss-screen-r313')

ALLOWED_LICENSES = frozenset({
    'CC BY 4.0',
    'CC BY-SA 4.0',
    'Public Domain (Project Gutenberg)',
})
PRIVATE_TOKENS = ('discovery', 'test_half', 'mv33', 'private')

SEED = 20261226
BOOT_SEED = 20261227
DRAWS = 2000

CHUNK = d132.CHUNK  # 10
MAX_TOKENS = d132.MAX_TOKENS  # 4096
TIMEOUT = 600.0  # Allow cold-load time for 120B dual-GPU model
ATTEMPTS = d132.ATTEMPTS  # 3

BARS = dict(d159_relabel.BARS)  # {'answered': 0.95, 'twice': 0.95, 'same': 0.90}
MARK_PARSE_BAR = 0.95
D204_KAPPA_BAR = 0.55
D204_BASELINE_DELTA_TOL = 0.02
SCHEDULE_SAFETY_FACTOR = 1.15
DEADLINE_UTC = '2026-12-28T18:00:00Z'
END_OF_TARGET_DAY_UTC = '2026-12-29T00:00:00Z'

READER_GPT_OSS = 'gpt-oss-120b'
READER_QWEN = 'qwen3.8-27b-hq'
READER_GEMMA = 'gemma-26b'
ALL_MARKS = tuple(d132.SEVEN_MARKS) + (d135.CANDIDATE,)

FULL_SET_DEFAULT_ROLE_JOBS = 682
FULL_SET_DEFAULT_MARK_JOBS = 5456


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


def _num(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    return round(float(val), 6)


# --- 1. Frozen D-161 role & mark prompts/parsers -------------------------------------------------

_ARMS_CACHE: dict | None = None
_MARK_DEFS_CACHE: dict[str, dict] | None = None


def _arms_m() -> dict:
    global _ARMS_CACHE
    if _ARMS_CACHE is None:
        _ARMS_CACHE = {'M': d132.build_arms()['M']}
    return _ARMS_CACHE


def _mark_defs() -> dict[str, dict]:
    global _MARK_DEFS_CACHE
    if _MARK_DEFS_CACHE is None:
        scheme = v3.build_v3_scheme()
        defs = {m['name']: m for m in scheme['marks'] if m['name'] in d132.SEVEN_MARKS}
        defs[d135.CANDIDATE] = d159_relabel.mark_texts()[d135.CANDIDATE]
        _MARK_DEFS_CACHE = defs
    return _MARK_DEFS_CACHE


def build_wording_m_prompt(row: dict, chunk: tuple[int, int]) -> str:
    """Build the exact D-161 wording M role prompt via d132.role_prompt."""
    return d132.role_prompt('M', row, tuple(chunk), _arms_m())


def parse_role_reply(reply: str, n: int) -> list[str | None]:
    """Parse numbered role labels via v3.parse_roles (exact d132 parser); returns role names or None."""
    codes = v3.parse_roles(reply or '', n, d132.ROLES)
    return [None if c is None else d132.NAMES[c] for c in codes]


def build_mark_prompt(row: dict, chunk: tuple[int, int], mark_name: str) -> str:
    """Build the exact frozen D-112 v3 / D-159 mark prompt via v3.build_mark_prompt."""
    defs = _mark_defs()
    if mark_name not in defs:
        raise _refuse(f'unknown mark {mark_name!r}; expected one of {sorted(defs)}')
    return v3.build_mark_prompt(row, tuple(chunk), defs[mark_name])


def parse_mark_reply(reply: str, n: int) -> list[str | None]:
    """Parse numbered mark answers via v3.parse_marks ('yes'|'no'|'unsure'|None)."""
    return v3.parse_marks(reply or '', n)


# --- 2. Strict public-only input validation & screen freeze --------------------------------------

def validate_d201_dir(d201_dir: Path) -> tuple[dict, dict | None]:
    """Load and validate d201-public-labels-r313 sample.json (+ freeze_meta.json if present)."""
    d201_dir = Path(d201_dir)
    bad = _has_private_token(str(d201_dir))
    if bad:
        raise _refuse(f'd201_dir path contains private token {bad!r}: {d201_dir}')
    sample_path = d201_dir / 'sample.json'
    if not sample_path.is_file():
        raise _refuse(f'missing sample.json at {sample_path}')

    meta: dict | None = None
    meta_path = d201_dir / 'freeze_meta.json'
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('private_data_used') is not False:
            raise _refuse(f'freeze_meta.json private_data_used is not False: {meta.get("private_data_used")!r}')
        if int(meta.get('ood_eval_doc_overlap', -1)) != 0:
            raise _refuse(f'freeze_meta.json ood_eval_doc_overlap != 0: {meta.get("ood_eval_doc_overlap")!r}')

    sample = json.loads(sample_path.read_text(encoding='utf-8'))
    if int(sample.get('ood_eval_doc_overlap', -1)) != 0:
        raise _refuse(f'sample.json ood_eval_doc_overlap != 0: {sample.get("ood_eval_doc_overlap")!r}')
    if int(sample.get('expert_count', -1)) != 0:
        raise _refuse(f'sample.json expert_count != 0: {sample.get("expert_count")!r}')

    rows = sample.get('rows')
    jobs = sample.get('jobs')
    repeat_chunks = sample.get('repeat_chunks')
    if not isinstance(rows, list) or not rows:
        raise _refuse('sample.json contains no rows')
    if not isinstance(jobs, list) or not jobs:
        raise _refuse('sample.json contains no jobs')
    if not isinstance(repeat_chunks, list) or not repeat_chunks:
        raise _refuse('sample.json contains no repeat_chunks')

    for idx, row in enumerate(rows):
        lic = row.get('license')
        if lic not in ALLOWED_LICENSES:
            raise _refuse(f'disallowed license {lic!r} on row {idx} ({row.get("doc")!r})')
        for field in ('doc', 'source', 'domain', 'area', 'super_domain', 'section'):
            tok = _has_private_token(row.get(field))
            if tok:
                raise _refuse(f'private token {tok!r} in row {idx} field {field!r}')

    for idx, job in enumerate(jobs):
        for field in ('doc', 'section', 'job_key'):
            tok = _has_private_token(job.get(field))
            if tok:
                raise _refuse(f'private token {tok!r} in job {idx} field {field!r}')

    return sample, meta


def freeze_screen_sample(
    d201_dir: Path = DEFAULT_D201_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    seed: int = SEED,
) -> dict:
    """Deterministically freeze the 56-job D-204 screen slice from A814's frozen sample.json."""
    out_dir = Path(out_dir)
    bad_out = _has_private_token(str(out_dir))
    if bad_out:
        raise _refuse(f'out_dir path contains private token {bad_out!r}: {out_dir}')

    sample, meta = validate_d201_dir(d201_dir)
    rows = sample['rows']
    jobs = sample['jobs']
    repeat_chunks = sample['repeat_chunks']

    # Map docs by stratum and main role jobs by doc
    docs_by_stratum: dict[str, set[str]] = defaultdict(set)
    doc_license: dict[str, str] = {}
    doc_stratum: dict[str, str] = {}
    for row in rows:
        doc = str(row['doc'])
        strat = str(row['domain'])
        docs_by_stratum[strat].add(doc)
        doc_license[doc] = str(row['license'])
        doc_stratum[doc] = strat

    job_order = {j['job_key']: idx for idx, j in enumerate(jobs)}
    main_role_by_doc: dict[str, list[dict]] = defaultdict(list)
    main_role_by_key: dict[tuple[int, int, int], dict] = {}
    main_marks_by_chunk: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    repeat_role_jobs: list[dict] = []

    for job in jobs:
        r_idx = int(job['row_idx'])
        c0, c1 = int(job['chunk'][0]), int(job['chunk'][1])
        stage = job['stage']
        task = job['task']
        if stage == 'main' and task == 'role':
            main_role_by_doc[str(job['doc'])].append(job)
            main_role_by_key[(r_idx, c0, c1)] = job
        elif stage == 'repeat' and task == 'role':
            repeat_role_jobs.append(job)
        elif stage == 'main' and str(task).startswith('mark:'):
            main_marks_by_chunk[(r_idx, c0, c1)].append(job)

    if len(repeat_chunks) != 8 or len(repeat_role_jobs) != 8:
        raise _refuse(
            f'expected 8 repeat_chunks and 8 repeat role jobs, got {len(repeat_chunks)} and {len(repeat_role_jobs)}'
        )

    # 1. Stratified 16-document selection: 8 repeat-chunk docs (1 per stratum) + 1 extra doc per stratum
    rng = np.random.default_rng(seed)
    repeat_doc_by_stratum: dict[str, str] = {}
    repeat_main_job_by_doc: dict[str, dict] = {}
    for rc in repeat_chunks:
        strat = str(rc['stratum'])
        doc = str(rc['doc'])
        key = (int(rc['row_idx']), int(rc['chunk'][0]), int(rc['chunk'][1]))
        if key not in main_role_by_key:
            raise _refuse(f'repeat_chunk {rc!r} has no matching main role job')
        repeat_doc_by_stratum[strat] = doc
        repeat_main_job_by_doc[doc] = main_role_by_key[key]

    selected_docs: list[str] = []
    docs_per_stratum_counts: dict[str, int] = {}
    for strat in sorted(docs_by_stratum):
        if strat not in repeat_doc_by_stratum:
            raise _refuse(f'stratum {strat!r} missing from repeat_chunks')
        rep_doc = repeat_doc_by_stratum[strat]
        pool = sorted(
            d for d in docs_by_stratum[strat]
            if d != rep_doc and len(main_role_by_doc[d]) >= 2
        )
        if not pool:
            raise _refuse(f'stratum {strat!r} has no additional document with >= 2 role chunks')
        extra_doc = pool[int(rng.integers(0, len(pool)))]
        selected_docs.extend([rep_doc, extra_doc])
        docs_per_stratum_counts[strat] = 2

    # 2. Select 32 main role jobs (2 per doc; always include the 8 main chunks matching repeat_chunks)
    selected_main_role_jobs: list[dict] = []
    for doc in selected_docs:
        doc_jobs = sorted(main_role_by_doc[doc], key=lambda j: job_order[j['job_key']])
        if len(doc_jobs) < 2:
            raise _refuse(f'document {doc!r} has fewer than 2 main role jobs')
        if doc in repeat_main_job_by_doc:
            first = repeat_main_job_by_doc[doc]
            others = [j for j in doc_jobs if j['job_key'] != first['job_key']]
            full_others = [j for j in others if (j['chunk'][1] - j['chunk'][0]) == CHUNK]
            cand = full_others if full_others else others
            second = cand[int(rng.integers(0, len(cand)))]
            selected_main_role_jobs.extend([first, second])
        else:
            full_jobs = [j for j in doc_jobs if (j['chunk'][1] - j['chunk'][0]) == CHUNK]
            cand = full_jobs if len(full_jobs) >= 2 else doc_jobs
            idxs = sorted(int(i) for i in rng.choice(len(cand), size=2, replace=False))
            selected_main_role_jobs.extend([cand[idxs[0]], cand[idxs[1]]])

    selected_main_role_jobs.sort(key=lambda j: job_order[j['job_key']])
    repeat_role_jobs.sort(key=lambda j: job_order[j['job_key']])

    # 3. Select 16 main mark:* jobs (2 chunks: 1 arXiv + 1 Gutenberg across all 8 trained marks)
    arxiv_chunks = [
        j for j in selected_main_role_jobs
        if doc_stratum[j['doc']].startswith('arxiv_') and (j['chunk'][1] - j['chunk'][0]) == CHUNK
        and len(main_marks_by_chunk[(int(j['row_idx']), int(j['chunk'][0]), int(j['chunk'][1]))]) == len(ALL_MARKS)
    ]
    gutenberg_chunks = [
        j for j in selected_main_role_jobs
        if doc_stratum[j['doc']].startswith('gutenberg_') and (j['chunk'][1] - j['chunk'][0]) == CHUNK
        and len(main_marks_by_chunk[(int(j['row_idx']), int(j['chunk'][0]), int(j['chunk'][1]))]) == len(ALL_MARKS)
    ]
    if not arxiv_chunks or not gutenberg_chunks:
        raise _refuse('could not find both an arXiv and a Gutenberg 10-sentence chunk with all 8 marks')

    mark_chunk_arxiv = arxiv_chunks[int(rng.integers(0, len(arxiv_chunks)))]
    mark_chunk_gutenberg = gutenberg_chunks[int(rng.integers(0, len(gutenberg_chunks)))]
    mark_probe_chunks = [mark_chunk_arxiv, mark_chunk_gutenberg]

    selected_mark_jobs: list[dict] = []
    for base_job in mark_probe_chunks:
        ckey = (int(base_job['row_idx']), int(base_job['chunk'][0]), int(base_job['chunk'][1]))
        mjobs = sorted(main_marks_by_chunk[ckey], key=lambda j: job_order[j['job_key']])
        selected_mark_jobs.extend(mjobs)

    all_screen_jobs = selected_main_role_jobs + repeat_role_jobs + selected_mark_jobs
    if len(selected_main_role_jobs) != 32 or len(repeat_role_jobs) != 8 or len(selected_mark_jobs) != 16:
        raise _refuse(
            f'unexpected job counts: main_role={len(selected_main_role_jobs)}, '
            f'repeat_role={len(repeat_role_jobs)}, mark={len(selected_mark_jobs)}'
        )

    referenced_row_idxs = sorted({int(j['row_idx']) for j in all_screen_jobs})
    rows_by_idx = {str(i): rows[i] for i in referenced_row_idxs}

    n_unique_role_sents = sum(int(j['chunk'][1]) - int(j['chunk'][0]) for j in selected_main_role_jobs)
    n_repeat_role_sents = sum(int(j['chunk'][1]) - int(j['chunk'][0]) for j in repeat_role_jobs)
    n_mark_sent_decisions = sum(int(j['chunk'][1]) - int(j['chunk'][0]) for j in selected_mark_jobs)

    full_role_jobs = sum(1 for j in jobs if j['task'] == 'role')
    full_mark_jobs = sum(1 for j in jobs if str(j['task']).startswith('mark:'))

    payload = {
        'schema_version': 'd204-gpt-oss-screen-v1',
        'decision': 'D-204',
        'wording': 'M (D-161) + 8 trained marks (7 passing + states_own_conclusion)',
        'basis': 'LLM-built / public-only provisional',
        'expert_count': 0,
        'cloud_spend_usd': 0.0,
        'private_data_used': False,
        'ood_eval_doc_overlap': 0,
        'seed': seed,
        'd201_dir': str(d201_dir),
        'd201_sample_sha256': meta.get('sample_sha256') if meta else None,
        'n_documents': len(selected_docs),
        'n_strata': len(docs_per_stratum_counts),
        'docs_per_stratum': docs_per_stratum_counts,
        'selected_docs': selected_docs,
        'license_counts_selected': dict(sorted(Counter(doc_license[d] for d in selected_docs).items())),
        'n_main_role_jobs': len(selected_main_role_jobs),
        'n_repeat_role_jobs': len(repeat_role_jobs),
        'n_mark_jobs': len(selected_mark_jobs),
        'n_total_jobs': len(all_screen_jobs),
        'n_unique_role_sentences': n_unique_role_sents,
        'n_repeat_role_sentences': n_repeat_role_sents,
        'n_mark_sentence_decisions': n_mark_sent_decisions,
        'full_set_counts': {
            'role_jobs': full_role_jobs,
            'mark_jobs': full_mark_jobs,
            'total_jobs': len(jobs),
        },
        'mark_probe_chunks': [
            {
                'doc': j['doc'],
                'stratum': doc_stratum[j['doc']],
                'row_idx': j['row_idx'],
                'section': j['section'],
                'chunk': j['chunk'],
            }
            for j in mark_probe_chunks
        ],
        'rows_by_idx': rows_by_idx,
        'main_role_jobs': selected_main_role_jobs,
        'repeat_role_jobs': repeat_role_jobs,
        'mark_jobs': selected_mark_jobs,
        'jobs': all_screen_jobs,
    }

    screen_sha = _write_private_json(out_dir / 'screen_sample.json', payload)
    payload['screen_sample_sha256'] = screen_sha
    return payload


# --- 3. Local-only gateway client & resumable runner ---------------------------------------------

class LocalGatewayClient(d114.LocalClient):
    """Local-only llama-swap client supporting plain D-196 $GQ_MODEL ids and reasoning_content responses."""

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
            msg = choice.get('message') or {}
            content = msg.get('content')
            finish_reason = choice.get('finish_reason') if isinstance(choice.get('finish_reason'), str) else None
            usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
            returned_model = data.get('model') if isinstance(data.get('model'), str) else None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return {
                'text': None,
                'finish_reason': None,
                'cut': False,
                'model': None,
                'seconds': elapsed,
                'prompt_tokens': None,
                'completion_tokens': None,
            }

        if isinstance(content, str):
            text = d114.zrl._THINK.sub('', content).strip()
            if self.key:
                text = text.replace(self.key, '[REDACTED]')
        else:
            text = None

        return {
            'text': text,
            'finish_reason': finish_reason,
            'cut': finish_reason == 'length',
            'model': returned_model,
            'seconds': elapsed,
            'prompt_tokens': usage.get('prompt_tokens'),
            'completion_tokens': usage.get('completion_tokens'),
        }


def _journal_path(out_dir: Path) -> Path:
    return Path(out_dir) / 'run' / 'gpt_oss_120b.jsonl'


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
    parser,
    pause: float,
    log: dict,
    *,
    timeout: float = TIMEOUT,
) -> list[str | None]:
    answer: list[str | None] = [None] * n
    replied = False
    for attempt in range(1, ATTEMPTS + 1):
        log['requests'] += 1
        try:
            resp = client.chat(model, prompt, max_tokens=MAX_TOKENS, timeout=timeout)
        except d114._TransientError as exc:
            log['error'] = str(exc)
            print(f'[d204] transient error attempt {attempt}/{ATTEMPTS}: {exc}', file=sys.stderr, flush=True)
            if pause > 0:
                time.sleep(pause * attempt)
            continue
        replied = True
        log['seconds'] += float(resp.get('seconds') or 0.0)
        log['finish_reason'] = resp.get('finish_reason')
        log['cut'] = bool(log['cut'] or resp.get('cut'))
        log['returned_model'] = resp.get('model')
        if resp.get('prompt_tokens') is not None:
            log['prompt_tokens'] = int(resp['prompt_tokens'])
        if resp.get('completion_tokens') is not None:
            log['completion_tokens'] = int(resp['completion_tokens'])
        answer = parser(resp.get('text') or '', n)
        if None not in answer:
            break
        log['parse_errors'] += 1
    if not replied:
        raise _refuse(f'gateway gave no reply for {model} after {ATTEMPTS} attempts (last error: {log["error"]})')
    return answer


def read_gpt_oss(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    model: str,
    client=None,
    lease_id: str | None = None,
    base_url: str | None = None,
    pause: float = 2.0,
    timeout: float = TIMEOUT,
) -> dict:
    """Run all 56 frozen D-204 screen jobs on gpt-oss-120b; resumable JSONL log (0o600)."""
    out_dir = Path(out_dir)
    screen_path = out_dir / 'screen_sample.json'
    if not screen_path.is_file():
        raise _refuse(f'missing frozen screen sample at {screen_path}; run freeze first')
    screen_raw = screen_path.read_bytes()
    screen_sha = hashlib.sha256(screen_raw).hexdigest()
    screen = json.loads(screen_raw.decode('utf-8'))

    resolved_lease = lease_id or d114._active_lease_id()
    if client is None and not resolved_lease:
        raise _refuse('an active gq lease is required for live reading')
    client = client or LocalGatewayClient(base_url=base_url)

    journal = _journal_path(out_dir)
    if journal.is_file():
        data = journal.read_bytes()
        if data and not data.endswith(b'\n'):
            os.truncate(journal, data.rfind(b'\n') + 1)
    done, _ = load_journal(journal)
    _append_private_jsonl(journal, {
        'event': 'header',
        'reader': READER_GPT_OSS,
        'model': model,
        'lease_id': resolved_lease,
        'screen_sample_sha256': screen_sha,
        'started_at': d114._utc_now(),
    })

    rows_by_idx = screen['rows_by_idx']
    jobs = list(screen['jobs'])
    wall_t0 = time.monotonic()

    for job in jobs:
        if job['job_key'] in done:
            continue
        row = rows_by_idx[str(job['row_idx'])]
        task = str(job['task'])
        log = {
            'requests': 0,
            'parse_errors': 0,
            'seconds': 0.0,
            'error': None,
            'finish_reason': None,
            'cut': False,
            'returned_model': None,
            'prompt_tokens': None,
            'completion_tokens': None,
        }

        if task == 'role':
            def _req(chunk_pair: tuple[int, int]) -> list[str | None]:
                prompt = build_wording_m_prompt(row, chunk_pair)
                return _request_chunk(
                    client, model, prompt, chunk_pair[1] - chunk_pair[0], parse_role_reply, pause, log, timeout=timeout
                )
        elif task.startswith('mark:'):
            mark_name = task.split(':', 1)[1]

            def _req(chunk_pair: tuple[int, int], _m: str = mark_name) -> list[str | None]:
                prompt = build_mark_prompt(row, chunk_pair, _m)
                return _request_chunk(
                    client, model, prompt, chunk_pair[1] - chunk_pair[0], parse_mark_reply, pause, log, timeout=timeout
                )
        else:
            raise _refuse(f'unsupported task {task!r} in job {job["job_key"]!r}')

        labels, status = d132._ask(_req, tuple(job['chunk']))
        log['seconds'] = round(log['seconds'], 4)
        rec = {
            **job,
            'event': 'job',
            'reader': READER_GPT_OSS,
            'model': model,
            'lease_id': resolved_lease,
            'status': status,
            'attempts': log['requests'],
            'labels': labels,
            **log,
        }
        done[job['job_key']] = rec
        _append_private_jsonl(journal, rec)
        print(
            f'[d204] {len(done)}/{len(jobs)} {job["job_key"]} {status} {log["seconds"]:.1f}s '
            f'(req={log["requests"]} err={log["parse_errors"]} fin={log["finish_reason"]})',
            file=sys.stderr,
            flush=True,
        )

    wall_seconds = round(time.monotonic() - wall_t0, 3)
    statuses = Counter(done[j['job_key']]['status'] for j in jobs)
    role_secs = round(sum(float(done[j['job_key']]['seconds']) for j in jobs if j['task'] == 'role'), 3)
    mark_secs = round(sum(float(done[j['job_key']]['seconds']) for j in jobs if str(j['task']).startswith('mark:')), 3)
    return {
        'reader': READER_GPT_OSS,
        'model': model,
        'lease_id': resolved_lease,
        'jobs_total': len(jobs),
        'jobs_completed': len(done),
        'ok': statuses['ok'],
        'split': statuses['split'],
        'unanswered': statuses['unanswered'],
        'sentences_unanswered': sum(x is None for j in jobs for x in done[j['job_key']]['labels']),
        'role_seconds': role_secs,
        'mark_seconds': mark_secs,
        'wall_seconds': wall_seconds,
    }


# --- 4. Head-to-head scoring, schedule projection & D-204 recommendation -------------------------

def _extract_role_maps(
    screen: dict,
    done: dict[str, dict],
) -> tuple[dict[tuple[int, int], str | None], list[tuple[tuple[int, int], str | None]]]:
    main_map: dict[tuple[int, int], str | None] = {}
    for job in screen['main_role_jobs']:
        rec = done[job['job_key']]
        a, b = int(job['chunk'][0]), int(job['chunk'][1])
        labels = rec['labels']
        for offset, lbl in enumerate(labels):
            main_map[(int(job['row_idx']), a + offset)] = lbl

    repeat_list: list[tuple[tuple[int, int], str | None]] = []
    for job in screen['repeat_role_jobs']:
        rec = done[job['job_key']]
        a, b = int(job['chunk'][0]), int(job['chunk'][1])
        labels = rec['labels']
        for offset, lbl in enumerate(labels):
            repeat_list.append(((int(job['row_idx']), a + offset), lbl))
    return main_map, repeat_list


def _score_single_reader(
    screen: dict,
    reader: str,
    done: dict[str, dict],
    headers: list[dict],
) -> dict:
    main_map, repeat_list = _extract_role_maps(screen, done)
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

    role_jobs = list(screen['main_role_jobs']) + list(screen['repeat_role_jobs'])
    mark_jobs = list(screen['mark_jobs'])
    all_jobs = role_jobs + mark_jobs

    role_recs = [done[j['job_key']] for j in role_jobs]
    mark_recs = [done[j['job_key']] for j in mark_jobs]
    all_recs = role_recs + mark_recs

    role_secs = [float(r.get('seconds', 0.0)) for r in role_recs]
    mark_secs = [float(r.get('seconds', 0.0)) for r in mark_recs]
    total_seconds = sum(role_secs) + sum(mark_secs)

    total_requests = sum(int(r.get('requests', r.get('attempts', 1))) for r in all_recs)
    total_parse_errors = sum(
        int(r['parse_errors']) if 'parse_errors' in r else max(0, int(r.get('attempts', 1)) - 1)
        for r in all_recs
    )
    parse_error_rate = (total_parse_errors / total_requests) if total_requests else 0.0

    mark_total_sents = sum(len(r['labels']) for r in mark_recs)
    mark_answered_sents = sum(1 for r in mark_recs for x in r['labels'] if x is not None)
    mark_parse_rate = (mark_answered_sents / mark_total_sents) if mark_total_sents else 0.0
    mark_ok_jobs = sum(1 for r in mark_recs if r.get('status') == 'ok')

    total_role_sent_reads = n_sentences + n_repeated
    total_all_sent_reads = total_role_sent_reads + mark_total_sents

    passes_role_bars = (
        answered_rate >= BARS['answered']
        and repeat_answered_rate >= BARS['twice']
        and (self_repeat_agreement is not None and self_repeat_agreement >= BARS['same'])
    )
    passes_all_bars = bool(passes_role_bars and mark_parse_rate >= MARK_PARSE_BAR)

    lease_ids = sorted({str(h['lease_id']) for h in headers if h.get('lease_id')})
    models_used = sorted({str(r['model']) for r in all_recs if r.get('model')})
    status_counts = dict(sorted(Counter(str(r.get('status')) for r in all_recs).items()))

    return {
        'reader': reader,
        'n_role_sentences': n_sentences,
        'answered': answered,
        'answered_rate': _num(answered_rate),
        'n_repeated': n_repeated,
        'twice': twice,
        'repeat_answered_rate': _num(repeat_answered_rate),
        'same': same,
        'self_repeat_agreement': _num(self_repeat_agreement),
        'mark_total_sentences': mark_total_sents,
        'mark_answered_sentences': mark_answered_sents,
        'mark_parse_rate': _num(mark_parse_rate),
        'mark_ok_jobs': mark_ok_jobs,
        'mark_total_jobs': len(mark_recs),
        'passes_role_bars': bool(passes_role_bars),
        'passes_all_bars': bool(passes_all_bars),
        'parse_error_rate': _num(parse_error_rate),
        'total_requests': total_requests,
        'total_parse_errors': total_parse_errors,
        'status_counts': status_counts,
        'other_share': _num(other_share),
        'max_role_share': _num(max_role_share),
        'role_counts': counts_full,
        'mean_s_per_role_job': _num(statistics.fmean(role_secs)) if role_secs else None,
        'median_s_per_role_job': _num(statistics.median(role_secs)) if role_secs else None,
        'mean_s_per_mark_job': _num(statistics.fmean(mark_secs)) if mark_secs else None,
        'median_s_per_mark_job': _num(statistics.median(mark_secs)) if mark_secs else None,
        's_per_role_sent': _num(sum(role_secs) / total_role_sent_reads) if total_role_sent_reads else None,
        's_per_mark_sent': _num(sum(mark_secs) / mark_total_sents) if mark_total_sents else None,
        's_per_sent': _num(total_seconds / total_all_sent_reads) if total_all_sent_reads else None,
        'total_seconds': round(total_seconds, 3),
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


def _score_role_pair(
    screen: dict,
    reader_a: str,
    reader_b: str,
    map_a: dict[tuple[int, int], str | None],
    map_b: dict[tuple[int, int], str | None],
    *,
    bootstrap_draws: int = DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict:
    rows_by_idx = screen['rows_by_idx']
    keys = sorted(set(map_a) & set(map_b))
    a_list: list[str] = []
    b_list: list[str] = []
    docs_list: list[str] = []
    for key in keys:
        la, lb = map_a[key], map_b[key]
        if la is not None and lb is not None:
            a_list.append(la)
            b_list.append(lb)
            docs_list.append(str(rows_by_idx[str(key[0])]['doc']))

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
    }


def _score_mark_pair(
    screen: dict,
    reader_a: str,
    reader_b: str,
    done_a: dict[str, dict],
    done_b: dict[str, dict],
) -> dict:
    mark_jobs = list(screen['mark_jobs'])
    total_sents = 0
    both_answered = 0
    agree = 0
    pos_a = 0
    pos_b = 0
    per_mark: dict[str, dict] = {}

    for mark in ALL_MARKS:
        m_jobs = [j for j in mark_jobs if j['task'] == f'mark:{mark}']
        m_total = 0
        m_both = 0
        m_agree = 0
        m_pos_a = 0
        m_pos_b = 0
        for job in m_jobs:
            la = done_a[job['job_key']]['labels']
            lb = done_b[job['job_key']]['labels']
            for xa, xb in zip(la, lb, strict=True):
                m_total += 1
                if xa is not None and xb is not None:
                    m_both += 1
                    if xa == xb:
                        m_agree += 1
                    if xa == 'yes':
                        m_pos_a += 1
                    if xb == 'yes':
                        m_pos_b += 1
        total_sents += m_total
        both_answered += m_both
        agree += m_agree
        pos_a += m_pos_a
        pos_b += m_pos_b
        per_mark[mark] = {
            'n_sentences': m_total,
            'n_both_answered': m_both,
            'parse_rate_both': _num(m_both / m_total) if m_total else None,
            'pos_rate_a': _num(m_pos_a / m_both) if m_both else None,
            'pos_rate_b': _num(m_pos_b / m_both) if m_both else None,
            'raw_agreement': _num(m_agree / m_both) if m_both else None,
        }

    return {
        'pair': [reader_a, reader_b],
        'n_mark_jobs': len(mark_jobs),
        'n_sentences': total_sents,
        'n_both_answered': both_answered,
        'parse_rate_both': _num(both_answered / total_sents) if total_sents else None,
        'pos_rate_a': _num(pos_a / both_answered) if both_answered else None,
        'pos_rate_b': _num(pos_b / both_answered) if both_answered else None,
        'raw_agreement': _num(agree / both_answered) if both_answered else None,
        'per_mark': per_mark,
    }


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace('Z', '+00:00')).astimezone(timezone.utc)


def project_full_set_schedule(
    gpt_metrics: dict,
    full_set_counts: dict,
    *,
    now_utc: datetime | None = None,
    safety_factor: float = SCHEDULE_SAFETY_FACTOR,
    deadline_utc: str = DEADLINE_UTC,
) -> dict:
    """Project full-set (6,138-job) gpt-oss-120b wall time against the 2026-12-28 deadline."""
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    deadline_dt = _parse_utc(deadline_utc)
    end_day_dt = _parse_utc(END_OF_TARGET_DAY_UTC)

    full_role = int(full_set_counts.get('role_jobs', FULL_SET_DEFAULT_ROLE_JOBS))
    full_mark = int(full_set_counts.get('mark_jobs', FULL_SET_DEFAULT_MARK_JOBS))
    mean_r = float(gpt_metrics['mean_s_per_role_job'] or 0.0)
    mean_m = float(gpt_metrics['mean_s_per_mark_job'] or 0.0)
    med_r = float(gpt_metrics['median_s_per_role_job'] or 0.0)
    med_m = float(gpt_metrics['median_s_per_mark_job'] or 0.0)

    raw_mean_s = full_role * mean_r + full_mark * mean_m
    safe_mean_s = raw_mean_s * safety_factor
    raw_med_s = full_role * med_r + full_mark * med_m
    safe_med_s = raw_med_s * safety_factor

    proj_done_dt = now_dt + timedelta(seconds=safe_mean_s)
    margin_before_deadline_h = (deadline_dt - proj_done_dt).total_seconds() / 3600.0
    margin_before_eod_h = (end_day_dt - proj_done_dt).total_seconds() / 3600.0
    fits = proj_done_dt <= deadline_dt

    return {
        'projection_base_utc': now_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'deadline_utc': deadline_utc,
        'end_of_target_day_utc': END_OF_TARGET_DAY_UTC,
        'safety_factor': safety_factor,
        'full_role_jobs': full_role,
        'full_mark_jobs': full_mark,
        'full_total_jobs': full_role + full_mark,
        'mean_s_per_role_job': _num(mean_r),
        'mean_s_per_mark_job': _num(mean_m),
        'raw_projected_hours_mean': _num(raw_mean_s / 3600.0),
        'safe_projected_hours_mean': _num(safe_mean_s / 3600.0),
        'raw_projected_hours_median': _num(raw_med_s / 3600.0),
        'safe_projected_hours_median': _num(safe_med_s / 3600.0),
        'projected_completion_utc': proj_done_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'margin_hours_before_1800z': _num(margin_before_deadline_h),
        'margin_hours_before_end_of_2026_12_28': _num(margin_before_eod_h),
        'fits_2026_12_28_with_6h_margin': bool(fits),
    }


def score_screen(
    d201_dir: Path = DEFAULT_D201_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    bootstrap_draws: int = DRAWS,
    boot_seed: int = BOOT_SEED,
    now_utc: datetime | None = None,
    gpt_oss_unavailable_reason: str | None = None,
) -> dict:
    """Score gpt-oss-120b head-to-head against A814's qwen27b and gemma26b on the exact 56 screen jobs."""
    d201_dir = Path(d201_dir)
    out_dir = Path(out_dir)
    for p in (d201_dir, out_dir):
        bad = _has_private_token(str(p))
        if bad:
            raise _refuse(f'path contains private token {bad!r}: {p}')

    screen_path = out_dir / 'screen_sample.json'
    if not screen_path.is_file():
        raise _refuse(f'missing frozen screen sample at {screen_path}')
    screen = json.loads(screen_path.read_text(encoding='utf-8'))
    screen_job_keys = [j['job_key'] for j in screen['jobs']]

    journals = {
        READER_GPT_OSS: _journal_path(out_dir),
        READER_QWEN: d201_dir / 'run' / 'qwen27b.jsonl',
        READER_GEMMA: d201_dir / 'run' / 'gemma26b.jsonl',
    }
    loaded_done: dict[str, dict[str, dict]] = {}
    loaded_headers: dict[str, list[dict]] = {}

    for reader, jpath in journals.items():
        if reader == READER_GPT_OSS and gpt_oss_unavailable_reason:
            done, headers = load_journal(jpath) if jpath.is_file() else ({}, [])
            loaded_done[reader] = done
            loaded_headers[reader] = headers
            continue
        if not jpath.is_file():
            raise _refuse(f'missing journal for {reader!r} at {jpath}')
        done, headers = load_journal(jpath)
        missing = [k for k in screen_job_keys if k not in done]
        if missing:
            sample_miss = ', '.join(missing[:5])
            raise _refuse(
                f'incomplete journal for {reader!r} ({jpath}): missing {len(missing)}/{len(screen_job_keys)} '
                f'screen job_keys (e.g. {sample_miss})'
            )
        loaded_done[reader] = done
        loaded_headers[reader] = headers

    reader_metrics: dict[str, dict] = {}
    role_maps: dict[str, dict[tuple[int, int], str | None]] = {}
    for reader in (READER_QWEN, READER_GEMMA):
        reader_metrics[reader] = _score_single_reader(screen, reader, loaded_done[reader], loaded_headers[reader])
        role_maps[reader], _ = _extract_role_maps(screen, loaded_done[reader])

    if gpt_oss_unavailable_reason:
        n_role_sents = int(screen['n_unique_role_sentences'])
        n_rep_sents = int(screen['n_repeat_role_sentences'])
        n_mark_sents = int(screen['n_mark_sentence_decisions'])
        reader_metrics[READER_GPT_OSS] = {
            'reader': READER_GPT_OSS,
            'status': 'unavailable',
            'unavailable_reason': gpt_oss_unavailable_reason,
            'n_role_sentences': n_role_sents,
            'answered': 0,
            'answered_rate': 0.0,
            'n_repeated': n_rep_sents,
            'twice': 0,
            'repeat_answered_rate': 0.0,
            'same': 0,
            'self_repeat_agreement': None,
            'mark_total_sentences': n_mark_sents,
            'mark_answered_sentences': 0,
            'mark_parse_rate': 0.0,
            'mark_ok_jobs': 0,
            'mark_total_jobs': len(screen['mark_jobs']),
            'passes_role_bars': False,
            'passes_all_bars': False,
            'parse_error_rate': None,
            'total_requests': 0,
            'total_parse_errors': 0,
            'status_counts': {'unavailable': len(screen_job_keys)},
            'other_share': None,
            'max_role_share': None,
            'role_counts': {name: 0 for name in d132.NAMES},
            'mean_s_per_role_job': None,
            'median_s_per_role_job': None,
            'mean_s_per_mark_job': None,
            'median_s_per_mark_job': None,
            's_per_role_sent': None,
            's_per_mark_sent': None,
            's_per_sent': None,
            'total_seconds': 0.0,
            'lease_ids': sorted({str(h['lease_id']) for h in loaded_headers[READER_GPT_OSS] if h.get('lease_id')}),
            'models_used': [READER_GPT_OSS],
        }
        base_pair = _score_role_pair(
            screen, READER_GEMMA, READER_QWEN, role_maps[READER_GEMMA], role_maps[READER_QWEN],
            bootstrap_draws=bootstrap_draws, boot_seed=boot_seed + 1,
        )
        role_pairs = {
            f'{READER_GPT_OSS}__vs__{READER_QWEN}': {
                'pair': [READER_GPT_OSS, READER_QWEN],
                'n_both_answered': 0,
                'n_documents': 0,
                'role_kappa': None,
                'ci95': [None, None],
                'bootstrap_draws': bootstrap_draws,
                'draws_without_kappa': bootstrap_draws,
                'raw_agreement': None,
                'per_role': {},
                'unavailable_reason': gpt_oss_unavailable_reason,
            },
            f'{READER_GEMMA}__vs__{READER_QWEN}': base_pair,
            f'{READER_GPT_OSS}__vs__{READER_GEMMA}': {
                'pair': [READER_GPT_OSS, READER_GEMMA],
                'n_both_answered': 0,
                'n_documents': 0,
                'role_kappa': None,
                'ci95': [None, None],
                'bootstrap_draws': bootstrap_draws,
                'draws_without_kappa': bootstrap_draws,
                'raw_agreement': None,
                'per_role': {},
                'unavailable_reason': gpt_oss_unavailable_reason,
            },
        }
        mark_pairs = {
            f'{READER_GPT_OSS}__vs__{READER_QWEN}': {
                'pair': [READER_GPT_OSS, READER_QWEN],
                'n_mark_jobs': len(screen['mark_jobs']),
                'n_sentences': n_mark_sents,
                'n_both_answered': 0,
                'parse_rate_both': 0.0,
                'pos_rate_a': None,
                'pos_rate_b': None,
                'raw_agreement': None,
                'per_mark': {},
                'unavailable_reason': gpt_oss_unavailable_reason,
            },
            f'{READER_GEMMA}__vs__{READER_QWEN}': _score_mark_pair(
                screen, READER_GEMMA, READER_QWEN, loaded_done[READER_GEMMA], loaded_done[READER_QWEN]
            ),
        }
        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        full_counts = screen.get('full_set_counts') or {}
        schedule = {
            'projection_base_utc': now_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'deadline_utc': DEADLINE_UTC,
            'end_of_target_day_utc': END_OF_TARGET_DAY_UTC,
            'safety_factor': SCHEDULE_SAFETY_FACTOR,
            'full_role_jobs': int(full_counts.get('role_jobs', FULL_SET_DEFAULT_ROLE_JOBS)),
            'full_mark_jobs': int(full_counts.get('mark_jobs', FULL_SET_DEFAULT_MARK_JOBS)),
            'full_total_jobs': int(full_counts.get('total_jobs', FULL_SET_DEFAULT_ROLE_JOBS + FULL_SET_DEFAULT_MARK_JOBS)),
            'mean_s_per_role_job': None,
            'mean_s_per_mark_job': None,
            'raw_projected_hours_mean': None,
            'safe_projected_hours_mean': None,
            'raw_projected_hours_median': None,
            'safe_projected_hours_median': None,
            'projected_completion_utc': None,
            'margin_hours_before_1800z': None,
            'margin_hours_before_end_of_2026_12_28': None,
            'fits_2026_12_28_with_6h_margin': False,
            'unavailable_reason': gpt_oss_unavailable_reason,
        }
    else:
        reader_metrics[READER_GPT_OSS] = _score_single_reader(
            screen, READER_GPT_OSS, loaded_done[READER_GPT_OSS], loaded_headers[READER_GPT_OSS]
        )
        role_maps[READER_GPT_OSS], _ = _extract_role_maps(screen, loaded_done[READER_GPT_OSS])

        pair_specs = (
            (READER_GPT_OSS, READER_QWEN),
            (READER_GEMMA, READER_QWEN),
            (READER_GPT_OSS, READER_GEMMA),
        )
        role_pairs = {}
        for idx, (ra, rb) in enumerate(pair_specs):
            pkey = f'{ra}__vs__{rb}'
            role_pairs[pkey] = _score_role_pair(
                screen, ra, rb, role_maps[ra], role_maps[rb],
                bootstrap_draws=bootstrap_draws, boot_seed=boot_seed + idx,
            )

        mark_pairs = {
            f'{READER_GPT_OSS}__vs__{READER_QWEN}': _score_mark_pair(
                screen, READER_GPT_OSS, READER_QWEN, loaded_done[READER_GPT_OSS], loaded_done[READER_QWEN]
            ),
            f'{READER_GEMMA}__vs__{READER_QWEN}': _score_mark_pair(
                screen, READER_GEMMA, READER_QWEN, loaded_done[READER_GEMMA], loaded_done[READER_QWEN]
            ),
        }

        schedule = project_full_set_schedule(
            reader_metrics[READER_GPT_OSS],
            screen.get('full_set_counts') or {},
            now_utc=now_utc,
        )

    gpt_m = reader_metrics[READER_GPT_OSS]
    cand_pair = role_pairs[f'{READER_GPT_OSS}__vs__{READER_QWEN}']
    base_pair = role_pairs[f'{READER_GEMMA}__vs__{READER_QWEN}']

    cand_kappa = cand_pair['role_kappa']
    base_kappa = base_pair['role_kappa']
    kappa_delta = (
        _num(cand_kappa - base_kappa)
        if cand_kappa is not None and base_kappa is not None
        else None
    )

    gate_a_validity = bool(gpt_m['passes_all_bars'])
    gate_b_agreement = bool(
        cand_kappa is not None
        and base_kappa is not None
        and cand_kappa >= D204_KAPPA_BAR
        and cand_kappa >= (base_kappa - D204_BASELINE_DELTA_TOL)
    )
    gate_c_schedule = bool(schedule['fits_2026_12_28_with_6h_margin'])

    reasons: list[str] = []
    if not gate_a_validity:
        reasons.append(
            f"validity/stability bar missed (answered={gpt_m['answered_rate']}, "
            f"twice={gpt_m['repeat_answered_rate']}, same={gpt_m['self_repeat_agreement']}, "
            f"mark_parse={gpt_m['mark_parse_rate']})"
        )
    if not gate_b_agreement:
        reasons.append(
            f"agreement bar missed (gpt_oss+qwen role_kappa={cand_kappa}, "
            f"gemma+qwen role_kappa={base_kappa}, required >= {D204_KAPPA_BAR} and >= baseline - {D204_BASELINE_DELTA_TOL})"
        )
    if not gate_c_schedule:
        reasons.append(
            f"schedule bar missed (projected {schedule['safe_projected_hours_mean']}h -> "
            f"{schedule['projected_completion_utc']} > {DEADLINE_UTC})"
        )

    if gate_a_validity and gate_b_agreement and gate_c_schedule:
        recommendation = {
            'status': 'promote_gpt_oss_apache2',
            'pair': [READER_GPT_OSS, READER_QWEN],
            'license': 'apache-2.0',
            'role_kappa': cand_kappa,
            'baseline_role_kappa': base_kappa,
            'role_kappa_delta_vs_gemma': kappa_delta,
            'gates': {
                'validity_and_stability': gate_a_validity,
                'agreement': gate_b_agreement,
                'schedule': gate_c_schedule,
            },
            'rationale': (
                f'gpt-oss-120b + qwen3.8-27b-hq cleared all D-204 gates: '
                f'role_kappa={cand_kappa} vs gemma+qwen={base_kappa} (delta={kappa_delta}), '
                f'all reader/mark bars passed, and full-set projection ({schedule["safe_projected_hours_mean"]}h, '
                f'completing {schedule["projected_completion_utc"]}) fits before {DEADLINE_UTC}.'
            ),
        }
    else:
        recommendation = {
            'status': 'gemma_fallback',
            'pair': [READER_GEMMA, READER_QWEN],
            'license': 'other / gemma',
            'role_kappa': base_kappa,
            'candidate_role_kappa': cand_kappa,
            'role_kappa_delta_vs_gemma': kappa_delta,
            'gates': {
                'validity_and_stability': gate_a_validity,
                'agreement': gate_b_agreement,
                'schedule': gate_c_schedule,
            },
            'rationale': (
                'Fall back to A814 saved gemma-26b + qwen3.8-27b-hq labels with Gemma NOTICE/Terms: '
                + '; '.join(reasons) + '.'
            ),
        }

    summary = {
        'schema_version': 'd204-gpt-oss-screen-summary-v1',
        'decision': 'D-204',
        'wording': screen['wording'],
        'basis': 'LLM-built / public-only provisional (expert_count = 0, $0.00 USD, zero private data)',
        'bars': {
            'role_kappa': D204_KAPPA_BAR,
            'baseline_delta_tol': D204_BASELINE_DELTA_TOL,
            'mark_parse_rate': MARK_PARSE_BAR,
            'deadline_utc': DEADLINE_UTC,
            'safety_factor': SCHEDULE_SAFETY_FACTOR,
            **BARS,
        },
        'sample': {
            'seed': screen['seed'],
            'n_documents': screen['n_documents'],
            'n_strata': screen['n_strata'],
            'docs_per_stratum': screen['docs_per_stratum'],
            'license_counts_selected': screen['license_counts_selected'],
            'n_main_role_jobs': screen['n_main_role_jobs'],
            'n_repeat_role_jobs': screen['n_repeat_role_jobs'],
            'n_mark_jobs': screen['n_mark_jobs'],
            'n_total_jobs': screen['n_total_jobs'],
            'n_unique_role_sentences': screen['n_unique_role_sentences'],
            'n_repeat_role_sentences': screen['n_repeat_role_sentences'],
            'n_mark_sentence_decisions': screen['n_mark_sentence_decisions'],
            'mark_probe_chunks': screen['mark_probe_chunks'],
            'ood_eval_doc_overlap': 0,
            'private_data_used': False,
        },
        'readers': reader_metrics,
        'role_pairs': role_pairs,
        'mark_pairs': mark_pairs,
        'schedule_projection': schedule,
        'recommendation': recommendation,
    }
    summary_sha = _write_private_json(out_dir / 'summary.json', summary)
    summary['summary_sha256'] = summary_sha
    return summary


# --- CLI -----------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='D-204 Dual-GPU Apache-2.0 teacher screen (gpt-oss-120b)')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_freeze = sub.add_parser('freeze', help='Freeze deterministic 56-job screen slice from A814 sample.json')
    p_freeze.add_argument('--d201-dir', type=Path, default=DEFAULT_D201_DIR)
    p_freeze.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_freeze.add_argument('--seed', type=int, default=SEED)

    p_read = sub.add_parser('read', help='Run gpt-oss-120b over all 56 frozen screen jobs')
    p_read.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_read.add_argument('--model', required=True)
    p_read.add_argument('--base-url', default=None)
    p_read.add_argument('--pause', type=float, default=2.0)
    p_read.add_argument('--timeout', type=float, default=TIMEOUT)

    p_score = sub.add_parser('score', help='Score head-to-head agreement, speed, schedule, and D-204 decision')
    p_score.add_argument('--d201-dir', type=Path, default=DEFAULT_D201_DIR)
    p_score.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_score.add_argument('--draws', type=int, default=DRAWS)
    p_score.add_argument('--gpt-oss-unavailable-reason', default=None)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze_screen_sample(args.d201_dir, args.out, seed=args.seed)
        print(json.dumps({
            'cmd': 'freeze',
            'n_documents': res['n_documents'],
            'n_main_role_jobs': res['n_main_role_jobs'],
            'n_repeat_role_jobs': res['n_repeat_role_jobs'],
            'n_mark_jobs': res['n_mark_jobs'],
            'n_total_jobs': res['n_total_jobs'],
            'n_unique_role_sentences': res['n_unique_role_sentences'],
            'n_repeat_role_sentences': res['n_repeat_role_sentences'],
            'n_mark_sentence_decisions': res['n_mark_sentence_decisions'],
            'screen_sample_sha256': res['screen_sample_sha256'],
        }, indent=2, sort_keys=True))
        return 0
    if args.cmd == 'read':
        res = read_gpt_oss(args.out, model=args.model, base_url=args.base_url, pause=args.pause, timeout=args.timeout)
        print(json.dumps({'cmd': 'read', **res}, indent=2, sort_keys=True))
        return 0
    if args.cmd == 'score':
        res = score_screen(
            args.d201_dir,
            args.out,
            bootstrap_draws=args.draws,
            gpt_oss_unavailable_reason=args.gpt_oss_unavailable_reason,
        )
        print(json.dumps({
            'cmd': 'score',
            'recommendation': res['recommendation'],
            'schedule_projection': res['schedule_projection'],
            'summary_sha256': res['summary_sha256'],
        }, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
