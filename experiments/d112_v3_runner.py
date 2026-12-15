"""MV-67 Step 2 (D-112 v3): Execute frozen 8-role + 9-mark Stage 1 labelling on c0/c2 and report.

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d112_v3_runner label A --out /work/embed-write/output/moves/mv67-r313
    python -m experiments.d112_v3_runner label B --out /work/embed-write/output/moves/mv67-r313
    python -m experiments.d112_v3_runner report  --out /work/embed-write/output/moves/mv67-r313

Strict invariants:
- Verifies pinned Step 1 preregistration and all 5 freeze SHA-256 hashes before any request.
- Local-only (0.00 USD cloud spend): enforces ``provider == "local"``, ``base_url = price = cap_usd = null``,
  distinct ``c0.``/``c2.`` card aliases, and local-only endpoint URLs (``192.168.0.94:9292`` or loopback
  for offline tests).
- Records ``os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")`` in journal headers, every
  job entry, and run summaries.
- F1 (strict partial-parse handling): any chunk whose parsed output leaves any sentence unanswered
  (``None``) MUST be recorded with ``status="partial"`` (eligible for retry up to ``MAX_PARSE_ATTEMPTS``
  and on resume) and is NEVER silently promoted to ``status="ok"``. Full ``error``, ``partial``, and
  clean ``ok`` chunk counts are tracked separately everywhere.
- Monitors ``prompt_bytes``, ``prompt_tokens``, ``completion_tokens``, ``finish_reason``, and ``cut``
  (``finish_reason == "length"``) per chunk and aggregates counts in ``report.json``.
- Privacy: ZERO private corpus text or document IDs are ever printed to stdout/stderr or logged in
  journals or ``report.json``. Private outputs live strictly under ``<out>/run/``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import moves_zones as mz
from experiments import zone_reader_local as zrl
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = v3.DEFAULT_OUT_DIR
DEFAULT_PREREG = v3.DEFAULT_PREREG
DEFAULT_ENV_FILE = Path('/work/embed-write/.env')
DEFAULT_GATEWAY_URL = 'http://192.168.0.94:9292'
ALLOWED_REMOTE_HOST = '192.168.0.94'
ALLOWED_GATEWAY_PORT = 9292

PINNED_PREREG_SHA256 = '8623d3a65d4ef0ba3a9cd227532192f36761abf2b9ef3254d8a5c5e017af68b2'
PINNED_FREEZE_HASHES: dict[str, str] = {
    'scheme.json': '516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b',
    'config.json': '61f72d0911b95083eab7845a4038448409e42ef0782720dcdf34ff26a5abf0d3',
    'sections.jsonl': '4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2',
    'run/plan.json': 'f44620d859894728e99608b8cfec7a03efdf5a7906f716be558dbff5f679612e',
    'freeze.json': '7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a',
}

MV42_OUTSIDE_RANGE = (0.435, 0.561)
MV63_OUTSIDE_MEAN = 0.0147
MV64_OUTSIDE_MEAN = 0.0324
MV42_BOOSTED_EVAL_OVERLAP = {'M': 0.4038, 'D': 0.3810}
MAX_HTTP_RETRIES = 3
MAX_PARSE_ATTEMPTS = 3


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _resolve_dirs(out: Path) -> tuple[Path, Path]:
    """Accept either the freeze directory (mv67-r313/) or its run/ subdirectory."""
    out = Path(out)
    if (out / 'plan.json').is_file() and not (out / 'scheme.json').is_file():
        return out.parent, out
    return out, out / 'run'


def verify_freeze(
    out: Path,
    *,
    expected_hashes: dict[str, str] | None = PINNED_FREEZE_HASHES,
    prereg_path: Path | None = DEFAULT_PREREG,
    expected_prereg_sha256: str | None = PINNED_PREREG_SHA256,
) -> tuple[Path, Path, dict, dict, cl.Sections, dict, dict[str, str]]:
    """Verify preregistration & Step 1 freeze hashes, internal consistency, and dual-local config."""
    if expected_prereg_sha256 is not None:
        if prereg_path is None or not Path(prereg_path).is_file():
            raise SystemExit(f'refused: missing preregistration file {prereg_path}')
        got_prereg = _sha256_file(Path(prereg_path))
        if got_prereg != expected_prereg_sha256:
            raise SystemExit(
                f'refused: preregistration hash mismatch '
                f'(expected {expected_prereg_sha256[:12]}, got {got_prereg[:12]})'
            )

    freeze_dir, run_dir = _resolve_dirs(out)
    rel_paths = {
        'scheme.json': freeze_dir / 'scheme.json',
        'config.json': freeze_dir / 'config.json',
        'sections.jsonl': freeze_dir / 'sections.jsonl',
        'freeze.json': freeze_dir / 'freeze.json',
        'run/plan.json': run_dir / 'plan.json',
    }
    actual_hashes: dict[str, str] = {}
    for rel, path in rel_paths.items():
        if not path.is_file():
            raise SystemExit(f'refused: missing freeze file {rel}')
        actual_hashes[rel] = _sha256_file(path)

    if expected_hashes is not None:
        for rel, expected in expected_hashes.items():
            got = actual_hashes.get(rel)
            if got != expected:
                raise SystemExit(
                    f'refused: freeze hash mismatch for {rel} '
                    f'(expected {expected[:12]}, got {str(got)[:12]})'
                )

    try:
        scheme_raw = json.loads(rel_paths['scheme.json'].read_bytes())
        config_raw = json.loads(rel_paths['config.json'].read_bytes())
        freeze_obj = json.loads(rel_paths['freeze.json'].read_bytes())
        plan_obj = json.loads(rel_paths['run/plan.json'].read_bytes())
    except ValueError as exc:
        raise SystemExit(f'refused: malformed freeze JSON: {exc}') from None

    f_sha = freeze_obj.get('sha256', {})
    for k, rel in (
        ('scheme.json', 'scheme.json'),
        ('config.json', 'config.json'),
        ('sections.jsonl', 'sections.jsonl'),
        ('plan.json', 'run/plan.json'),
    ):
        if f_sha.get(k) != actual_hashes[rel]:
            raise SystemExit(f'refused: freeze.json hash mismatch for {k}')

    p_sha = plan_obj.get('sha256', {})
    for k, rel in (
        ('scheme', 'scheme.json'),
        ('config', 'config.json'),
        ('sections', 'sections.jsonl'),
    ):
        if p_sha.get(k) != actual_hashes[rel]:
            raise SystemExit(f'refused: plan.json hash mismatch for {k}')

    scheme = cl.check_scheme(scheme_raw)
    config = v3.check_dual_local_config(config_raw)
    sections = cl.Sections(rel_paths['sections.jsonl'], scheme)
    return freeze_dir, run_dir, scheme, config, sections, plan_obj, actual_hashes


# --- Local llama-swap HTTP client (0.00 USD cloud spend) ----------------------------------------------------------

class _TransientError(Exception):
    """Transient HTTP/timeout/connection error eligible for retry."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise _TransientError('redirect refused')


def _default_base_url() -> str:
    return (
        os.environ.get('LOCAL_LLM_BASE_URL')
        or os.environ.get('LLAMASWAP_URL')
        or DEFAULT_GATEWAY_URL
    )


def _check_local_endpoint(base_url: str) -> dict:
    try:
        check_url(base_url, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))
        parts = urlsplit(base_url.strip())
        port = parts.port or (443 if parts.scheme.lower() == 'https' else 80)
    except (NetworkGuardError, ValueError) as exc:
        raise SystemExit(f'refused: non-local or invalid endpoint URL: {exc}') from None
    if parts.scheme.lower() not in ('http', 'https'):
        raise SystemExit('refused: endpoint scheme must be http or https')
    host = (parts.hostname or '').lower().rstrip('.')
    is_gateway = host == ALLOWED_REMOTE_HOST
    if is_gateway and port != ALLOWED_GATEWAY_PORT:
        raise SystemExit(f'refused: gateway must use port {ALLOWED_GATEWAY_PORT}')
    root = base_url.strip().rstrip('/')
    if root.endswith('/v1'):
        root = root[:-3]
    return {'root': root, 'v1': root + '/v1', 'host': host, 'port': port, 'is_gateway': is_gateway}


def _extract_max_model_len(payload: object, alias: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    items = payload.get('data') if isinstance(payload.get('data'), list) else [payload]
    for item in items:
        if not isinstance(item, dict):
            continue
        if len(items) > 1 and item.get('id') not in (alias, None):
            continue
        for key in ('max_model_len', 'n_ctx', 'context_length'):
            val = item.get(key)
            if isinstance(val, int) and val > 0:
                return val
        meta = item.get('meta')
        if isinstance(meta, dict):
            for key in ('n_ctx_train', 'n_ctx', 'max_model_len', 'context_length'):
                val = meta.get(key)
                if isinstance(val, int) and val > 0:
                    return val
    return None


class LocalClient:
    """Local-only OpenAI-compatible client for llama-swap (c0. and c2. aliases)."""

    def __init__(self, base_url: str | None = None, env_file: Path | None = None):
        self.ep = _check_local_endpoint(base_url or _default_base_url())
        env_path = (
            env_file
            if env_file is not None
            else (DEFAULT_ENV_FILE if DEFAULT_ENV_FILE.is_file() else REPO / '.env')
        )
        self.key = zrl.read_key(env_path)
        if self.ep['is_gateway'] and not self.key:
            raise SystemExit('refused: LOCAL_LLM_API_KEY missing; cannot call local gateway')
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _request(self, url: str, data: bytes | None, timeout: float) -> tuple[int, bytes]:
        check_url(url, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer ' + self.key
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method='POST' if data is not None else 'GET',
        )
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except _TransientError:
            raise
        except urllib.error.HTTPError as exc:
            raise _TransientError(f'http {exc.code}') from None
        except Exception as exc:
            kind = 'timeout' if isinstance(exc, TimeoutError) or 'timed out' in str(exc).lower() else 'connection'
            raise _TransientError(kind) from None

    def probe_model(self, alias: str, timeout: float = 120.0) -> dict:
        """Check /v1/models and /upstream/<alias>/v1/models to confirm alias and record max_model_len."""
        if 'split' in alias.lower() or not v3.LOCAL_CARD_RE.match(alias):
            raise SystemExit(f'refused: invalid local alias {alias!r}')
        listed = False
        max_len = None
        source = 'none'
        try:
            _, raw = self._request(self.ep['v1'] + '/models', None, timeout=30.0)
            data = json.loads(raw)
            ids = [m.get('id') for m in data.get('data', []) if isinstance(m, dict)]
            listed = alias in ids
            max_len = _extract_max_model_len(data, alias)
            if max_len is not None:
                source = '/v1/models'
        except (_TransientError, ValueError):
            pass

        try:
            _, raw = self._request(f"{self.ep['root']}/upstream/{alias}/v1/models", None, timeout=timeout)
            up_data = json.loads(raw)
            up_len = _extract_max_model_len(up_data, alias)
            if up_len is not None:
                max_len = up_len
                source = f'/upstream/{alias}/v1/models'
                listed = True
        except (_TransientError, ValueError):
            pass

        return {'alias': alias, 'listed': listed, 'max_model_len': max_len, 'source': source}

    def chat(self, alias: str, prompt: str, *, max_tokens: int, timeout: float) -> dict:
        if 'split' in alias.lower() or not v3.LOCAL_CARD_RE.match(alias):
            raise SystemExit(f'refused: invalid local alias {alias!r}')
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
        text = zrl._THINK.sub('', content).strip()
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


# --- Deterministic job list (matches d112_v3_scheme._compute_first_requests) --------------------------------------

def _build_jobs(sections: cl.Sections, scheme: dict, config: dict, reader: str) -> list[dict]:
    rcfg = config['readers'][0 if reader == 'A' else 1]
    tasks = ['roles', *(f'mark {k}' for k in range(1, len(scheme['marks']) + 1))]
    relabel_gate = config['gates']['relabel']
    out: list[dict] = []
    for stage in ('label', 'relabel'):
        for t_idx, task in enumerate(tasks):
            size = rcfg['roles_a_request'] if task == 'roles' else rcfg['marks_a_request']
            base_jobs = [
                (i, (start + a, start + b))
                for i, (start, end) in enumerate(sections.spans)
                for a, b in mz.chunks(end - start, size)
            ]
            if stage == 'relabel':
                pool = [k for k, (i, _) in enumerate(base_jobs) if sections.main[i]]
                again = cl.drawn(pool, cl.part_of(relabel_gate['share'], len(pool)), relabel_gate['seed'], t_idx)
                selected = [(k, base_jobs[k]) for k in again]
            else:
                selected = list(enumerate(base_jobs))
            for job_idx, (sec_idx, chunk) in selected:
                out.append({
                    'job_key': f'{stage}:{task}:{job_idx}',
                    'arm': f'{stage}:{task}',
                    'stage': stage,
                    'task': task,
                    'task_index': t_idx,
                    'job_index': job_idx,
                    'section_index': sec_idx,
                    'chunk': [chunk[0], chunk[1]],
                })
    return out


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
    with path.open('a', encoding='utf-8') as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _load_journal(path: Path) -> tuple[dict[str, dict], list[dict]]:
    latest: dict[str, dict] = {}
    headers: list[dict] = []
    if not path.is_file():
        return latest, headers
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get('event') == 'job' and 'job_key' in rec:
                latest[rec['job_key']] = rec
            elif rec.get('event') in ('header', 'resume'):
                headers.append(rec)
    return latest, headers


def label_reader(
    reader: str,
    out: Path = DEFAULT_OUT_DIR,
    *,
    base_url: str | None = None,
    env_file: Path | None = None,
    expected_hashes: dict[str, str] | None = PINNED_FREEZE_HASHES,
    prereg_path: Path | None = DEFAULT_PREREG,
    expected_prereg_sha256: str | None = PINNED_PREREG_SHA256,
    backoff_base: float = 2.0,
) -> dict:
    """Run resumable local labelling for Reader A (c0) or Reader B (c2) with strict F1 partial handling."""
    if reader not in ('A', 'B'):
        raise SystemExit(f'refused: reader must be A or B, got {reader!r}')
    _, run_dir, scheme, config, sections, _, hashes = verify_freeze(
        out,
        expected_hashes=expected_hashes,
        prereg_path=prereg_path,
        expected_prereg_sha256=expected_prereg_sha256,
    )
    rcfg = config['readers'][0 if reader == 'A' else 1]
    alias = rcfg['model']
    role_names = [r['name'] for r in scheme['roles']]
    jobs = _build_jobs(sections, scheme, config, reader)

    journal_path = run_dir / f'requests-{reader}.jsonl'
    existing, headers = _load_journal(journal_path)
    # F1: ONLY clean 'ok' jobs (with 0 unanswered) are skipped on resume; 'partial' and 'error' retry!
    done_ok = {
        k for k, v in existing.items()
        if v.get('status') == 'ok' and int(v.get('unanswered', 0)) == 0
    }

    client = LocalClient(base_url=base_url, env_file=env_file)
    probe = client.probe_model(alias)
    max_model_len = probe['max_model_len']
    lease_id = _active_lease_id()

    _append_jsonl(journal_path, {
        'event': 'resume' if headers else 'header',
        'reader': reader,
        'model': alias,
        'plan_sha256': hashes['run/plan.json'],
        'max_model_len': max_model_len,
        'probe_source': probe['source'],
        'probe_listed': probe['listed'],
        'lease_id': lease_id,
        'total_jobs': len(jobs),
        'already_ok': len(done_ok),
        'ts': _utc_now(),
    })

    skipped = 0
    completed_now = 0
    partial_now = 0
    errors_now = 0
    unanswered_now = 0
    cut_now = 0
    t_start = time.monotonic()

    for idx, job in enumerate(jobs, 1):
        jkey = job['job_key']
        if jkey in done_ok:
            skipped += 1
            continue

        sec_idx = job['section_index']
        chunk = (job['chunk'][0], job['chunk'][1])
        n_sent = chunk[1] - chunk[0]
        view = sections.view(sec_idx)
        if job['task'] == 'roles':
            prompt = v3.build_role_prompt(view, chunk, scheme)
            parse_fn = lambda reply: v3.parse_roles(reply, n_sent, role_names)
        else:
            mark = scheme['marks'][job['task_index'] - 1]
            prompt = v3.build_mark_prompt(view, chunk, mark)
            parse_fn = lambda reply: v3.parse_marks(reply, n_sent)

        prompt_bytes = len(prompt.encode('utf-8'))
        last_labels: list = [None] * n_sent
        last_err: str | None = None
        last_meta: dict = {}
        attempts_used = 0
        status = 'error'

        for parse_try in range(1, MAX_PARSE_ATTEMPTS + 1):
            attempts_used = parse_try
            got = None
            http_err: str | None = None
            for http_try in range(MAX_HTTP_RETRIES):
                try:
                    got = client.chat(alias, prompt, max_tokens=rcfg['max_tokens'], timeout=rcfg['timeout'])
                    http_err = None
                    break
                except _TransientError as exc:
                    http_err = str(exc)
                    if http_try + 1 < MAX_HTTP_RETRIES and backoff_base > 0:
                        time.sleep(backoff_base * (2 ** http_try))
            if got is None:
                last_err = f'transport:{http_err}'
                continue

            last_meta = got
            if got['text'] is None:
                last_err = 'empty_response'
                continue

            parsed = parse_fn(got['text'])
            last_labels = parsed
            if all(x is not None for x in parsed):
                status = 'ok'
                last_err = None
                break
            n_missing = sum(x is None for x in parsed)
            last_err = f'incomplete_parse:{n_missing}/{n_sent}'

        # F1: Strict partial-parse status — NEVER silently promote partial parses to status='ok'.
        n_unans = sum(x is None for x in last_labels)
        if status == 'ok' and n_unans > 0:
            status = 'partial'
        elif status != 'ok':
            if any(x is not None for x in last_labels):
                status = 'partial'
            else:
                status = 'error'

        unanswered_now += n_unans
        is_cut = bool(last_meta.get('cut', False))
        if is_cut:
            cut_now += 1
        if status == 'ok':
            completed_now += 1
        elif status == 'partial':
            partial_now += 1
        else:
            errors_now += 1

        _append_jsonl(journal_path, {
            'event': 'job',
            'reader': reader,
            'model': alias,
            'returned_model': last_meta.get('model'),
            'job_key': jkey,
            'arm': job['arm'],
            'stage': job['stage'],
            'task': job['task'],
            'job_index': job['job_index'],
            'section_index': sec_idx,
            'chunk': job['chunk'],
            'status': status,
            'error': last_err,
            'attempts': attempts_used,
            'labels': last_labels,
            'unanswered': n_unans,
            'finish_reason': last_meta.get('finish_reason'),
            'cut': is_cut,
            'seconds': round(float(last_meta.get('seconds', 0.0)), 4),
            'prompt_bytes': prompt_bytes,
            'prompt_tokens': last_meta.get('prompt_tokens'),
            'completion_tokens': last_meta.get('completion_tokens'),
            'max_model_len': max_model_len,
            'lease_id': lease_id,
            'ts': _utc_now(),
        })

        processed_now = completed_now + partial_now + errors_now
        if processed_now > 0 and (processed_now % 25 == 0 or idx == len(jobs)):
            elapsed = time.monotonic() - t_start
            print(
                f'[MV-67 label {reader}] progress={skipped + processed_now}/{len(jobs)} '
                f'new_ok={completed_now} new_partial={partial_now} new_err={errors_now} '
                f'cut={cut_now} elapsed={elapsed:.1f}s',
                file=sys.stderr,
                flush=True,
            )

    final_latest, _ = _load_journal(journal_path)
    total_ok = sum(1 for v in final_latest.values() if v.get('status') == 'ok')
    total_partial = sum(1 for v in final_latest.values() if v.get('status') == 'partial')
    total_err = sum(1 for v in final_latest.values() if v.get('status') not in ('ok', 'partial'))
    return {
        'row': 'MV-67-step2',
        'stage': 'label',
        'reader': reader,
        'model': alias,
        'lease_id': lease_id,
        'max_model_len': max_model_len,
        'total_jobs': len(jobs),
        'completed': total_ok,
        'partial': total_partial,
        'errors': total_err,
        'skipped_existing': skipped,
        'new_completed': completed_now,
        'new_partial': partial_now,
        'new_errors': errors_now,
        'unanswered_new': unanswered_now,
        'cut_new': cut_now,
        'elapsed_seconds': round(time.monotonic() - t_start, 2),
        'journal_sha256': _sha256_file(journal_path),
    }


# --- Statistics & whole-document bootstrap (deterministic seed from config.json) ----------------------------------

def _binary_kappa(both_yes: float, a_yes: float, b_yes: float, n: float) -> float | None:
    if n <= 0:
        return None
    chance = a_yes * b_yes + (n - a_yes) * (n - b_yes)
    denom = n * n - chance
    if denom == 0:
        return None
    agree = n - a_yes - b_yes + 2.0 * both_yes
    val = (n * agree - chance) / denom
    return float(val) if math.isfinite(val) else None


def _multiclass_kappa(mat: np.ndarray) -> float | None:
    n = float(mat.sum())
    if n <= 0:
        return None
    po = float(np.trace(mat)) / n
    pe = float(np.dot(mat.sum(axis=1), mat.sum(axis=0))) / (n * n)
    if pe >= 1.0:
        return None
    val = (po - pe) / (1.0 - pe)
    return float(val) if math.isfinite(val) else None


def _percentile_ci(samples: list[float | None], ci: float = 0.95) -> tuple[list[float] | None, int]:
    total = len(samples)
    valid = [x for x in samples if x is not None and math.isfinite(x)]
    left_out = total - len(valid)
    if not valid:
        return None, left_out
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(valid, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return [round(float(lo), 4), round(float(hi), 4)], left_out


def _doc_bootstrap_weights(docs: list[str], resamples: int, seed: int) -> tuple[list[str], np.ndarray]:
    unique_docs = sorted(set(docs))
    n_docs = len(unique_docs)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_docs, size=(resamples, n_docs))
    weights = np.array([np.bincount(d, minlength=n_docs) for d in draws], dtype=float)
    return unique_docs, weights


def _atomic_write_text(path: Path, text: str, mode: int = 0o600) -> str:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    raw = text.encode('utf-8')
    with part.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(part, mode)
    os.replace(part, path)
    return hashlib.sha256(raw).hexdigest()


def run_report(
    out: Path = DEFAULT_OUT_DIR,
    *,
    expected_hashes: dict[str, str] | None = PINNED_FREEZE_HASHES,
    prereg_path: Path | None = DEFAULT_PREREG,
    expected_prereg_sha256: str | None = PINNED_PREREG_SHA256,
) -> dict:
    """Compute MV-67 Step 2 reliability & coverage metrics, stream table.jsonl, and write report.json."""
    _, run_dir, scheme, config, sections, _, hashes = verify_freeze(
        out,
        expected_hashes=expected_hashes,
        prereg_path=prereg_path,
        expected_prereg_sha256=expected_prereg_sha256,
    )
    role_names = [r['name'] for r in scheme['roles']]
    all_role_labels = ['other', *role_names]
    mark_names = [m['name'] for m in scheme['marks']]
    tasks = ['roles', *(f'mark {k}' for k in range(1, len(mark_names) + 1))]

    journals: dict[str, dict[str, dict]] = {}
    journal_headers: dict[str, list[dict]] = {}
    journal_hashes: dict[str, str] = {}
    for reader in ('A', 'B'):
        jpath = run_dir / f'requests-{reader}.jsonl'
        if not jpath.is_file():
            raise SystemExit(f'refused: missing journal requests-{reader}.jsonl')
        journals[reader], journal_headers[reader] = _load_journal(jpath)
        journal_hashes[reader] = _sha256_file(jpath)

    rows = [(i, j) for i, span in enumerate(sections.spans) for j in range(*span)]
    row_index = {pos: idx for idx, pos in enumerate(rows)}
    n_total = len(rows)
    docs = [sections.keys[i][0] for i, _ in rows]
    areas = [sections.areas[i] for i, _ in rows]

    answers: dict[str, dict[str, list]] = {
        reader: {task: [None] * n_total for task in tasks}
        for reader in ('A', 'B')
    }
    relabel_pairs: dict[str, dict[str, list[tuple]]] = {
        reader: {task: [] for task in tasks}
        for reader in ('A', 'B')
    }
    req_stats: dict[str, dict] = {}

    for reader in ('A', 'B'):
        jobs = _build_jobs(sections, scheme, config, reader)
        jmap = journals[reader]
        ok_cnt = partial_cnt = err_cnt = attempts_sum = unans_sum = cut_cnt = 0
        sec_sum = 0.0
        max_prompt_bytes = 0
        max_prompt_tokens: int | None = None
        finish_reasons: Counter[str] = Counter()
        returned_models: set[str] = set()
        lease_ids: set[str] = set()
        max_len = None
        for h in journal_headers[reader]:
            if h.get('max_model_len') is not None:
                max_len = h['max_model_len']
            if h.get('lease_id'):
                lease_ids.add(h['lease_id'])

        for job in jobs:
            rec = jmap.get(job['job_key'])
            sec_idx = job['section_index']
            start, end = job['chunk']
            n_chunk = end - start
            if rec is None:
                err_cnt += 1
                unans_sum += n_chunk
                labels = [None] * n_chunk
            else:
                st = rec.get('status')
                if st == 'ok':
                    ok_cnt += 1
                elif st == 'partial':
                    partial_cnt += 1
                else:
                    err_cnt += 1
                attempts_sum += int(rec.get('attempts', 0))
                sec_sum += float(rec.get('seconds', 0.0))
                unans_sum += int(rec.get('unanswered', 0))
                if rec.get('cut'):
                    cut_cnt += 1
                fr = rec.get('finish_reason')
                if fr is not None:
                    finish_reasons[str(fr)] += 1
                pb_val = rec.get('prompt_bytes')
                if isinstance(pb_val, int) and pb_val > max_prompt_bytes:
                    max_prompt_bytes = pb_val
                pt_val = rec.get('prompt_tokens')
                if isinstance(pt_val, int):
                    max_prompt_tokens = pt_val if max_prompt_tokens is None else max(max_prompt_tokens, pt_val)
                if rec.get('returned_model'):
                    returned_models.add(rec['returned_model'])
                if rec.get('lease_id'):
                    lease_ids.add(rec['lease_id'])
                if rec.get('max_model_len') is not None:
                    max_len = rec['max_model_len']
                labels = rec.get('labels', [None] * n_chunk)

            if job['stage'] == 'label':
                for offset, val in enumerate(labels):
                    answers[reader][job['task']][row_index[(sec_idx, start + offset)]] = val
            else:
                for offset, val in enumerate(labels):
                    first_val = answers[reader][job['task']][row_index[(sec_idx, start + offset)]]
                    relabel_pairs[reader][job['task']].append((first_val, val))

        req_stats[reader] = {
            'model': config['readers'][0 if reader == 'A' else 1]['model'],
            'total_jobs': len(jobs),
            'ok': ok_cnt,
            'partial': partial_cnt,
            'errors': err_cnt,
            'total_attempts': attempts_sum,
            'unanswered_sentences': unans_sum,
            'cut_count': cut_cnt,
            'finish_reasons': dict(sorted(finish_reasons.items())),
            'max_prompt_bytes': max_prompt_bytes,
            'max_prompt_tokens': max_prompt_tokens,
            'total_seconds': round(sec_sum, 2),
            'max_model_len': max_len,
            'returned_models': sorted(returned_models),
            'lease_ids': sorted(lease_ids),
            'journal_sha256': journal_hashes[reader],
        }

    # Bootstrap setup from frozen config.json
    boot_cfg = config['gates']['bootstrap']
    resamples = int(boot_cfg['resamples'])
    seed = int(boot_cfg['seed'])
    ci_level = float(boot_cfg['ci'])
    kappa_bar = float(config['gates']['kappa']['least'])
    outside_bar = float(config['gates']['outside']['most'])
    relabel_bar = float(config['gates']['relabel']['least'])

    unique_docs, weights = _doc_bootstrap_weights(docs, resamples, seed)
    doc_idx = np.array([unique_docs.index(d) for d in docs], dtype=int)
    n_docs = len(unique_docs)

    # --- Role metrics ---
    ra = np.array([-1 if x is None else int(x) for x in answers['A']['roles']], dtype=int)
    rb = np.array([-1 if x is None else int(x) for x in answers['B']['roles']], dtype=int)
    both_role = (ra >= 0) & (rb >= 0)

    n_classes = len(all_role_labels)
    doc_conf = np.zeros((n_docs, n_classes, n_classes), dtype=float)
    for k in range(n_total):
        if both_role[k]:
            doc_conf[doc_idx[k], ra[k], rb[k]] += 1.0
    total_conf = doc_conf.sum(axis=0)

    overall_k = _multiclass_kappa(total_conf)
    boot_overall = []
    for w in weights:
        mat = np.tensordot(w, doc_conf, axes=(0, 0))
        boot_overall.append(_multiclass_kappa(mat))
    overall_ci, overall_left_out = _percentile_ci(boot_overall, ci_level)

    roles_report = []
    for r_id, r_name in enumerate(role_names, 1):
        a_is = (ra == r_id) & both_role
        b_is = (rb == r_id) & both_role
        ab = a_is & b_is
        dc = np.zeros((n_docs, 4), dtype=float)
        for d in range(n_docs):
            m = doc_idx == d
            dc[d, 0] = float(np.sum(ab & m))
            dc[d, 1] = float(np.sum(a_is & m))
            dc[d, 2] = float(np.sum(b_is & m))
            dc[d, 3] = float(np.sum(both_role & m))
        tot = dc.sum(axis=0)
        n_b = int(tot[3])
        k_val = _binary_kappa(tot[0], tot[1], tot[2], tot[3])
        boot_vals = [_binary_kappa(*(w @ dc)) for w in weights]
        ci_val, left_out = _percentile_ci(boot_vals, ci_level)
        share_a = float(tot[1] / tot[3]) if tot[3] > 0 else None
        share_b = float(tot[2] / tot[3]) if tot[3] > 0 else None
        mean_share = (share_a + share_b) / 2.0 if share_a is not None and share_b is not None else None
        roles_report.append({
            'number': r_id,
            'name': r_name,
            'n_both': n_b,
            'both_yes': int(tot[0]),
            'a_only': int(tot[1] - tot[0]),
            'b_only': int(tot[2] - tot[0]),
            'share_A': round(share_a, 4) if share_a is not None else None,
            'share_B': round(share_b, 4) if share_b is not None else None,
            'mean_share': round(mean_share, 4) if mean_share is not None else None,
            'kappa': round(k_val, 4) if k_val is not None else None,
            'kappa_ci_95': ci_val,
            'bootstrap_left_out': left_out,
            'holds_kappa': k_val is not None and k_val >= kappa_bar,
        })

    # Outside (other = 0) decomposition + bootstrap CI
    a_other = (ra == 0) & both_role
    b_other = (rb == 0) & both_role
    both_other_mask = a_other & b_other
    a_other_b_role_mask = a_other & (~b_other) & both_role
    a_role_b_other_mask = (~a_other) & b_other & both_role
    both_assigned_mask = (~a_other) & (~b_other) & both_role

    n_both_roles = int(np.sum(both_role))
    out_a = float(np.sum(a_other) / n_both_roles) if n_both_roles else None
    out_b = float(np.sum(b_other) / n_both_roles) if n_both_roles else None
    mean_out = (out_a + out_b) / 2.0 if out_a is not None and out_b is not None else None

    dc_out = np.zeros((n_docs, 3), dtype=float)
    for d in range(n_docs):
        m = doc_idx == d
        dc_out[d, 0] = float(np.sum(a_other & m))
        dc_out[d, 1] = float(np.sum(b_other & m))
        dc_out[d, 2] = float(np.sum(both_role & m))
    boot_out_mean = []
    for w in weights:
        s = w @ dc_out
        boot_out_mean.append(float((s[0] + s[1]) / (2.0 * s[2])) if s[2] > 0 else None)
    out_ci, out_left_out = _percentile_ci(boot_out_mean, ci_level)

    both_assigned_share = float(np.sum(both_assigned_mask) / n_both_roles) if n_both_roles else None
    outside_report = {
        'n_both': n_both_roles,
        'share_A': round(out_a, 4) if out_a is not None else None,
        'share_B': round(out_b, 4) if out_b is not None else None,
        'mean_share': round(mean_out, 4) if mean_out is not None else None,
        'mean_ci_95': out_ci,
        'bootstrap_left_out': out_left_out,
        'both_assigned_role': int(np.sum(both_assigned_mask)),
        'both_assigned_share': round(both_assigned_share, 4) if both_assigned_share is not None else None,
        'both_other': int(np.sum(both_other_mask)),
        'a_other_b_role': int(np.sum(a_other_b_role_mask)),
        'a_role_b_other': int(np.sum(a_role_b_other_mask)),
        'target_max': outside_bar,
        'holds_target': out_a is not None and out_b is not None and out_a <= outside_bar and out_b <= outside_bar,
        'mv42_comparison': {
            'mv42_outside_range': list(MV42_OUTSIDE_RANGE),
            'coverage_gain_vs_mv42_low': round(MV42_OUTSIDE_RANGE[0] - mean_out, 4) if mean_out is not None else None,
            'coverage_gain_vs_mv42_high': round(MV42_OUTSIDE_RANGE[1] - mean_out, 4) if mean_out is not None else None,
        },
        'mv63_comparison': {
            'mv63_outside_mean': MV63_OUTSIDE_MEAN,
            'delta_vs_mv63': round(mean_out - MV63_OUTSIDE_MEAN, 4) if mean_out is not None else None,
        },
        'mv64_comparison': {
            'mv64_outside_mean': MV64_OUTSIDE_MEAN,
            'delta_vs_mv64': round(mean_out - MV64_OUTSIDE_MEAN, 4) if mean_out is not None else None,
        },
    }

    # Top confusion pairs (off-diagonal)
    pairs_list = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            ij = int(total_conf[i, j])
            ji = int(total_conf[j, i])
            if ij + ji > 0:
                pairs_list.append({
                    'role_1': all_role_labels[i],
                    'role_2': all_role_labels[j],
                    'total': ij + ji,
                    'a_as_1_b_as_2': ij,
                    'a_as_2_b_as_1': ji,
                })
    pairs_list.sort(key=lambda x: (-x['total'], x['role_1'], x['role_2']))

    # --- Per-mark metrics ---
    marks_report = []
    mark_arrays: dict[str, dict[str, np.ndarray]] = {}
    for m_idx, m_name in enumerate(mark_names, 1):
        task = f'mark {m_idx}'
        ma = np.array([x or '' for x in answers['A'][task]], dtype=object)
        mb = np.array([x or '' for x in answers['B'][task]], dtype=object)
        mark_arrays[m_name] = {'A': ma, 'B': mb}

        in_a = (ma == 'yes') | (ma == 'no')
        in_b = (mb == 'yes') | (mb == 'no')
        both_m = in_a & in_b
        ya = (ma == 'yes') & both_m
        yb = (mb == 'yes') & both_m
        ab = ya & yb

        dc = np.zeros((n_docs, 4), dtype=float)
        for d in range(n_docs):
            m = doc_idx == d
            dc[d, 0] = float(np.sum(ab & m))
            dc[d, 1] = float(np.sum(ya & m))
            dc[d, 2] = float(np.sum(yb & m))
            dc[d, 3] = float(np.sum(both_m & m))
        tot = dc.sum(axis=0)
        k_val = _binary_kappa(tot[0], tot[1], tot[2], tot[3])
        boot_vals = [_binary_kappa(*(w @ dc)) for w in weights]
        ci_val, left_out = _percentile_ci(boot_vals, ci_level)

        na_own = int(np.sum(in_a))
        nb_own = int(np.sum(in_b))
        sa = float(np.sum(ma == 'yes') / na_own) if na_own > 0 else None
        sb = float(np.sum(mb == 'yes') / nb_own) if nb_own > 0 else None
        ms = (sa + sb) / 2.0 if sa is not None and sb is not None else None

        marks_report.append({
            'number': m_idx,
            'name': m_name,
            'n_both': int(tot[3]),
            'both_yes': int(tot[0]),
            'a_yes_b_no': int(tot[1] - tot[0]),
            'a_no_b_yes': int(tot[2] - tot[0]),
            'unsure_A': int(np.sum(ma == 'unsure')),
            'unsure_B': int(np.sum(mb == 'unsure')),
            'share_A': round(sa, 4) if sa is not None else None,
            'share_B': round(sb, 4) if sb is not None else None,
            'mean_share': round(ms, 4) if ms is not None else None,
            'kappa': round(k_val, 4) if k_val is not None else None,
            'kappa_ci_95': ci_val,
            'bootstrap_left_out': left_out,
            'holds_kappa': k_val is not None and k_val >= kappa_bar,
        })

    # --- Boosted vs evaluative overlap ---
    boosted_eval: dict[str, dict] = {}
    if 'boosted' in mark_arrays and 'evaluative' in mark_arrays:
        for reader in ('A', 'B'):
            b_yes = mark_arrays['boosted'][reader] == 'yes'
            e_yes = mark_arrays['evaluative'][reader] == 'yes'
            nb = int(np.sum(b_yes))
            ne = int(np.sum(e_yes))
            ov = int(np.sum(b_yes & e_yes))
            boosted_eval[reader] = {
                'boosted_yes': nb,
                'evaluative_yes': ne,
                'overlap_count': ov,
                'p_evaluative_given_boosted': round(ov / nb, 4) if nb > 0 else None,
            }
        boosted_eval['mv42_reference_p_eval_given_boosted'] = MV42_BOOSTED_EVAL_OVERLAP

    # --- Relabel self-agreement ---
    relabel_tasks: dict[str, list[dict]] = {'A': [], 'B': []}
    relabel_summary: dict[str, dict] = {}
    for reader in ('A', 'B'):
        tot_pairs = tot_comp = tot_same = 0
        for task in tasks:
            ps = relabel_pairs[reader][task]
            full = [p for p in ps if p[0] is not None and p[1] is not None]
            same = sum(1 for a, b in full if a == b)
            share = same / len(ps) if ps else None
            tot_pairs += len(ps)
            tot_comp += len(full)
            tot_same += same
            relabel_tasks[reader].append({
                'task': task,
                'total': len(ps),
                'compared': len(full),
                'identical': same,
                'unanswered': len(ps) - len(full),
                'share': round(share, 4) if share is not None else None,
                'holds': bool(full) and share is not None and share >= relabel_bar,
            })
        micro = tot_same / tot_pairs if tot_pairs > 0 else None
        relabel_summary[reader] = {
            'total': tot_pairs,
            'compared': tot_comp,
            'identical': tot_same,
            'unanswered': tot_pairs - tot_comp,
            'micro_share': round(micro, 4) if micro is not None else None,
            'all_tasks_hold': all(t['holds'] for t in relabel_tasks[reader]),
            'holds': micro is not None and micro >= relabel_bar,
            'bar': relabel_bar,
        }

    # --- Stream table.jsonl (one sentence at a time) ---
    table_path = run_dir / 'table.jsonl'
    table_part = table_path.with_name(table_path.name + '.part')
    with table_part.open('w', encoding='utf-8') as out_f:
        for n, (sec_idx, sent_idx) in enumerate(rows):
            a_r = answers['A']['roles'][n]
            b_r = answers['B']['roles'][n]
            a_name = None if a_r is None else all_role_labels[a_r]
            b_name = None if b_r is None else all_role_labels[b_r]
            line_obj = {
                'doc': docs[n],
                'section': sections.keys[sec_idx][1],
                'sentence': sent_idx,
                'area': areas[n],
                'role': {
                    'A': a_name,
                    'B': b_name,
                    'soft': cl.soft_role(a_name, b_name),
                },
                'marks': {
                    m_name: {
                        'A': answers['A'][f'mark {m_idx}'][n],
                        'B': answers['B'][f'mark {m_idx}'][n],
                        'soft': cl.soft_mark(
                            answers['A'][f'mark {m_idx}'][n],
                            answers['B'][f'mark {m_idx}'][n],
                        ),
                    }
                    for m_idx, m_name in enumerate(mark_names, 1)
                },
            }
            out_f.write(json.dumps(line_obj, ensure_ascii=False, allow_nan=False) + '\n')
        out_f.flush()
        os.fsync(out_f.fileno())
    os.chmod(table_part, 0o600)
    os.replace(table_part, table_path)
    table_sha = _sha256_file(table_path)

    report_obj = {
        'row': 'MV-67-step2',
        'decision': 'D-112',
        'version': 'v3',
        'basis': (
            'LLM-built, unaudited until D-023 clean-room audit; zero expert/operator judgment; '
            'decides nothing for MV-33/MV-43/MV-44'
        ),
        'generated_at': _utc_now(),
        'freeze_sha256': hashes,
        'table_sha256': table_sha,
        'population': {
            'sentences': n_total,
            'documents': n_docs,
            'areas': len(set(areas)),
            'sections': len(set(sections.keys)),
            'bootstrap_resamples': resamples,
            'bootstrap_seed': seed,
            'bootstrap_unit': 'whole_document',
            'bootstrap_ci': ci_level,
        },
        'overall_role_kappa': {
            'kappa': round(overall_k, 4) if overall_k is not None else None,
            'kappa_ci_95': overall_ci,
            'bootstrap_left_out': overall_left_out,
            'n_both': n_both_roles,
        },
        'outside': outside_report,
        'roles': roles_report,
        'roles_passing_kappa': sum(1 for r in roles_report if r['holds_kappa']),
        'marks': marks_report,
        'marks_passing_kappa': sum(1 for m in marks_report if m['holds_kappa']),
        'boosted_vs_evaluative': boosted_eval,
        'relabel': {
            'summary': relabel_summary,
            'tasks': relabel_tasks,
        },
        'confusion': {
            'labels': all_role_labels,
            'matrix': [[int(x) for x in row] for row in total_conf.tolist()],
            'top_pairs': pairs_list[:15],
        },
        'requests': req_stats,
    }

    report_path = run_dir / 'report.json'
    report_sha = _atomic_write_text(report_path, json.dumps(report_obj, indent=2, ensure_ascii=False) + '\n')
    report_obj['report_sha256'] = report_sha
    return report_obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='MV-67 Step 2 (D-112 v3): dual-card local labelling and report.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_label = sub.add_parser('label', help='Run resumable local labelling for Reader A (c0) or Reader B (c2).')
    p_label.add_argument('reader', choices=('A', 'B'))
    p_label.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_label.add_argument('--base-url', type=str, default=None)
    p_label.add_argument('--env-file', type=Path, default=None)

    p_report = sub.add_parser('report', help='Compute kappa, outside, bootstrap CIs, confusion, and table.jsonl.')
    p_report.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)

    args = parser.parse_args(argv)
    if args.cmd == 'label':
        res = label_reader(args.reader, args.out, base_url=args.base_url, env_file=args.env_file)
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if (res['errors'] == 0 and res['partial'] == 0) else 2
    else:
        res = run_report(args.out)
        summary = {
            'row': res['row'],
            'report_sha256': res['report_sha256'],
            'table_sha256': res['table_sha256'],
            'population': res['population'],
            'overall_role_kappa': res['overall_role_kappa'],
            'outside': res['outside'],
            'roles_passing_kappa': res['roles_passing_kappa'],
            'marks_passing_kappa': res['marks_passing_kappa'],
            'relabel_summary': res['relabel']['summary'],
            'requests': {
                r: {
                    'ok': res['requests'][r]['ok'],
                    'partial': res['requests'][r]['partial'],
                    'errors': res['requests'][r]['errors'],
                    'cut_count': res['requests'][r]['cut_count'],
                    'max_prompt_bytes': res['requests'][r]['max_prompt_bytes'],
                    'max_prompt_tokens': res['requests'][r]['max_prompt_tokens'],
                    'lease_ids': res['requests'][r]['lease_ids'],
                }
                for r in ('A', 'B')
            },
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
