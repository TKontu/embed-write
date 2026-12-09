"""ZP-13: can a local GPU model read the zones as well as the two cloud readers (row ZP-13 of
docs/todo-09-corpus.md, frozen criteria, D-034; D-058; D-019).

The row is the specification. This module reads ZP-01's paragraphs and stored cloud labels (no cloud call), sends
ZP-01's prompt, window by window, to one model served on a GPU behind an OpenAI-compatible endpoint (loopback, or the
operator's gateway 192.168.0.94:9292), and compares. Everything a reader produces is LLM-built; no expert judges.

Callers, its own command line (unwired by design otherwise)::

    python -m experiments.zone_reader_local preflight --base URL [--alias A] [--env-file F]
    python -m experiments.zone_reader_local freeze --root ROOT --base URL --alias A --size S --quantisation Q --card C
    python -m experiments.zone_reader_local label  --root ROOT --base URL [--env-file F]
    python -m experiments.zone_reader_local read   --root ROOT

``ROOT`` is the private output folder; output goes to ``ROOT/moves/zp13-r313`` (private). ZP-01's labels are rebuilt
by ``zone_probe._setup`` and ``collect_labels`` with ``zone_context.check_inputs``' hash checks (as
``zone_flag._real_data``). Reused unchanged: ``zone_probe`` (windows, ``window_prompt``, ``draw_order``,
``section_views``), ``moves_zones`` (``chunks``, ``parse_labels``, ``_log``), ``moves_inventory.kappa``,
``network_guard`` (``check_url``, ``NetworkPolicy.allow_remote``), ``preregistration.require_confirmed``.

Points the row leaves open, fixed here (deciding nothing beyond the row):

1. Port: the gateway host must be on port 9292; a loopback endpoint may use any port (the row's fake endpoint).
2. The key is read from ``LOCAL_LLM_API_KEY`` in the environment, else from ``--env-file`` (default the checkout's
   ``.env``); it is sent only to the gateway; the loopback endpoint gets no ``Authorization`` header. Without a key,
   ``preflight``'s GETs go to the gateway unauthenticated (it reports "no key") and no chat request is ever made.
3. llama-swap's ``/running`` is read at the endpoint's root (the base URL without a trailing ``/v1``). The alias is
   "loaded" only when it is listed there with ``state`` exactly ``ready`` AND listed by ``GET /v1/models``; any other
   answer (an error status, not JSON, no ``running`` list) is "unreadable" and nothing is sent.
4. A redirect is no attempt (as a connection error): ``label`` stops. A 200 reply that is not JSON or has no
   ``choices`` is a reply received that does not parse: a failed attempt. Failed attempts are sent back to back.
5. An attempt line is written only after a reply is received; a request with no reply is no attempt, so a job is
   continued at the attempt after its last logged reply. No reply text is logged, only labels and counts.
6. ``freeze`` also records the endpoint base URL; ``label`` refuses when called with another base. On the gateway the
   run record must carry a nonblank ``opt_in`` (the citation of the operator's ``local-reader-access`` answer).
7. The 95 % interval of each single kappa (beside) is taken over the resamples in which that kappa is a number; G's
   over the resamples in which all three are. Interval ends are compared with -0.10 unrounded; only the unanswered
   share is rounded to 9 places (as the row says).
8. "Seconds per paragraph" is the total seconds of all attempts divided by the 2,500 paragraphs; "per call" by calls.

The widened row (D-062) amends the loaded check, in code:

9. Card rule. A model's card is its alias prefix ``cN.``; an alias with no such prefix (for example a ``-split``
   variant) may span cards. An alias naming any card but ``c0``, or containing ``split``, is refused before any
   request (preflight, freeze, every chat). Besides "loaded" (point 3), an alias on ``c0`` that ``/v1/models`` lists
   is "card free" when no ``/running`` entry, in any state, is on ``c0`` or has no card prefix; then the alias may be
   requested (preflight's fixed prompt, or ``label``), which loads ``c0`` only. Anything on ``c0`` (including the
   alias itself while not ``ready``) is "not loaded": nothing is sent, the lane waits. Nothing is evicted.

The amendment D-063 (repair A201):

10. Part Z's kill: ``read`` computes kappa(L, agreed) on the agreed paragraphs the local model answered; under 0.40
    unrounded, "the local reader fails on zones" comes first in the reading, before the row's own reading, which is
    still given. When that kappa is not a number (no agreed paragraph answered, or one label only) the kill is
    "not computable" and decides nothing; the row's reading stands alone.
11. ``/running`` is read before every chat request (one ``loaded()`` call each time); a state that is neither
    "loaded" nor "card free" stops the run as waiting, nothing more is sent and nothing is logged for the job in
    flight.
12. The request body carries ``presence_penalty`` 0 (the gateway's server default is 1.5); it is a frozen setting.
13. Alias rule: only an alias beginning exactly ``c0.`` and not containing "split" (any case) passes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np

from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments import zone_probe as zp
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

GATE = 'zone_reader_local'
ROW = 'ZP-13'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HOST, PORT = '192.168.0.94', 9292
TIMEOUT = 300
MAX_TOKENS = 4096  # ZP-01's MiniMax setting
CHUNK = zp.LIMITS['minimax']
ATTEMPTS = mz.ATTEMPTS
OTHER = zp.OTHER
SEED, DRAWS = 91000003, 2000
MARGIN = 0.10
UNANSWERED_MAX = 0.10
COUNTS = {'covered': 2500, 'both': 2441, 'agreed': 1622}
OUT = Path('moves') / 'zp13-r313'
LOG = 'label.jsonl'
KEY_NAME = 'LOCAL_LLM_API_KEY'
PREFLIGHT_PROMPT = 'Reply with the single word: ready'
GPU_BASIS = ('that the model runs on a GPU rests on the operator\'s naming of the alias or card; an '
             'OpenAI-compatible endpoint does not report it')
READINGS = ('the local model does not answer steadily on zones',
            'the local model agrees with each cloud reader about as well as they agree with each other',
            'the local model agrees with the cloud readers less than they agree with each other',
            'cannot tell at this size')
KILL = 'the local reader fails on zones'
KILL_MIN = 0.40
KILL_RULE = ('kappa(L, agreed) on the agreed paragraphs the local model answered under 0.40 (unrounded) reads "the '
             'local reader fails on zones", first, before the row\'s reading; not a number: "not computable", '
             'deciding nothing (D-063)')
PRESENCE_PENALTY = 0
HYBRID_LIMIT = ('the gateway serves the alias as Q8_0 GGUF with the token embeddings and the expert weights of blocks '
                '18 to 39 on CPU and the rest on card c0; the planner reads D-019 as met on the operator\'s naming of '
                'the alias (D-063, beside D-062); seconds per paragraph and per call describe this hybrid '
                'configuration, not a model wholly on a GPU')
LIMITS_TEXT = [
    'decided on the paragraphs all three readers answered (the planner\'s choice)',
    'agreement between LLM readers, not correctness: no expert judged any zone; agreed labels are where two cloud '
    'models coincide',
    '"about as well" is a margin of 0.10 in kappa, the planner\'s',
    'one model, one prompt written for the cloud readers, one pass, one corpus; another model may read otherwise',
    'the cloud readers\' labels are those of 2026-12-07 and are not re-read',
    'the flag of ZP-05 to ZP-12 is not recomputed on the local labels here',
    'few documents per kind; percentile intervals narrower than nominal',
    HYBRID_LIMIT,
]
_THINK = re.compile(r'(?:<think>.*?(?:</think>|\Z))|(?:\A.*?</think>)', re.IGNORECASE | re.DOTALL)  # trial_provider's


CARD = 'c0'
_CARD = re.compile(r'^(c\d+)\.')


def card_of(model):
    """The card an alias names (``c0.x`` -> ``c0``), or None when it names none (point 9)."""
    m = _CARD.match(model or '') if isinstance(model, str) else None
    return m.group(1) if m else None


def check_alias(alias: str) -> str:
    """Points 9 and 13 (D-063): only an alias beginning exactly ``c0.`` and not containing "split" (any case)."""
    if not isinstance(alias, str) or not alias.startswith(CARD + '.') or 'split' in alias.lower():
        raise SystemExit(f'refused: alias {alias!r} is on another card or a split variant; only {CARD} aliases')
    return alias


class EndpointDown(Exception):
    """A connection error, timeout, HTTP error status or redirect: no attempt."""


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- endpoint, key, transport -------------------------------------------------------------------------------------

def endpoint(base: str) -> dict:
    """The host rule (loopback, or HOST) by ``check_url`` under ``allow_remote([HOST])``, and the port rule."""
    try:
        check_url(base, NetworkPolicy.allow_remote([HOST]))
        parts = urlsplit(base.strip())
        port = parts.port or (443 if parts.scheme.lower() == 'https' else 80)
    except (NetworkGuardError, ValueError) as exc:
        raise SystemExit(f'refused: {exc}') from None
    if parts.scheme.lower() not in ('http', 'https'):
        raise SystemExit('refused: scheme must be http or https')
    host = (parts.hostname or '').lower().rstrip('.')  # check_url's normal form
    gateway = host == HOST
    if gateway and port != PORT:
        raise SystemExit(f'refused: the gateway is served on port {PORT} only')
    root = base.strip().rstrip('/')
    root = root[:-3] if root.endswith('/v1') else root
    return {'base': base.strip().rstrip('/'), 'root': root, 'host': host, 'port': port, 'gateway': gateway}


def read_key(env_file=None):
    """The gateway key, or None; never printed or logged."""
    value = os.environ.get(KEY_NAME)
    path = Path(env_file) if env_file else REPO / '.env'
    if value is None and path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            k, sep, raw = line.strip().removeprefix('export ').partition('=')
            if sep and k.strip() == KEY_NAME:
                value = raw.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
                    value = value[1:-1]
                break
    if not value or not value.strip() or any(c.isspace() for c in value) or not value.isascii():
        return None
    return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise EndpointDown('redirect refused')


class Client:
    """One endpoint: GETs and the chat call. No proxy, no redirect; the key only to the gateway."""

    def __init__(self, base: str, env_file=None, timeout=None):
        self.ep = endpoint(base)
        self.key = read_key(env_file) if self.ep['gateway'] else None
        self.timeout = TIMEOUT if timeout is None else timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _open(self, url, data=None):
        check_url(url, NetworkPolicy.allow_remote([HOST]))
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer ' + self.key
        req = urllib.request.Request(url, data=data, headers=headers, method='POST' if data else 'GET')
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return resp.status, resp.read()
        except EndpointDown:
            raise
        except urllib.error.HTTPError as exc:
            raise EndpointDown(f'http {exc.code}') from None
        except Exception as exc:  # connection refused, reset, timeout
            kind = 'timeout' if 'timed out' in str(exc).lower() or isinstance(exc, TimeoutError) else 'connection'
            raise EndpointDown(kind) from None

    def get_json(self, path: str):
        """(status, parsed JSON or None) of GET root+path."""
        status, raw = self._open(self.ep['root'] + path)
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, None

    def chat(self, alias: str, prompt: str) -> dict:
        """``prelabel.local_model``'s body plus ``max_tokens``. Raises EndpointDown when no reply is received;
        else {'text' (think removed) or None, 'cut', 'model', 'seconds'}."""
        check_alias(alias)
        if self.ep['gateway'] and not self.key:
            raise SystemExit(f'refused: no {KEY_NAME}; no request to the gateway')
        body = json.dumps({'model': alias, 'temperature': 0, 'max_tokens': MAX_TOKENS,
                           'presence_penalty': PRESENCE_PENALTY, 'messages': [{'role': 'user', 'content': prompt}]}).encode()
        t0 = time.monotonic()
        _, raw = self._open(self.ep['base'] + '/chat/completions', body)
        sec = time.monotonic() - t0
        try:
            data = json.loads(raw)
            choice = data['choices'][0]
            content = choice['message']['content']
            if not isinstance(content, str):
                raise ValueError
        except (ValueError, KeyError, IndexError, TypeError):
            return {'text': None, 'cut': False, 'model': None, 'seconds': sec}
        text = _THINK.sub('', content).strip()
        if self.key:
            text = text.replace(self.key, '[REDACTED]')
        model = data.get('model') if isinstance(data.get('model'), str) else None
        return {'text': text, 'cut': choice.get('finish_reason') == 'length', 'model': model, 'seconds': sec}


def loaded(client: Client, alias: str) -> tuple[str, dict]:
    """('loaded' | 'card free' | 'not loaded' | 'unreadable', what the endpoint said), GETs only (points 3, 9)."""
    seen = {}
    try:
        st, m = client.get_json('/v1/models')
        ids = [x.get('id') for x in m.get('data', [])] if isinstance(m, dict) and isinstance(m.get('data'), list) \
            else None
        seen['models'] = {'status': st, 'ids': ids}
    except EndpointDown as exc:
        seen['models'] = {'error': str(exc)}
        ids = None
    try:
        st, r = client.get_json('/running')
        run = r.get('running') if isinstance(r, dict) else None
        if isinstance(run, list) and all(isinstance(x, dict) for x in run):
            seen['running'] = {'status': st, 'running': [{'model': x.get('model'), 'state': x.get('state')}
                                                         for x in run]}
        else:
            seen['running'] = {'status': st, 'unreadable': True}
            run = None
    except EndpointDown as exc:
        seen['running'] = {'error': str(exc)}
        run = None
    if run is None or ids is None:
        return 'unreadable', seen
    ok = alias in ids and any(x.get('model') == alias and x.get('state') == 'ready' for x in run)
    if ok:
        return 'loaded', seen
    free = card_of(alias) == CARD and alias in ids and not any(card_of(x.get('model')) in (CARD, None) for x in run)
    return ('card free' if free else 'not loaded'), seen


SENDABLE = ('loaded', 'card free')


def preflight(base: str, alias=None, env_file=None) -> dict:
    """Lists the models and the loaded state (GETs only); only when ``alias`` is reported loaded sends the one fixed
    synthetic prompt and records the answer time. No corpus text, ever."""
    if alias:
        check_alias(alias)
    c = Client(base, env_file)
    rep = {'endpoint': {k: c.ep[k] for k in ('base', 'host', 'port', 'gateway')}, 'alias': alias,
           'key': ('present' if c.key else 'absent') if c.ep['gateway'] else 'not used', 'chat': None}
    state, seen = loaded(c, alias or '')
    rep.update(seen)
    rep['loaded'] = state if alias else ('unreadable' if state == 'unreadable' else 'no alias named')
    if not alias:
        rep['outcome'] = 'waiting: no alias named for this project; no chat request sent'
    elif state not in SENDABLE:
        rep['outcome'] = f'waiting: alias {state}; no chat request sent'
    elif c.ep['gateway'] and not c.key:
        rep['outcome'] = f'waiting: no {KEY_NAME}; no chat request sent'
    else:
        try:
            r = c.chat(alias, PREFLIGHT_PROMPT)
            rep['chat'] = {'seconds': float(r['seconds']), 'answered': bool(r['text']), 'model': r['model'],
                           'cut': r['cut']}
            rep['outcome'] = 'answering' if r['text'] else 'waiting: empty answer'
        except EndpointDown as exc:
            rep['chat'] = {'error': str(exc)}
            rep['outcome'] = f'waiting: {exc}'
    return rep


# --- ZP-01's paragraphs and labels --------------------------------------------------------------------------------

def check_counts(labels, both, agreed, want=COUNTS):
    have = {'covered': [len(labels[p]) for p in zp.MODELS], 'both': len(both), 'agreed': len(agreed)}
    if have['covered'] != [want['covered']] * len(zp.MODELS) or have['both'] != want['both'] or \
            have['agreed'] != want['agreed']:
        raise SystemExit(f'stopped: ZP-01 counts {have} differ from {want}')


def zp01_data(root, views=False) -> dict:
    """ZP-01's windows, order, zones and cloud labels, hash-checked (as ``zone_flag._real_data``)."""
    from experiments import zone_context as zc
    record, _ = zc.load_record()
    paths = zc.check_inputs(record, root)
    zout = paths['zp01 freeze.json'].parent
    f, _rec, zpaths, zsrc, secs, drawn, wins = zp._setup(root, zout)
    got = zp.collect_labels(zout, wins)
    order = zp.draw_order(drawn)
    both, agreed = zc.agreed_of(got, order)
    check_counts(got, both, agreed)
    data = {'wins': wins, 'zones': list(zsrc['zones']), 'rendered': zsrc['rendered'], 'order': order,
            'labels': got, 'area_of': mz.areas_of(zpaths['frame.jsonl']),
            'inputs_sha256': {k: v['sha256'] for k, v in record['inputs'].items() if isinstance(v, dict)}}
    if views:
        data['views'] = zp.section_views(zpaths['converted_sources'], zpaths['frame.jsonl'], secs, drawn)
    return data


def jobs_of(wins) -> list:
    """Per window in ZP-01's order, one job per chunk of ``mz.chunks(len(drawn), CHUNK)``."""
    return [{'key': f'zp13:{k[0]}#{k[1]}:{wi}:{c[0]}', 'section': (k[0], k[1], wi), 'chunk': c}
            for k, wi, w in wins for c in mz.chunks(len(w['drawn']), CHUNK)]


def _window(data, j):
    d, s, wi = j['section']
    return next(w for k, i, w in data['wins'] if k == (d, s) and i == wi)


def job_prompt(data, j) -> str:
    d, s, _ = j['section']
    return zp.window_prompt(data['views'][(d, s)], _window(data, j), j['chunk'], data['rendered'])


def logged(out) -> dict:
    """{job key: {'outcome': labels or None, 'attempts': replies received}} from the log."""
    st = {}
    for r in mz._log(Path(out) / LOG):
        s = st.setdefault(r.get('key'), {'outcome': None, 'attempts': 0})
        if r.get('event') == 'outcome':
            s['outcome'] = r['labels']
        elif r.get('event') == 'attempt':
            s['attempts'] = max(s['attempts'], int(r['attempt']))
    return st


def local_labels(out, data) -> dict:
    got = {}
    for r in mz._log(Path(out) / LOG):
        if r.get('event') == 'outcome':
            w = _window(data, {'section': tuple(r['section'])})
            a, b = r['chunk']
            for j, lab in zip(range(a, b), r['labels']):
                got[((r['section'][0], r['section'][1]), w['drawn'][j])] = lab
    return got


# --- freeze, record, label ----------------------------------------------------------------------------------------

def _settings(base) -> dict:
    ep = endpoint(base)
    return {'module_sha256': sha256(Path(__file__).resolve()), 'base': ep['base'], 'host': ep['host'],
            'port': ep['port'], 'timeout': TIMEOUT, 'max_tokens': MAX_TOKENS, 'temperature': 0,
            'presence_penalty': PRESENCE_PENALTY, 'preflight_prompt': PREFLIGHT_PROMPT, 'chunk': CHUNK, 'attempts': ATTEMPTS}


def freeze(out, base, alias, size, quantisation, card, root=None, data=None) -> dict:
    """Once: settings, model and ZP-01's input hashes. No request is made."""
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; once only')
    if not all(isinstance(x, str) and x.strip() for x in (alias, size, quantisation, card)):
        raise SystemExit('refused: alias, size, quantisation and card must be named')
    check_alias(alias)
    data = data if data is not None else zp01_data(root)
    f = {'row': ROW, **_settings(base),
         'model': {'alias': alias, 'size': size, 'quantisation': quantisation, 'card': card, 'gpu_basis': GPU_BASIS},
         'jobs': len(jobs_of(data['wins'])), 'paragraphs': len(data['order']),
         'zp01_inputs_sha256': data['inputs_sha256'], 'at': mz._now()}
    mz._write(out, 'freeze.json', f)
    return f


def _frozen(out, base=None, record_root=None) -> dict:
    from experiments import preregistration
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    f = mz._load(out, 'freeze.json')
    want = _settings(base if base is not None else f.get('base'))
    bad = [k for k, v in want.items() if f.get(k) != v]
    if bad:
        raise SystemExit(f'refused: frozen settings differ: {bad}')
    try:
        rec = preregistration.require_confirmed(GATE, root=Path(record_root or HERE / 'preregistration'))
    except preregistration.PreregistrationError as exc:
        raise SystemExit(f'refused: {exc}') from None
    if rec.get('freeze_sha256') != sha256(out / 'freeze.json'):
        raise SystemExit('refused: the run record does not carry freeze.json\'s sha256')
    if f['host'] == HOST and not (isinstance(rec.get('opt_in'), str) and rec['opt_in'].strip()):
        raise SystemExit('refused: the run record cites no operator opt-in (local-reader-access)')
    return f


def label(out, base, root=None, record_root=None, data=None, env_file=None) -> dict:
    """One pass, one request at a time; continues from its log; stops at once (no outcome) when no reply comes.

    ``/running`` is read (one ``loaded()`` call) before every chat request; a state that is neither "loaded" nor
    "card free" stops the run as waiting, with nothing logged for the job in flight (point 11). Limit: a race remains
    between that GET and the request; another model taking c0 in that gap is not seen before the request is sent."""
    out = Path(out)
    f = _frozen(out, base, record_root)
    alias = f['model']['alias']
    data = data if data is not None else zp01_data(root, views=True)
    jobs = jobs_of(data['wins'])
    st = logged(out)
    todo = [j for j in jobs if (st.get(j['key']) or {}).get('outcome') is None]
    if not todo:
        return {'jobs': len(jobs), 'sent': 0, 'done': True}
    c = Client(base, env_file)
    check_alias(alias)
    names = [z for z in data['zones'] if z != OTHER]
    sent = 0
    with (out / LOG).open('a', encoding='utf-8') as fh:
        def write(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()
        for j in todo:
            n = j['chunk'][1] - j['chunk'][0]
            a = (st.get(j['key']) or {}).get('attempts', 0)
            prompt = job_prompt(data, j)
            labels = [None] * n
            while a < ATTEMPTS:
                state, _ = loaded(c, alias)
                if state not in SENDABLE:
                    raise SystemExit(f'stopped: alias {state}; no outcome for {j["key"]}; waiting')
                try:
                    r = c.chat(alias, prompt)
                except EndpointDown as exc:
                    raise SystemExit(f'stopped: {exc}; no outcome for {j["key"]}; waiting') from None
                sent += 1
                a += 1
                got = mz.parse_labels(r['text'], n, names) if r['text'] and not r['cut'] else [None] * n
                ok = all(x is not None for x in got)
                write({'event': 'attempt', 'key': j['key'], 'attempt': a, 'parsed': ok, 'cut': r['cut'],
                       'seconds': r['seconds'], 'model': r['model'], 'at': mz._now()})
                if ok:
                    labels = got
                    break
            write({'event': 'outcome', 'key': j['key'], 'section': list(j['section']), 'chunk': list(j['chunk']),
                   'labels': labels, 'attempts': a})
    return {'jobs': len(jobs), 'sent': sent, 'done': True}


# --- figures and the reading --------------------------------------------------------------------------------------

def _kappas(L, M, D, w=None):
    return [mi.kappa(L, M, w), mi.kappa(L, D, w), mi.kappa(M, D, w)]


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def figures(order, M, D, L, draws=DRAWS) -> dict:
    """The three kappas and G on the paragraphs all three answered; document resamples (point 7)."""
    three = [x for x in order if M.get(x) is not None and D.get(x) is not None and L.get(x) is not None]
    if not three:
        raise SystemExit('stopped: no paragraph all three readers answered')
    l, m, d = ([X[x] for x in three] for X in (L, M, D))
    k = _kappas(l, m, d)
    if any(_nan(v) for v in k):
        raise SystemExit('stopped: a point kappa is not a number')
    G = min(k[0], k[1]) - k[2]
    docs = sorted({x[0][0] for x in three})
    pos = {dd: i for i, dd in enumerate(docs)}
    of = np.array([pos[x[0][0]] for x in three])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(docs), size=(draws, len(docs)))
    each, Gs, left = [[], [], []], [], 0
    for row in idx:
        w = np.bincount(row, minlength=len(docs)).astype(float)[of]
        kk = _kappas(l, m, d, w)
        for i, v in enumerate(kk):
            if not _nan(v):
                each[i].append(v)
        if any(_nan(v) for v in kk):
            left += 1
            continue
        Gs.append(min(kk[0], kk[1]) - kk[2])
    q = (lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])] if v else [None, None])
    names = ('L,M', 'L,D', 'M,D')
    return {'three_answered': len(three), 'n_docs': len(docs), 'kappa': dict(zip(names, k)),
            'kappa_interval': {n: q(e) for n, e in zip(names, each)},
            'kappa_resamples_kept': {n: len(e) for n, e in zip(names, each)},
            'G': G, 'G_interval': q(Gs), 'resamples': draws, 'resamples_left_out': left}


def reading_rule(unanswered: float, lo, hi) -> str:
    if round(unanswered, 9) > UNANSWERED_MAX:
        return READINGS[0]
    if lo is not None and lo > -MARGIN:
        return READINGS[1]
    if hi is not None and hi < -MARGIN:
        return READINGS[2]
    return READINGS[3]


def kill_outcome(kappa) -> str:
    """Point 10: the kill on kappa(L, agreed), unrounded."""
    if _nan(kappa):
        return 'not computable'
    return KILL if kappa < KILL_MIN else 'not killed'


def reading_with_kill(kappa, row_reading) -> list:
    """The kill first when it fires, then the row's own reading, which is always given."""
    return ([KILL] if kill_outcome(kappa) == KILL else []) + [row_reading]


def beside_agreed(agreed, L, zones, area_of) -> dict:
    """On the agreed paragraphs the local model answered: kappa and equal share against the agreed zone, the 7 by 7
    table (rows local, columns agreed) and kappa per kind."""
    Z = [z for z in zones if z != OTHER] + [OTHER]
    use = [(x, z) for x, z in agreed if L.get(x) is not None]
    t = [[0] * len(Z) for _ in Z]
    for x, z in use:
        t[Z.index(L[x])][Z.index(z)] += 1
    k = mi.kappa([L[x] for x, _ in use], [z for _, z in use]) if use else float('nan')
    per = {}
    for kind in sorted({area_of[x[0][0]] for x, _ in use}):
        sub = [(x, z) for x, z in use if area_of[x[0][0]] == kind]
        v = mi.kappa([L[x] for x, _ in sub], [z for _, z in sub])
        per[kind] = None if _nan(v) else v
    return {'n': len(use), 'left_out': len(agreed) - len(use), 'kappa': None if _nan(k) else k,
            'equal_share': (sum(L[x] == z for x, z in use) / len(use)) if use else None,
            'table': {'rows': Z, 'columns': Z, 'counts': t}, 'kappa_per_kind': per}


def read(out, root=None, record_root=None, data=None, draws=DRAWS) -> dict:
    """Once, after every job has an outcome. No request is made."""
    out = Path(out)
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists; once only')
    f = _frozen(out, None, record_root)
    data = data if data is not None else zp01_data(root)
    st = logged(out)
    if any((st.get(j['key']) or {}).get('outcome') is None for j in jobs_of(data['wins'])):
        raise SystemExit('refused: a job has no outcome')
    L = local_labels(out, data)
    M, D = data['labels']['minimax'], data['labels']['deepseek']
    order = data['order']
    unanswered = sum(L.get(x) is None for x in order) / len(order)
    fig = figures(order, M, D, L, draws)
    agreed = [(x, M[x]) for x in order if M.get(x) is not None and M.get(x) == D.get(x)]
    att = [r for r in mz._log(out / LOG) if r.get('event') == 'attempt']
    secs = sum(float(r['seconds']) for r in att)
    reported = sorted({r['model'] for r in att if r.get('model')})
    beside = beside_agreed(agreed, L, data['zones'], data['area_of'])
    row_reading = reading_rule(unanswered, *fig['G_interval'])
    res = {'row': ROW,
           'kill': {'rule': KILL_RULE, 'kappa': beside['kappa'], 'outcome': kill_outcome(beside['kappa'])},
           'reading': reading_with_kill(beside['kappa'], row_reading), 'row_reading': row_reading,
           'unanswered_share': round(unanswered, 9), 'paragraphs': len(order), **fig,
           'beside': beside,
           'calls': len(att), 'retries': len(att) - len(jobs_of(data['wins'])),
           'seconds_per_paragraph': secs / len(order), 'seconds_per_call': secs / len(att) if att else None,
           'model': {**f['model'], 'reported_by_endpoint': reported},
           'freeze_sha256': sha256(out / 'freeze.json'), 'limits': LIMITS_TEXT,
           'built_by': 'LLM-built labels; no expert judgment'}
    mz._write(out, 'results.json', res)
    return {'results': json.loads((out / 'results.json').read_text(encoding='utf-8')),
            'sha256': sha256(out / 'results.json')}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.zone_reader_local')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('preflight')
    p.add_argument('--base', required=True)
    p.add_argument('--alias')
    p.add_argument('--env-file')
    p = sub.add_parser('freeze')
    for a in ('--root', '--base', '--alias', '--size', '--quantisation', '--card'):
        p.add_argument(a, required=True)
    p = sub.add_parser('label')
    p.add_argument('--root', required=True)
    p.add_argument('--base', required=True)
    p.add_argument('--env-file')
    p = sub.add_parser('read')
    p.add_argument('--root', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'preflight':
        got = preflight(a.base, a.alias, a.env_file)
    elif a.cmd == 'freeze':
        got = freeze(Path(a.root) / OUT, a.base, a.alias, a.size, a.quantisation, a.card, root=a.root)
    elif a.cmd == 'label':
        got = label(Path(a.root) / OUT, a.base, root=a.root, env_file=a.env_file)
    else:
        got = read(Path(a.root) / OUT, root=a.root)
        got = {'reading': got['results']['reading'], 'results_sha256': got['sha256']}
    print(json.dumps(got, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
