"""BM-04: do the project's role instruments recover human labels on public data (row BM-04 of
docs/todo-08-evaluation.md, re-scoped and frozen by D-067; D-034; D-019; D-062 to D-064).

The row is the specification. Data: CSAbstruct (Cohan et al. 2019), three public files fetched once into the
gitignored ``output/public/csabstruct/``. Part P (``probe``): the project's probe on BGE-M3 sentence vectors against
position and length, no model call. Part L (``label``, ``read``): the local reader on the operator's gateway, under
ZP-13's client and card rule, against the human labels. Everything a reader produces is LLM-built; no expert or
operator judges anything here.

Callers, its own command line (unwired by design: BM-04 is a component check, no product path)::

    python -m experiments.public_roles fetch  [--out DIR]
    python -m experiments.public_roles count  [--out DIR]
    python -m experiments.public_roles freeze [--out DIR] --base URL --alias A [--model-dir D]
    python -m experiments.public_roles probe  [--out DIR] [--model-dir D]
    python -m experiments.public_roles label  [--out DIR] --base URL [--env-file F]
    python -m experiments.public_roles read   [--out DIR]

Reused unchanged: ``zone_reader_local`` (``Client``, ``loaded``, ``SENDABLE``, ``check_alias``, ``read_key`` through
``Client``, ``endpoint``, ``EndpointDown``, ``ATTEMPTS``), ``moves_zones.parse_labels``, ``zone_probe.fit_predict``,
``placement_recovery._fit_softmax``, ``moves_inventory.kappa``, ``epistemic_corpus`` (``bge_m3``, ``vectors``),
``service.network_guard`` (``check_url``, ``NetworkPolicy.allow_remote``), ``preregistration.require_confirmed``.

Points the row leaves open, fixed here (deciding nothing beyond the row):

1. Label definitions: neither the paper (arXiv 1909.04054v2, section 3.3) nor the repository README defines the five
   labels, so the prompt names them alone (the row's fallback); the record says so.
2. The training cross-entropy at step 400 is that of ``_fit_softmax`` with ``fit_predict``'s settings and
   standardisation, refitted to read its weights (the same deterministic fit ``fit_predict`` makes).
3. The log of ``label`` is ``reader/label.jsonl``: a ``sent`` line before each chat request, an ``attempt`` line per
   reply received, an ``outcome`` line per job; a job continues at the attempt after its last reply. The invented
   abstract's request has the key ``invented``. ``reader/done.json`` marks completion; with it a second run is
   refused, and ``reader/running.lock`` refuses a concurrent one.
4. ``read`` needs ``probe.json`` (the frozen B and C predictions) for kappa(L, B) and kappa(L, C).
5. Interval draws index test abstracts in file order (0..225); a sentence's weight is its abstract's draw count.

Memory (an untested bound): ``probe`` encodes the train and test splits only, 12,682 sentences (11,333 + 1,349), in
batches (``epistemic_corpus.vectors``), into 12,682 x 1,024 float32 (about 52 MB); centring makes float64 copies
(about 104 MB) and the float32 block is then dropped; arm C stacks the 45 arm-A columns beside them in float64 (about
109 MB) and ``fit_predict`` standardises each arm into a further float64 copy (about 100 MB each for B and C).
Rough peak some 400 to 500 MB of arrays, beside the BGE-M3 ONNX session itself (its weights, about 2.3 GB on disk).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

import numpy as np

from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments import placement_recovery as plr
from experiments import zone_probe as zp
from experiments import zone_reader_local as zrl
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

GATE = 'public_roles'
ROW = 'BM-04'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = Path('/work/embed-write/output/public/csabstruct')
MODEL_DIR = Path('~/.cache/embed-write/models/bge-m3').expanduser()
ENCODER_FILES = ('model.onnx', 'model.onnx.data', 'tokenizer.json')
FETCH_HOST = 'raw.githubusercontent.com'
SPLITS = ('train', 'dev', 'test')
URLS = {s: f'https://{FETCH_HOST}/allenai/sequential_sentence_classification/master/data/CSAbstruct/{s}.jsonl'
        for s in SPLITS}
SHA256 = {'train': '0d184597fc87640e0a51d439ed3e3ccff68a28125da6151a3e86005b202829b1',
          'dev': '37d8fc9a932516b290afacd4d294111141ce31c503260de8be145bd4b28d62f5',
          'test': 'de6dfac6e8efed842b45764b1b1c551d72d14da849022544bba95a8a1dcc09cc'}
LABELS = ['background', 'objective', 'method', 'result', 'other']


def _c(a, s, *labs):
    return {'abstracts': a, 'sentences': s, 'labels': dict(zip(LABELS, labs))}


COUNTS = {'train': _c(1668, 11333, 3615, 1325, 3621, 2422, 350),
          'dev': _c(295, 2026, 681, 244, 624, 410, 67),
          'test': _c(226, 1349, 493, 155, 421, 219, 61)}
JOBS = 226
ALIAS = 'c0.qwen4-35b-a3b-iq4'
ATTEMPTS = zrl.ATTEMPTS
CAP = 700
SEEDS = {'probe_boot': 91000101, 'curve': 91000102, 'reader_boot': 91000103}
DRAWS = 2000
CURVE = (800, 1622, 3200, 6400)
REFIT = {'lr': 0.05, 'iters': 4000}
FIT_TOL = 0.03
LOG = 'label.jsonl'
UNANSWERED_MAX = 0.10
READ_P = ('the probe carries role on human labels', 'the probe does not recover the human label',
          'on abstracts the vectors add nothing to position and length', 'not decided')
UNSTABLE = "not decided: the probe's fit is unstable"
READ_L = ('the reader did not answer', 'the local reader gives the human label',
          'the local reader fails where human labels exist', 'not decided')
DEFINITIONS_SOURCE = ('none published: Cohan et al. 2019 (arXiv 1909.04054v2, section 3.3) list the five categories '
                      'without definitions and the repository README gives none; the label names stand alone')
PROMPT = ('Below are the sentences of one scientific abstract, numbered. Give each sentence exactly one rhetorical '
          'role, chosen from this list:\n'
          'background\nobjective\nmethod\nresult\nother\n\n'
          'Reply with one line per sentence, in the form "<number>: <role>", in order, and nothing else.\n\n'
          'Sentences:\n{sentences}')
# Invented for the one check request of step 2 (sent first by ``label``, never in step 1); no dataset sentence.
INVENTED = ['Reading rooms are often lit by lamps of different colour temperatures.',
            'We ask whether the colour of a desk lamp changes how fast people read.',
            'Forty volunteers read printed pages under a warm and a cold lamp in random order.',
            'Reading was slightly faster under the warm lamp, and no reader preferred the cold one.']
LIMITS_TEXT = [
    'abstracts, sentences centred by abstract and five coarse roles are not report paragraphs and the zone list',
    'crowd labels carry their own disagreement',
    'the dataset has been public since 2019, so the model may have seen it, which a good kappa cannot exclude',
    'one dataset, one model, one pass',
    'LLM-built on the reader\'s side, no expert and no operator judged anything',
]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def module_sha256() -> str:
    return sha256(Path(__file__).resolve())


def prompt_sha256() -> str:
    return hashlib.sha256(PROMPT.encode()).hexdigest()


def prompt_for(sentences) -> str:
    return PROMPT.replace('{sentences}', '\n'.join(f'{i}. {" ".join(s.split())}' for i, s in enumerate(sentences, 1)))


# --- fetch and count ----------------------------------------------------------------------------------------------

def check_fetch_url(url: str) -> str:
    try:
        check_url(url, NetworkPolicy.allow_remote([FETCH_HOST]))
    except NetworkGuardError as exc:
        raise SystemExit(f'refused: {exc}') from None
    if not url.startswith(f'https://{FETCH_HOST}/'):
        raise SystemExit(f'refused: only https://{FETCH_HOST}/')
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SystemExit(f'stopped: redirect refused ({code})')


def default_opener():
    """No proxy, no redirect."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def fetch(out=OUT, opener=None) -> dict:
    """The three GETs, once; nothing else is sent."""
    out = Path(out)
    if any((out / f'{s}.jsonl').exists() for s in SPLITS):
        raise SystemExit('refused: a dataset file exists; fetch once only')
    for u in URLS.values():
        check_fetch_url(u)
    opener = opener or default_opener()
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for s, u in URLS.items():
        with opener.open(urllib.request.Request(u, method='GET'), timeout=120) as resp:
            data = resp.read()
        tmp = out / f'{s}.jsonl.part'
        tmp.write_bytes(data)
        tmp.replace(out / f'{s}.jsonl')
        got[s] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    return got


def load_split(path) -> list:
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            if not (len(r['sentences']) == len(r['labels']) == len(r['confs'])):
                raise SystemExit('stopped: sentences, labels and confs differ in length')
            rows.append(r)
    return rows


def counts_of(out=OUT) -> dict:
    have = {}
    for s in SPLITS:
        rows = load_split(Path(out) / f'{s}.jsonl')
        labs = [x for r in rows for x in r['labels']]
        have[s] = {'abstracts': len(rows), 'sentences': len(labs),
                   'labels': {k: labs.count(k) for k in LABELS}}
        if sum(have[s]['labels'].values()) != len(labs):
            have[s]['unknown_labels'] = sorted(set(labs) - set(LABELS))
    return have


def count(out=OUT) -> dict:
    """Refuses a hash or any count that differs from the row."""
    files = {s: sha256(Path(out) / f'{s}.jsonl') for s in SPLITS}
    bad = [s for s in SPLITS if files[s] != SHA256.get(s)]
    if bad:
        raise SystemExit(f'refused: sha256 differs for {bad}: {files}')
    have = counts_of(out)
    if have != COUNTS:
        raise SystemExit(f'refused: counts differ: {have}')
    return {'sha256': files, 'counts': have}


# --- freeze and the record ----------------------------------------------------------------------------------------

def _settings(base) -> dict:
    ep = zrl.endpoint(base)
    return {'base': ep['base'], 'host': ep['host'], 'port': ep['port'], 'timeout': zrl.TIMEOUT,
            'max_tokens': zrl.MAX_TOKENS, 'temperature': 0, 'presence_penalty': zrl.PRESENCE_PENALTY,
            'attempts': ATTEMPTS, 'cap': CAP, 'jobs': JOBS}


def freeze(out=OUT, base=None, alias=None, model_dir=MODEL_DIR) -> dict:
    """Once, before any call: module, data, encoder and prompt hashes, alias, endpoint settings, seeds."""
    zrl.check_alias(alias)
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; once only')
    files = {s: sha256(out / f'{s}.jsonl') for s in SPLITS}
    if files != {s: SHA256.get(s) for s in SPLITS}:
        raise SystemExit(f'refused: dataset sha256 differs: {files}')
    enc = {n: sha256(Path(model_dir) / n) for n in ENCODER_FILES}
    f = {'row': ROW, 'module_sha256': module_sha256(), 'files_sha256': files, 'alias': alias, **_settings(base),
         'prompt_sha256': prompt_sha256(), 'definitions': DEFINITIONS_SOURCE, 'seeds': dict(SEEDS), 'draws': DRAWS,
         'curve': list(CURVE), 'refit': dict(REFIT), 'encoder_dir': str(model_dir), 'encoder_sha256': enc,
         'at': mz._now()}
    mz._write(out, 'freeze.json', f)
    return f


def _frozen(out, record_root=None) -> tuple[dict, dict]:
    from experiments import preregistration
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    f = mz._load(out, 'freeze.json')
    try:
        rec = preregistration.require_confirmed(GATE, root=Path(record_root or HERE / 'preregistration'))
    except preregistration.PreregistrationError as exc:
        raise SystemExit(f'refused: {exc}') from None
    if rec.get('freeze_sha256') != sha256(out / 'freeze.json'):
        raise SystemExit("refused: the run record does not carry freeze.json's sha256")
    if f.get('module_sha256') != module_sha256():
        raise SystemExit('refused: the module differs from the frozen module_sha256')
    if f.get('prompt_sha256') != prompt_sha256():
        raise SystemExit('refused: the prompt differs from the frozen prompt_sha256')
    files = {s: sha256(out / f'{s}.jsonl') for s in SPLITS}
    if files != f.get('files_sha256'):
        raise SystemExit('refused: a dataset file differs from freeze.json')
    return f, rec


# --- part P ---------------------------------------------------------------------------------------------------------

def rows_of(abstracts) -> list:
    rows = []
    for a, r in enumerate(abstracts):
        n = len(r['sentences'])
        for i, (s, lab, conf) in enumerate(zip(r['sentences'], r['labels'], r['confs'])):
            rows.append({'abs': a, 'i': i, 'n': n, 'words': len(s.split()), 'text': s, 'label': lab,
                         'conf': conf})
    return rows


def arm_a(tr, te):
    """Arm A, one-hot (45 columns): start index (10), end index (10), fifth (5), sentence count 1..15 (15), words
    in quintiles cut on the training rows (5)."""
    cuts = np.quantile([r['words'] for r in tr], [0.2, 0.4, 0.6, 0.8]) if tr else np.zeros(4)

    def row(r):
        v = np.zeros(45)
        i, n = r['i'], r['n']
        v[min(i, 9)] = 1
        v[10 + min(n - 1 - i, 9)] = 1
        v[20 + min(4, (5 * i) // n)] = 1
        v[25 + min(n, 15) - 1] = 1
        v[40 + int(np.searchsorted(cuts, r['words'], side='right'))] = 1
        return v
    return (np.array([row(r) for r in tr]).reshape(len(tr), 45), np.array([row(r) for r in te]).reshape(len(te), 45))


def centre(V, groups) -> np.ndarray:
    V = np.asarray(V, float).copy()
    g = np.asarray(groups, object)
    for key in dict.fromkeys(groups):
        m = g == key
        V[m] -= V[m].mean(0)
    return V


def _boot_weights(abs_idx, n_abs, seed, draws):
    idx = np.random.default_rng(seed).integers(0, n_abs, (draws, n_abs))
    a = np.asarray(abs_idx, int)
    return [np.bincount(row, minlength=n_abs).astype(float)[a] for row in idx]


def _q(v):
    return [float(x) for x in np.quantile(v, [0.025, 0.975])] if v else [None, None]


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def boot_kappa(preds: dict, y, abs_idx, seed, draws=DRAWS, n_abs=None, diff=None) -> dict:
    """Kappa per arm with its 95 % interval over whole abstracts (predictions fixed); a draw whose kappa is not a
    number is left out and counted. ``diff`` = (C, A) adds C minus A on the same draws."""
    n_abs = n_abs or (max(abs_idx) + 1)
    W = _boot_weights(abs_idx, n_abs, seed, draws)
    res = {}
    per = {a: [mi.kappa(p, y, w) for w in W] for a, p in preds.items()}
    for a, p in preds.items():
        kept = [v for v in per[a] if not _nan(v)]
        res[a] = {'kappa': mi.kappa(p, y), 'interval': _q(kept), 'left_out': draws - len(kept)}
    if diff:
        c, b = diff
        d = [x - z for x, z in zip(per[c], per[b]) if not (_nan(x) or _nan(z))]
        res[f'{c}-{b}'] = {'kappa': res[c]['kappa'] - res[b]['kappa'], 'interval': _q(d), 'left_out': draws - len(d)}
    return res


def recall(pred, y) -> dict:
    out = {}
    for lab in LABELS:
        m = [i for i, t in enumerate(y) if t == lab]
        out[lab] = (sum(pred[i] == lab for i in m) / len(m)) if m else None
    return out


def fit_unstable(main: dict, refit: dict) -> bool:
    """The fit check: kappa(B) or C minus A differing by more than 0.03 (unrounded), or a NaN in either fit."""
    for k in ('kappa_B', 'C_minus_A'):
        if _nan(main.get(k)) or _nan(refit.get(k)) or abs(main[k] - refit[k]) > FIT_TOL:
            return True
    return False


def reading_p(fig: dict, ca_interval, unstable=False) -> str:
    if unstable:
        return UNSTABLE
    kb, ca = fig['kappa_B'], fig['C_minus_A']
    lo = ca_interval[0]
    if kb >= 0.50 and ca >= 0.10 and lo is not None and lo > 0:
        return READ_P[0]
    if kb < 0.30:
        return READ_P[1]
    if kb >= 0.30 and ca < 0.05:
        return READ_P[2]
    return READ_P[3]


def reading_l(unanswered, k, interval) -> str:
    if unanswered > UNANSWERED_MAX:
        return READ_L[0]
    if not _nan(k) and k >= 0.60 and interval[0] is not None and interval[0] >= 0.50:
        return READ_L[1]
    if not _nan(k) and k < 0.40:
        return READ_L[2]
    return READ_L[3]


def prefix_ends(sizes, thresholds) -> list:
    """Per threshold, the number of abstracts in the prefix ending at the first abstract where the cumulative
    sentence count reaches it (None when never reached)."""
    cum = np.cumsum(sizes)
    out = []
    for t in thresholds:
        hit = np.flatnonzero(cum >= t)
        out.append(int(hit[0]) + 1 if len(hit) else None)
    return out


def _std(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _cross_entropy(Xtr, y, k=5) -> float:
    """Point 2: training cross-entropy at step 400 of ``fit_predict``'s fit."""
    Z, _ = _std(Xtr, Xtr[:1])
    W, b = plr._fit_softmax(Z, y, classes=k)
    S = Z @ W + b
    S -= S.max(1, keepdims=True)
    logp = S - np.log(np.exp(S).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def _refit_predict(Xtr, y, Xte, k=5):
    A, B = _std(Xtr, Xte)
    W, b = plr._fit_softmax(A, y, classes=k, **REFIT)
    return np.argmax(B @ W + b, axis=1)


def _arms(tr_rows, te_rows, Vtr, Vte):
    Atr, Ate = arm_a(tr_rows, te_rows)
    return {'A': (Atr, Ate), 'B': (Vtr, Vte), 'C': (np.hstack([Atr, Vtr]), np.hstack([Ate, Vte]))}


def probe(out=OUT, record_root=None, embedder=None, model_dir=MODEL_DIR, draws=DRAWS) -> dict:
    """Part P, once. No model call."""
    out = Path(out)
    f, _ = _frozen(out, record_root)
    if (out / 'probe.json').exists():
        raise SystemExit('refused: probe.json exists; once only')
    from experiments import epistemic_corpus as ec
    enc = {n: sha256(Path(model_dir) / n) for n in ENCODER_FILES}
    if enc != f['encoder_sha256']:
        raise SystemExit('refused: the encoder files differ from freeze.json')
    train, test = load_split(out / 'train.jsonl'), load_split(out / 'test.jsonl')
    tr, te = rows_of(train), rows_of(test)
    embedder = embedder or ec.bge_m3(model_dir)
    V = ec.vectors(embedder, [r['text'] for r in tr] + [r['text'] for r in te])
    Vtr = centre(V[:len(tr)], [r['abs'] for r in tr])
    Vte = centre(V[len(tr):], [r['abs'] for r in te])
    del V
    idx = {lab: i for i, lab in enumerate(LABELS)}
    ytr = np.array([idx[r['label']] for r in tr])
    yte = [r['label'] for r in te]
    te_abs = [r['abs'] for r in te]
    arms = _arms(tr, te, Vtr, Vte)
    preds = {a: [LABELS[i] for i in zp.fit_predict(X1, ytr, X2, 5)] for a, (X1, X2) in arms.items()}
    fig = boot_kappa(preds, yte, te_abs, SEEDS['probe_boot'], draws, n_abs=len(test), diff=('C', 'A'))
    main = {'kappa_B': fig['B']['kappa'], 'C_minus_A': fig['C-A']['kappa']}
    ce = {a: _cross_entropy(arms[a][0], ytr) for a in ('B', 'C')}
    refit_preds = {a: [LABELS[i] for i in _refit_predict(X1, ytr, X2)] for a, (X1, X2) in arms.items()}
    rk = {a: mi.kappa(p, yte) for a, p in refit_preds.items()}
    refit = {'kappa_B': rk['B'], 'C_minus_A': rk['C'] - rk['A'], 'kappa': rk}
    unstable = fit_unstable(main, refit) or any(_nan(fig[a]['kappa']) for a in 'ABC') or \
        any(_nan(v) for v in rk.values())
    # the curve, deciding nothing
    perm = np.random.default_rng(SEEDS['curve']).permutation(len(train))
    ends = prefix_ends([len(train[j]['sentences']) for j in perm], CURVE)
    curve = []
    for t, e in zip(CURVE, ends):
        if e is None:
            curve.append({'sentences_reached': t, 'abstracts': None})
            continue
        keep = set(perm[:e].tolist())
        m = np.array([r['abs'] in keep for r in tr])
        sub = [r for r, k in zip(tr, m) if k]
        ar = _arms(sub, te, Vtr[m], Vte)
        p = {a: [LABELS[i] for i in zp.fit_predict(X1, ytr[m], X2, 5)] for a, (X1, X2) in ar.items()}
        k = {a: mi.kappa(v, yte) for a, v in p.items()}
        curve.append({'sentences_reached': t, 'abstracts': e, 'sentences': int(m.sum()), 'kappa_B': k['B'],
                      'C_minus_A': k['C'] - k['A']})
    res = {'row': ROW, 'part': 'P', 'reading': reading_p(main, fig['C-A']['interval'], unstable),
           'figures': fig, 'recall': {a: recall(p, yte) for a, p in preds.items()},
           'fit_check': {'cross_entropy_step400': ce, 'ln5': math.log(5), 'refit': refit, 'tolerance': FIT_TOL,
                         'unstable': unstable},
           'curve': curve, 'test_sentences': len(te), 'train_sentences': len(tr),
           'predictions': {a: preds[a] for a in ('A', 'B', 'C')},
           'freeze_sha256': sha256(out / 'freeze.json'), 'limits': LIMITS_TEXT, 'built_by': 'no model call'}
    mz._write(out, 'probe.json', res)
    return {k: v for k, v in res.items() if k != 'predictions'}


# --- part L ---------------------------------------------------------------------------------------------------------

def _log_rows(rdir):
    return list(mz._log(Path(rdir) / LOG))


def _state(rows) -> dict:
    st = {}
    for r in rows:
        s = st.setdefault(r.get('key'), {'outcome': False, 'labels': None, 'attempts': 0, 'sent': 0})
        if r.get('event') == 'sent':
            s['sent'] += 1
        elif r.get('event') == 'attempt':
            s['attempts'] = max(s['attempts'], int(r['attempt']))
        elif r.get('event') == 'outcome':
            s['outcome'], s['labels'] = True, r['labels']
    return st


def label(out=OUT, base=None, record_root=None, env_file=None) -> dict:
    """Part L, one pass, one request at a time; continues from its log; ``loaded()`` once before every chat
    request; stops at the cap with no completion mark (D-064)."""
    out = Path(out)
    f, rec = _frozen(out, record_root)
    if base is None or zrl.endpoint(base)['base'] != f['base']:
        raise SystemExit('refused: base differs from freeze.json')
    want = {**{k: v for k, v in _settings(f['base']).items() if k not in ('base', 'host', 'port')},
            'alias': ALIAS, 'prompt_sha256': prompt_sha256()}
    bad = [k for k, v in want.items() if f.get(k) != v]
    if bad:
        raise SystemExit(f'refused: frozen settings differ from the module: {bad}')
    if f['host'] == zrl.HOST and not (isinstance(rec.get('opt_in'), str) and rec['opt_in'].strip()):
        raise SystemExit('refused: the run record carries no opt_in (D-067 item 2)')
    alias = zrl.check_alias(f['alias'])
    test = load_split(out / 'test.jsonl')
    if len(test) != JOBS:
        raise SystemExit(f'refused: test has {len(test)} abstracts, not {JOBS}')
    c = zrl.Client(f['base'], env_file)
    if c.ep['gateway'] and not c.key:
        raise SystemExit(f'refused: no {zrl.KEY_NAME}; nothing logged, no request to the gateway')
    rdir = out / 'reader'
    if (rdir / 'done.json').exists():
        raise SystemExit('refused: label has run (done.json); a second run is refused')
    log = rdir / LOG
    if log.exists() and log.stat().st_size and not log.read_bytes().endswith(b'\n'):
        raise SystemExit(f'refused: {log} does not end in a newline (unterminated last line); nothing written; '
                         'what follows is the planner\'s to decide')
    rdir.mkdir(parents=True, exist_ok=True)
    try:
        lock = os.open(rdir / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit('refused: another label run holds reader/running.lock') from None
    try:
        return _label(rdir, alias, test, c)
    finally:
        os.close(lock)
        os.unlink(rdir / 'running.lock')


def _label(rdir, alias, test, c):
    rows = _log_rows(rdir)
    st = _state(rows)
    used = sum(1 for r in rows if r.get('event') == 'sent')
    names = LABELS[:4]
    sent = 0
    inv = [r for r in rows if r.get('event') == 'invented']
    parsed = {'invented': inv[-1].get('parsed') if inv else None}

    def result(capped, done):
        # the row: a reply that does not parse is reported and stops nothing (None: no invented reply logged)
        return {'jobs': JOBS, 'sent': sent, 'capped': capped, 'done': done, 'invented_parsed': parsed['invented']}
    with (rdir / LOG).open('a', encoding='utf-8') as fh:
        def write(r):
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
            fh.flush()

        def request(key, prompt, attempt):
            nonlocal used, sent
            if used >= CAP:
                return 'cap'
            state, _ = zrl.loaded(c, alias)
            if state not in zrl.SENDABLE:
                raise SystemExit(f'stopped: alias {state}; nothing logged for {key}; waiting')
            write({'event': 'sent', 'key': key, 'attempt': attempt, 'at': mz._now()})
            used += 1
            sent += 1
            try:
                return c.chat(alias, prompt)
            except zrl.EndpointDown as exc:
                raise SystemExit(f'stopped: {exc}; no outcome for {key}; waiting') from None

        if 'invented' not in st:
            r = request('invented', prompt_for(INVENTED), 1)
            if r == 'cap':
                return result(True, False)
            got = mz.parse_labels(r['text'], len(INVENTED), names) if r['text'] and not r['cut'] else []
            parsed['invented'] = bool(got) and None not in got
            write({'event': 'invented', 'key': 'invented', 'parsed': parsed['invented'],
                   'labels': got or None, 'cut': r['cut'], 'seconds': r['seconds'], 'model': r['model']})
        for j, ab in enumerate(test):
            key = f'job:{j}'
            s = st.get(key) or {'outcome': False, 'attempts': 0}
            if s['outcome']:
                continue
            n = len(ab['sentences'])
            prompt = prompt_for(ab['sentences'])
            a, labels = s['attempts'], None
            while a < ATTEMPTS:
                r = request(key, prompt, a + 1)
                if r == 'cap':
                    return result(True, False)
                a += 1
                got = mz.parse_labels(r['text'], n, names) if r['text'] and not r['cut'] else [None] * n
                ok = all(x is not None for x in got)
                write({'event': 'attempt', 'key': key, 'attempt': a, 'parsed': ok, 'cut': r['cut'],
                       'seconds': r['seconds'], 'model': r['model'], 'at': mz._now()})
                if ok:
                    labels = got
                    break
            write({'event': 'outcome', 'key': key, 'job': j, 'labels': labels, 'attempts': a})
    mz._write(rdir, 'done.json', {'jobs': JOBS, 'sent_total': used, 'at': mz._now()})
    return result(False, True)


def read(out=OUT, record_root=None, draws=DRAWS) -> dict:
    """Part L's figures and reading, once, after all ``JOBS`` (226) jobs have an outcome. No request is made."""
    out = Path(out)
    _frozen(out, record_root)
    rdir = out / 'reader'
    st = _state(_log_rows(rdir)) if (rdir / LOG).exists() else {}
    have = sum(1 for j in range(JOBS) if (st.get(f'job:{j}') or {}).get('outcome'))
    if have < JOBS:
        raise SystemExit(f'refused: {have} of {JOBS} jobs have an outcome')
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists; once only')
    if not (out / 'probe.json').exists():
        raise SystemExit('refused: no probe.json (kappa(L, B) and kappa(L, C) need it)')
    test = load_split(out / 'test.jsonl')
    pb = mz._load(out, 'probe.json')
    if pb.get('freeze_sha256') != sha256(out / 'freeze.json'):
        raise SystemExit("refused: probe.json's freeze_sha256 differs from freeze.json's")
    n_te = COUNTS['test']['sentences']
    preds = pb.get('predictions') or {}
    if any(not isinstance(preds.get(a), list) or len(preds[a]) != n_te for a in ('B', 'C')):
        raise SystemExit(f"refused: probe.json's prediction lists are not {n_te} long")
    te = rows_of(test)
    L = []
    for j, ab in enumerate(test):
        labs = st[f'job:{j}']['labels'] or [None] * len(ab['sentences'])
        L += labs
    ans = [i for i, x in enumerate(L) if x is not None]
    y = [te[i]['label'] for i in ans]
    l = [L[i] for i in ans]
    fig = boot_kappa({'L': l}, y, [te[i]['abs'] for i in ans], SEEDS['reader_boot'], draws, n_abs=len(test)) \
        if ans else {'L': {'kappa': float('nan'), 'interval': [None, None], 'left_out': draws}}
    unanswered = 1 - len(ans) / len(te)
    k, iv = fig['L']['kappa'], fig['L']['interval']
    sure = [i for i in ans if te[i]['conf'] == 1.0]
    res = {'row': ROW, 'part': 'L', 'reading': reading_l(unanswered, k, iv), 'kappa': k, 'interval': iv,
           'left_out': fig['L']['left_out'], 'unanswered_share': unanswered, 'sentences': len(te),
           'answered': len(ans), 'recall': recall(l, y),
           'beside': {'kappa_confs_1': mi.kappa([L[i] for i in sure], [te[i]['label'] for i in sure]) if sure
                      else None, 'n_confs_1': len(sure),
                      'kappa_L_B': mi.kappa(l, [pb['predictions']['B'][i] for i in ans]) if ans else None,
                      'kappa_L_C': mi.kappa(l, [pb['predictions']['C'][i] for i in ans]) if ans else None},
           'freeze_sha256': sha256(out / 'freeze.json'), 'limits': LIMITS_TEXT,
           'built_by': 'LLM-built labels; no expert or operator judgment'}
    mz._write(out, 'results.json', res)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.public_roles')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ps = {c: sub.add_parser(c) for c in ('fetch', 'count', 'freeze', 'probe', 'label', 'read')}
    for p in ps.values():
        p.add_argument('--out', default=str(OUT))
    for c in ('freeze', 'label'):
        ps[c].add_argument('--base', required=True)
    ps['freeze'].add_argument('--alias', required=True)
    for c in ('freeze', 'probe'):
        ps[c].add_argument('--model-dir', default=str(MODEL_DIR))
    ps['label'].add_argument('--env-file')
    a = ap.parse_args(argv)
    if a.cmd == 'fetch':
        got = fetch(a.out)
    elif a.cmd == 'count':
        got = count(a.out)
    elif a.cmd == 'freeze':
        got = freeze(a.out, a.base, a.alias, Path(a.model_dir))
    elif a.cmd == 'probe':
        got = probe(a.out, model_dir=Path(a.model_dir))
    elif a.cmd == 'label':
        got = label(a.out, a.base, env_file=a.env_file)
    else:
        got = read(a.out)
    print(json.dumps(got, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
