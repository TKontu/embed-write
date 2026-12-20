"""BM-06: do newer embedding models carry sentence roles that people labelled better than BGE-M3 does (row BM-06 of
docs/todo-08-evaluation.md, frozen by D-156; D-034, D-067)?

The row is the specification. Data: CSAbstruct as BM-04 fetched and hash-checked it. Two candidates against BGE-M3.
Task 1: BM-05's converged fit on the centred vectors, macro-F1. Task 2: the five nearest ``train`` sentences, share
with the same role. A component check: no gate, no flag, no default, nothing about our own reports.

Callers, its own command line (unwired by design: a component check, D-156)::

    python -m experiments.public_encoders fetch-models            # the only command that uses the network
    python -m experiments.public_encoders count | freeze | verify-freeze
    python -m experiments.public_encoders encode --model bge-m3   # CPU, interpreter with onnxruntime
    python -m experiments.public_encoders encode --model NAME     # one RTX 3090, interpreter with torch
    python -m experiments.public_encoders evaluate

Reused by import, not copied: BM-04's loading, counts, hashes, encoder, centring, standardising and whole-abstract
draws (``public_roles``, ``epistemic_corpus``); BM-05's fit (``public_roles_fit.minimise``). ``public_roles._boot_weights``
is called with one row for each abstract, so that a figure can be summed for each abstract first.

What the row leaves open is fixed in ``CHOICES`` and is part of the freeze.

Scale (bounded by the pinned counts): 14,708 sentences for each model, in batches of 32 and blocks of 1,024 written at
once; neighbours in blocks of 256 read sentences against at most 11,333 (about 23 MB of cosines at a time).
"""
from __future__ import annotations

import argparse
from collections import namedtuple
import contextlib
import fcntl
import hashlib
from importlib import metadata
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import uuid

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import moves_inventory as mi
from experiments import public_roles as pr
from experiments import public_roles_fit as fit
from service import candidates, embedder, network_guard, normalize, vectors

ROW, GATE, DECISION = 'BM-06', 'public_encoders', 'D-156'
VERSION = 'public-encoders-v1'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
Paths = namedtuple('Paths', 'data out models record')
PRODUCTION = Paths(data=pr.OUT, out=pr.OUT / 'bm06', models=Path('~/.cache/embed-write/models').expanduser(),
                   record=HERE / 'preregistration' / f'{GATE}.json')
CPU_PYTHON, GPU_PYTHON = '/work/embed-write/.venv/bin/python', '/work/embed-write-train/venv/bin/python'

# --- the models ---------------------------------------------------------------------------------------------------

HOSTS = ('huggingface.co', 'us.aws.cdn.hf.co')  # the second is where the first sends the large files
AGENT = 'model-fetch/1.0'


def _pin(size, sha256, git_blob=None) -> dict:
    """``git_blob``: the publisher's git hash of a small file; for a large one the publisher gives the sha256."""
    return {'bytes': size, 'sha256': sha256, 'git_blob': git_blob}


CANDIDATES = {
    'qwen3-embedding-0.6b': {
        'repo': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        'licence': 'apache-2.0', 'dims': 1024, 'max_tokens': 8192,
        'pooling': 'last_token', 'padding_side': 'left', 'prefix': '',
        'card_git_blob': '00a82ea60dfb1d8aed899c16e2b4f12673cd2f79',
        'card_says': ["def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor)",
                      "AutoTokenizer.from_pretrained('Qwen/Qwen3-Embedding-0.6B', padding_side='left')",
                      '# No need to add instruction for retrieval documents', 'max_length = 8192'],
        'files': {
            'config.json': _pin(727, 'b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9',
                                'cef2749ee93607b8f9a58ec72f4f6bfaf874e71d'),
            'model.safetensors': _pin(1191586416, '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd'),
            'tokenizer.json': _pin(11423705, 'def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a'),
            'tokenizer_config.json': _pin(9706, '253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0',
                                          '7345216a0785dc7086e8c245b2a9d3896ce2b756')}},
    'modernbert-embed-base': {
        'repo': 'nomic-ai/modernbert-embed-base', 'revision': 'd556a88e332558790b210f7bdbe87da2fa94a8d8',
        'licence': 'apache-2.0', 'dims': 768, 'max_tokens': 8192,
        'pooling': 'mean', 'padding_side': 'right', 'prefix': 'search_document: ',
        'card_git_blob': '6ba47dd940854a93aa1b078ab14dfa14e1931b49',
        'card_says': ['def mean_pooling(model_output, attention_mask)',
                      '**REQUIRES** prefixes to be added to the input',
                      'adding `search_query: ` to the query and `search_document: ` to the documents will be sufficient',
                      'the card names no padding side; its tokenizer pads on the right, and a mean over the attended '
                      'tokens does not depend on the side'],
        'files': {
            'config.json': _pin(1261, 'dea4708ed1a6df7306b483037750464a96e77ccb0c7e88f4f61a0116944a71dd',
                                'cacbb2f407c5d781e94c9c14ac9c38b8224f0ff7'),
            'model.safetensors': _pin(596070136, '69f22ccd1ee0971b6173678c4fcadd29a49a3f5b6b8a6927002418abe4bd5b9c'),
            'special_tokens_map.json': _pin(694, 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
                                            '6bf65ea14185a88eef7e24b41c86a953a58dcbad'),
            'tokenizer.json': _pin(3583228, '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30',
                                   '2f4d8583e507b7466d2490e2d6c045647a822698'),
            'tokenizer_config.json': _pin(20840, '2966a59b9e9cf122279aec1249e22e5bc7ad8430c754e95031b13fd128d4e560',
                                          '708dcd477ee11392ab611bcd98e298b5bccdcfd7')}},
}
BASELINE = 'bge-m3'
BASELINE_SHA256 = {  # the three files BM-04 froze
    'model.onnx': '97142bef4a6909ffd37adb83c63caa47a8f71f8bf8800f01734f388b98034769',
    'model.onnx.data': '303112e49a08e26e450d7cf90c3fecf2978983433432db4d1bdc5eb2ecd8e1f0',
    'tokenizer.json': '21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08'}
NAMES = (BASELINE, *CANDIDATES)
CARD = 'NVIDIA GeForce RTX 3090'
NUMBER_FORMAT = 'float32'
VERSIONS = {'gpu': {'torch': '2.15.0', 'transformers': '5.27.1', 'tokenizers': '0.23.3', 'safetensors': '0.8.0',
                    'numpy': '2.5.5'},
            'cpu': {'onnxruntime': '1.32.0', 'tokenizers': '0.23.3', 'numpy': '2.5.5'}}
BATCH = ec.BATCH  # 32, as BM-04
BLOCK = 1024  # sentences written at once; an interrupted run continues at the first missing block
BATCH_TOLERANCE = 1e-4
# Invented for the check before every run: a sentence, the same thing in other words, something else.
INVENTED = (
    ('The old bridge was closed for repairs in spring.', 'Repair work shut the ageing bridge in springtime.',
     'Bakers prefer flour with a high protein content.'),
    ('Bees visit the garden mostly in the morning.', 'Most visits of bees to the garden happen before noon.',
     'The printer needs a new ink cartridge.'),
    ('We measured the height of forty sunflowers every week during a long and unusually dry summer.',
     'Each week of a long, very dry summer, the height of forty sunflowers was recorded by us.',
     'The committee postponed its vote on the new parking rules until the treasurer returns from leave.'),
    ('The ferry was late.', 'The boat arrived behind schedule.', 'Copper conducts electricity.'),
    ('Choir members sang better after a short warm-up.', 'A brief warm-up improved the singing of the choir.',
     'The museum sells postcards of its oldest maps.'),
)

# --- the rules ----------------------------------------------------------------------------------------------------

BARS = {'better': 0.03, 'no_better': 0.01}
K, L2, SEED, DRAWS = 5, 0.01, 91000105, pr.DRAWS
ZERO, TIE_DECIMALS, NEIGHBOUR_BLOCK = 1e-5, 12, 256
READINGS = ('better than BGE-M3', 'no better than BGE-M3', 'not decided')
NOT_CONVERGED = 'not decided: the fit did not converge'
CONSEQUENCES = (
    'better on both tasks: the candidate is measured first on our own roles once the scheme is frozen, and is named to '
    'the operator with G-03',
    'no better on both: it leaves the list of G-03.1 unless a decision gives a new reason',
    'it stays on the list of G-03.1 undecided; no second dataset, no other size or prefix without a new row')
RULES = {
    READINGS[0]: 'difference >= 0.03 and the lower end of its interval > 0', READINGS[1]: 'difference < 0.01',
    READINGS[2]: 'otherwise', NOT_CONVERGED: 'task 1 only, read first: the fit of the candidate or of BGE-M3',
    'difference': 'candidate minus BGE-M3, unrounded; a difference or interval end that is not a finite number refuses',
    'consequence': list(CONSEQUENCES)}
CHOICES = {
    'seed': f'default_rng({SEED}).integers(0, n, (2000, n)) over the n read abstracts, dev then test in file order; one '
            'set of draws for every arm, both tasks and the figures beside; quantiles 0.025 and 0.975',
    'same_text': 'exact equality of the sentence as the file gives it; such a train sentence leaves the pool for every '
                 'read sentence and every arm; the fit of task 1 keeps all train sentences, as the row says',
    'macro_f1': 'the plain mean over the five labels of 2TP / (2TP + FP + FN); a role never predicted counts as 0, also '
                'in a draw where the role does not occur',
    'too_long': 'cut at the end, the end token kept, and counted; limits 8,192 tokens for all three models',
    'batch': '32 sentences at most, padded to the longest; sentences of a split in order of length in characters, '
             'shortest first, as BM-04 orders them',
    'number_format': 'float32 weights and arithmetic for both candidates, PyTorch scaled-dot-product attention; '
                     'figures in float64',
    'seconds': 'wall seconds from text to pooled vectors in main memory (tokenizer, model, pooling, copy), summed over '
               'all blocks, divided by the whitespace words of the sentences without prefix, times 1,000; loading and '
               'the check on invented sentences are outside and warm the card up',
    'peak_memory': 'the most memory PyTorch had allocated on the card at any time, weights included',
    'check': f'every paraphrase nearer by cosine than the unrelated sentence, for all triples; each sentence alone and '
             f'in one padded batch, scaled to length 1, differs in no entry by more than {BATCH_TOLERANCE}',
    'zero_vectors': f'a centred vector shorter than {ZERO} is rounding noise: it stays zero, its cosines are 0, and it '
                    'is counted',
    'ties': f'cosines equal after rounding to {TIE_DECIMALS} decimals are a tie, so that the last bit of a sum decides '
            'nothing; ties go to the earlier train sentence in file order',
    'fit': "each column standardised on the train rows as BM-05 does it, then BM-05's minimise; equal scores go to the "
           'first label in the order of the dataset table',
    'share': 'P@5 is the mean over all read sentences, so every sentence counts once',
}


def _refuse(msg) -> SystemExit:
    return SystemExit(f'refused: {msg}')


# --- fetch-models -------------------------------------------------------------------------------------------------

def check_url(url) -> None:
    """Only https to a pinned host on its usual port, without a login."""
    try:
        network_guard.check_url(url, network_guard.NetworkPolicy.allow_remote(HOSTS))
    except network_guard.NetworkGuardError as exc:
        raise _refuse(exc) from None
    if not url.startswith(tuple(f'https://{h}/' for h in HOSTS)):
        raise _refuse(f'only https to {HOSTS}')


class _PinnedRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect to a pinned host only, and takes no header along but the generic agent."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return _request(newurl)


def _request(url) -> urllib.request.Request:
    return urllib.request.Request(url, headers={'User-Agent': AGENT}, method='GET')


def build_opener(*handlers):
    """No proxy; redirects as above."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _PinnedRedirect(), *handlers)


def _download(opener, url, path, pin) -> None:
    check_url(url)
    part = path.with_name(path.name + '.part')
    sha, blob, size = hashlib.sha256(), hashlib.sha1(b'blob %d\0' % pin['bytes']), 0
    try:
        with opener.open(_request(url), timeout=120) as resp, part.open('wb') as fh:
            check_url(resp.geturl())
            while size <= pin['bytes'] and (data := resp.read(1 << 20)):
                size += len(data)
                sha.update(data)
                blob.update(data)
                fh.write(data)
        if size != pin['bytes']:
            raise _refuse(f'{path.name} has {size} bytes or more, not {pin["bytes"]}')
        if pin['git_blob'] and blob.hexdigest() != pin['git_blob']:
            raise _refuse(f"{path.name} differs from the publisher's git hash")
        if sha.hexdigest() != pin['sha256']:
            raise _refuse(f'{path.name} has another sha256 than the pin')
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def _model_files(name) -> dict:
    """File name -> sha256 of one model."""
    if name == BASELINE:
        return dict(BASELINE_SHA256)
    return {f: pin['sha256'] for f, pin in CANDIDATES[name]['files'].items()}


def _unexpected(folder, files) -> None:
    stray = sorted(p.name for p in folder.iterdir() if p.name not in files)
    if stray:
        raise _refuse(f'unexpected files in {folder}: {stray}')


def fetch_models(at=PRODUCTION, opener=None) -> dict:
    """The pinned files of both candidates; a file already there is checked and not fetched again."""
    opener = opener or build_opener()
    for name, spec in CANDIDATES.items():  # both folders before any request
        folder = Path(at.models) / name
        folder.mkdir(parents=True, exist_ok=True)
        _unexpected(folder, {*spec['files'], *(f'{f}.part' for f in spec['files'])})
    got = {}
    for name, spec in CANDIDATES.items():
        folder = Path(at.models) / name
        for f, pin in spec['files'].items():
            path = folder / f
            if path.exists():
                if pr.sha256(path) != pin['sha256']:
                    raise _refuse(f'{path} is there with another sha256 than the pin')
            else:
                _download(opener, f"https://{HOSTS[0]}/{spec['repo']}/resolve/{spec['revision']}/{f}", path, pin)
        got[name] = spec['files']
    return got


def model_hashes(at) -> dict:
    """Refuses a missing, extra or changed file in any of the three folders."""
    got = {}
    for name in NAMES:
        folder, want = Path(at.models) / name, _model_files(name)
        missing = [f for f in want if not (folder / f).is_file()]
        if missing:
            raise _refuse(f'{folder} lacks {missing}')
        _unexpected(folder, want)
        got[name] = {f: pr.sha256(folder / f) for f in want}
        if got[name] != want:
            raise _refuse(f'{name}: a file has another sha256 than the pin')
    return got


# --- the sentences ------------------------------------------------------------------------------------------------

def load_rows(at) -> dict:
    return {s: pr.load_split(Path(at.data) / f'{s}.jsonl') for s in pr.SPLITS}


def read_rows(abstracts) -> list:
    """Sentences of dev, then test; the abstracts of test are numbered after those of dev."""
    rows, before = [], 0
    for s in ('dev', 'test'):
        rows += [{**r, 'abs': before + r['abs'], 'split': s} for r in pr.rows_of(abstracts[s])]
        before += len(abstracts[s])
    return rows


def pool_rows(train_texts, read_texts) -> np.ndarray:
    """Numbers of the train sentences whose text is no read sentence."""
    seen = set(read_texts)
    return np.array([i for i, t in enumerate(train_texts) if t not in seen], int)


def count(at=PRODUCTION) -> dict:
    """BM-04's hashes and counts, and the number of inputs. Counts only; no text is shown."""
    base = pr.count(at.data)
    rows = load_rows(at)
    texts = {s: [t for r in rows[s] for t in r['sentences']] for s in rows}
    read = texts['dev'] + texts['test']
    pool = pool_rows(texts['train'], read)
    train_abstracts = {tuple(r['sentences']) for r in rows['train']}
    every = texts['train'] + read
    return {**base, 'inputs': {
        'sentences': len(every), 'words': sum(len(t.split()) for t in every),
        'read_sentences': len(read), 'read_abstracts': len(rows['dev']) + len(rows['test']),
        'left_out_of_the_pool': len(texts['train']) - len(pool), 'pool': len(pool),
        'read_abstracts_also_in_train': sum(tuple(r['sentences']) in train_abstracts
                                            for s in ('dev', 'test') for r in rows[s]),
        'longest_sentence_bytes': max(len(t.encode()) for t in every)}}


# --- figures (pure) -----------------------------------------------------------------------------------------------

def unit(V) -> tuple[np.ndarray, int]:
    """Vectors of length 1, and how many were too short to have a direction."""
    V = np.asarray(V, float)
    length = np.linalg.norm(V, axis=1, keepdims=True)
    short = length < ZERO
    return np.where(short, 0.0, V / np.where(short, 1.0, length)), int(short.sum())


def confusion(pred, y, abstract, n) -> np.ndarray:
    """Counts by abstract, label and prediction."""
    at = {lab: i for i, lab in enumerate(pr.LABELS)}
    C = np.zeros((n, 5, 5))
    np.add.at(C, (np.asarray(abstract, int), [at[t] for t in y], [at[p] for p in pred]), 1)
    return C


def role_f1(C) -> np.ndarray:
    C = np.asarray(C, float)
    both = C.sum(-1) + C.sum(-2)
    return np.divide(2 * np.diagonal(C, axis1=-2, axis2=-1), both, out=np.zeros(both.shape), where=both > 0)


def macro_f1(C):
    """Over the five labels, for one table or a stack of them."""
    return role_f1(C).mean(-1)


def neighbours(Q, P, block=NEIGHBOUR_BLOCK) -> np.ndarray:
    """The K nearest rows of P for each row of Q, nearest first; ties to the earlier row."""
    got = [np.argsort(-np.round(Q[i:i + block] @ P.T, TIE_DECIMALS), axis=1, kind='stable')[:, :K]
           for i in range(0, len(Q), block)]
    return np.concatenate(got)


def hits(near, train_roles, read_roles) -> np.ndarray:
    return (train_roles[near] == read_roles[:, None]).sum(1)


def draw_weights(n) -> np.ndarray:
    """How often each abstract is drawn, one row for each draw (BM-04's draws)."""
    return np.stack(pr._boot_weights(range(n), n, SEED, DRAWS))


def _share(hit, size):
    """P@5 from summed hits and sentences; not a number without sentences."""
    size = np.asarray(size, float)
    return np.divide(hit, K * size, out=np.full(size.shape, np.nan), where=size > 0)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def reading(difference, low, converged=True) -> str:
    if not _finite(difference) or not _finite(low):
        raise _refuse(f'a difference or interval end is not a finite number: {difference!r}, {low!r}')
    if not converged:
        return NOT_CONVERGED
    if difference >= BARS['better'] and low > 0:
        return READINGS[0]
    return READINGS[1] if difference < BARS['no_better'] else READINGS[2]


def consequence(task1, task2) -> str:
    if task1 not in (*READINGS, NOT_CONVERGED) or task2 not in READINGS:
        raise _refuse('not a reading of this row')
    for i in (0, 1):
        if task1 == task2 == READINGS[i]:
            return CONSEQUENCES[i]
    return CONSEQUENCES[2]


# --- freeze -------------------------------------------------------------------------------------------------------

REPLACED = {
    'file': 'freeze-replaced-before-any-use.json',
    'sha256': 'de37ea9c045d15c4258aa423f6d9ee467b3328c07533eaad7b769ee95b81b3d1',
    'why': 'The first freeze was replaced after its independent review, before any text of the dataset went through a '
           'candidate: it did not pin service/normalize.py, which runs when BGE-M3 encodes. No rule, model or command '
           'changed.'}


def code_hashes() -> dict:
    """Every file of this repository whose functions run in ``encode`` or ``evaluate``. A test traces both, with the two
    real encoder classes over invented libraries. Files that are only imported are not in the list."""
    files = [Path(__file__), *(Path(m.__file__) for m in (ec, mi, pr, fit, candidates, embedder, network_guard,
                                                           normalize, vectors))]
    return {str(f.resolve().relative_to(REPO)): pr.sha256(f) for f in sorted(files)}


def step2_commands(at) -> dict:
    record = Path(at.record)
    with contextlib.suppress(ValueError):
        record = record.resolve().relative_to(REPO)
    where = f'--data {at.data} --out {at.out} --models {at.models} --record {record}'

    def cmd(claims, minutes, note, python, what, env=''):
        n = next(c.split(':')[1] for c in claims if c.startswith('cpu:'))
        return (f'/work/gpuqueue/bin/gq run {" ".join(f"-c {c}" for c in claims)} -e {minutes}m '
                f'-n "embed-write BM-06 {note} (thread cap {n})" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
                f'OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} {env}'
                f'{python} -m experiments.{GATE} {what} {where}')
    offline = 'RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
    return {
        'verify_freeze': cmd(['cpu:2'], 5, 'verify-freeze', CPU_PYTHON, 'verify-freeze'),
        f'encode_{BASELINE}': cmd(['cpu:4'], 60, f'step 2 encode {BASELINE}', CPU_PYTHON, f'encode --model {BASELINE}'),
        **{f'encode_{n}': cmd(['gpu.3090:1', 'cpu:2'], 8, f'step 2 encode {n}', GPU_PYTHON, f'encode --model {n}',
                              offline) for n in CANDIDATES},
        'evaluate': cmd(['cpu:4'], 10, 'step 2 evaluate', CPU_PYTHON, 'evaluate')}


def _pinned(at) -> dict:
    counted = count(at)
    return json.loads(json.dumps({
        'row': ROW, 'gate': GATE, 'decision': DECISION, 'version': VERSION,
        'component_check': 'no gate, no flag, no default, nothing about our own reports',
        'dataset_texts_encoded': 0, 'gpu_runs': 0, 'replaces': REPLACED,
        'data': {'licence': 'Apache-2.0 (repository licence)', 'sha256': counted['sha256'],
                 'counts': counted['counts'], 'inputs': counted['inputs']},
        'baseline': BASELINE, 'candidates': CANDIDATES, 'hosts': list(HOSTS),
        'bars': BARS, 'rules': RULES, 'choices': CHOICES, 'seed': SEED, 'draws': DRAWS, 'k': K,
        'fit': {'l2': L2, 'gradient': fit.TOL, 'max_iterations': fit.MAX_ITER},
        'card': CARD, 'number_format': NUMBER_FORMAT, 'versions': VERSIONS, 'batch': BATCH, 'block': BLOCK,
        'batch_tolerance': BATCH_TOLERANCE, 'invented': INVENTED,
        'step2_commands': step2_commands(at), 'model_sha256': model_hashes(at), 'code_sha256': code_hashes()}))


def _step2_names() -> set:
    return {'results.json', *(f'encode-{n}' for n in NAMES)}


def _write_bytes(path, data: bytes) -> None:
    part = Path(path).with_name(Path(path).name + '.part')
    with part.open('wb') as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    part.replace(path)


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + '\n').encode()


def _write_json(path, obj) -> None:
    _write_bytes(path, _json_bytes(obj))


def _load_json(path) -> dict:
    if not Path(path).is_file():
        raise _refuse(f'{path} is missing')
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except ValueError:
        raise _refuse(f'{path} is not valid JSON') from None


def _record(digest, body) -> dict:
    return {'status': 'frozen', 'freeze_sha256': digest, **body}


def freeze(at=PRODUCTION) -> dict:
    """Write ``freeze.json`` and the run record. Hashes, counts and rules; no model is loaded."""
    out = Path(at.out)
    out.mkdir(exist_ok=True)
    if {p.name for p in out.iterdir()} & _step2_names():
        raise _refuse('a step 2 output exists; the freeze stands')
    body = _pinned(at)
    _write_json(out / 'freeze.json', body)
    digest = pr.sha256(out / 'freeze.json')
    _write_json(at.record, _record(digest, body))
    return {'freeze_sha256': digest}


def verify_freeze(at=PRODUCTION, allow_step2=False) -> dict:
    out = Path(at.out)
    frozen, digest = _load_json(out / 'freeze.json'), pr.sha256(out / 'freeze.json')
    record = Path(at.record)
    if not record.is_file() or record.read_bytes() != _json_bytes(_record(digest, frozen)):
        raise _refuse('the run record does not match freeze.json')
    if frozen.get('code_sha256') != code_hashes():
        raise _refuse('a code file has changed since the freeze')
    present = {p.name for p in out.iterdir()}
    if present & _step2_names() and not allow_step2:
        raise _refuse('a step 2 output exists')
    unknown = sorted(present - _step2_names() - {'freeze.json', REPLACED['file']})
    if unknown:
        raise _refuse(f'unknown files {unknown}')
    if REPLACED['file'] in present and pr.sha256(out / REPLACED['file']) != REPLACED['sha256']:
        raise _refuse('the replaced freeze has changed')
    now = _pinned(at)
    if now != frozen:
        raise _refuse(f'{sorted(k for k in {*now, *frozen} if now.get(k) != frozen.get(k))} differ from the freeze')
    return {'ok': True, 'row': ROW, 'freeze_sha256': digest, 'record_sha256': pr.sha256(at.record),
            'files': sorted(present)}


def merged_on_main(record) -> bool:
    """Whether the record stands byte for byte on ``origin/main``, as last fetched: its review and merge (D-034)."""
    record = Path(record)
    got = subprocess.run(['git', 'show', f'origin/main:./{record.name}'], cwd=record.parent, capture_output=True)
    return got.returncode == 0 and got.stdout == record.read_bytes()


def _start(at, merged) -> str:
    digest = verify_freeze(at, allow_step2=True)['freeze_sha256']
    if not merged(at.record):
        raise _refuse('the run record is not on origin/main as it stands here (fetch first, if it was just merged)')
    return digest


# --- encode -------------------------------------------------------------------------------------------------------

def pool(rule, hidden, mask):
    """One vector for each row, from NumPy arrays or PyTorch tensors, with the padding on either side."""
    if rule == 'last_token':
        return hidden[list(range(len(hidden))), mask.cumsum(axis=1).argmax(axis=1)]  # the last attended place
    if rule == 'mean':
        return (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
    raise _refuse(f'no pooling rule {rule!r}')


class TorchEncoder:
    """A candidate on one device. On a CPU it serves only a trial on invented text: ``encode`` refuses it."""

    def __init__(self, name, at=PRODUCTION):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.spec, self.torch, folder = CANDIDATES[name], torch, str(Path(at.models) / name)
        self.cuda = torch.cuda.is_available()
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                                 padding_side=self.spec['padding_side'], truncation_side='right')
        model, info = AutoModel.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                                dtype=torch.float32, attn_implementation='sdpa',
                                                output_loading_info=True)
        wrong = {k: sorted(map(str, v)) for k, v in info.items() if v}
        if wrong:
            raise _refuse(f'{name}: the weights do not fit the model: {wrong}')
        self.model = model.to('cuda' if self.cuda else 'cpu').eval()
        formats = {str(p.dtype).removeprefix('torch.') for p in model.parameters()}
        self.environment = {'device': torch.cuda.get_device_name(0) if self.cuda else 'cpu',
                            'number_format': '+'.join(sorted(formats)), 'cuda': torch.version.cuda,
                            'versions': {p: metadata.version(p) for p in VERSIONS['gpu']}}

    def encode(self, texts) -> tuple[np.ndarray, int]:
        """Pooled vectors in the order given, and how many inputs were cut."""
        got, cut, limit = [], 0, self.spec['max_tokens']
        for start in range(0, len(texts), BATCH):
            batch = [self.spec['prefix'] + t for t in texts[start:start + BATCH]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=limit, return_tensors='pt')
            if enc['input_ids'].shape[1] >= limit:
                cut += sum(len(ids) > limit for ids in self.tok(batch, truncation=False)['input_ids'])
            ids, mask = (enc[k].to(self.model.device) for k in ('input_ids', 'attention_mask'))
            with self.torch.inference_mode():
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                got.append(pool(self.spec['pooling'], hidden, mask).cpu().numpy())
        return np.concatenate(got), cut

    def peak_bytes(self):
        return int(self.torch.cuda.max_memory_allocated()) if self.cuda else None


class BaselineEncoder:
    """BGE-M3 as BM-04 encodes it."""

    def __init__(self, at=PRODUCTION):
        import tokenizers
        folder = Path(at.models) / BASELINE
        threads = int(os.environ.get('OMP_NUM_THREADS', '2'))
        self.embedder = ec.bge_m3(folder, threads)
        self.tok = tokenizers.Tokenizer.from_file(str(folder / 'tokenizer.json'))
        self.environment = {'device': 'cpu', 'number_format': NUMBER_FORMAT, 'threads': threads,
                            'versions': {p: metadata.version(p) for p in VERSIONS['cpu']}}

    def encode(self, texts) -> tuple[np.ndarray, int]:
        limit = self.embedder.candidate.max_tokens
        return ec.vectors(self.embedder, texts), sum(len(e.ids) > limit for e in self.tok.encode_batch(list(texts)))

    def peak_bytes(self):
        return None


def load_encoder(name, at):
    return BaselineEncoder(at) if name == BASELINE else TorchEncoder(name, at)


def check_encoder(encode) -> dict:
    """Invented sentences only; stops unless meaning decides the distance and the batch does not."""
    texts = [t for triple in INVENTED for t in triple]
    V = unit(encode(texts)[0])[0]
    triples = []
    for i in range(len(INVENTED)):
        same, other = (float(V[3 * i] @ V[3 * i + j]) for j in (1, 2))
        triples.append({'paraphrase': same, 'unrelated': other})
        if not same > other:
            raise _refuse(f'the check failed: paraphrase {i} is not nearer than the unrelated sentence')
    alone = unit(np.concatenate([encode([t])[0] for t in texts]))[0]
    worst = float(np.abs(alone - V).max())
    if not worst <= BATCH_TOLERANCE:
        raise _refuse(f'the check failed: a vector changes by {worst} in a batch')
    return {'triples': triples, 'largest_difference_alone_or_in_a_batch': worst}


@contextlib.contextmanager
def run_lock(folder):
    """Held by one encoding process; the system frees it when the process ends, however it ends."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    with open(Path(folder) / 'run.lock', 'a') as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise _refuse('an encoding of this model is already running') from None
        yield


def blocks_of(texts, size) -> list:
    """Sentence numbers, shortest first as ``epistemic_corpus.vectors`` orders them, cut into blocks."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    return [order[i:i + size] for i in range(0, len(order), size)]


def _check_environment(name, env) -> None:
    kind = 'cpu' if name == BASELINE else 'gpu'
    want = {'device': 'cpu' if name == BASELINE else CARD, 'number_format': NUMBER_FORMAT, 'versions': VERSIONS[kind]}
    if {k: env.get(k) for k in want} != want:
        raise _refuse(f'{name} needs {want}, got {env}')


def _run(folder, stamp, session) -> dict:
    """A new run, or the interrupted one when the freeze and the environment are the same."""
    path = folder / 'run.json'
    if path.exists():
        run = _load_json(path)
        if {k: run.get(k) for k in stamp} != stamp:
            raise _refuse('the interrupted run had another freeze or environment; two runs are never mixed')
        run['sessions'].append(session)
    else:
        if list(folder.glob('*.npz')):
            raise _refuse('blocks of another run exist without run.json')
        run = {'run_id': uuid.uuid4().hex, **stamp, 'sessions': [session]}
    _write_json(path, run)
    return run


def _read_block(path, run_id, split, numbers) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as z:
        V, stored, about = z['vectors'], z['numbers'].tolist(), json.loads(str(z['about']))
    if about['run_id'] != run_id or about['split'] != split or stored != numbers or len(V) != len(numbers):
        raise _refuse(f'{path.name} belongs to another run')
    return V, about


def _plan(rows) -> list:
    """Every block of the run: file name, split, sentence numbers and texts."""
    got = []
    for s in pr.SPLITS:
        texts = [t for r in rows[s] for t in r['sentences']]
        got += [(f'{s}-{i:03d}.npz', s, b, [texts[j] for j in b]) for i, b in enumerate(blocks_of(texts, BLOCK))]
    return got


def encode(name, at=PRODUCTION, load=load_encoder, merged=merged_on_main) -> dict:
    """The check on invented sentences, then every sentence once; continues an interrupted run block by block."""
    if name not in NAMES:
        raise _refuse(f'no model {name!r}')
    digest = _start(at, merged)
    folder = Path(at.out) / f'encode-{name}'
    with run_lock(folder), network_guard.guard_sockets(network_guard.NetworkPolicy()):
        if (folder / 'done.json').exists():
            raise _refuse(f'{name} has already encoded')
        encoder = load(name, at)
        _check_environment(name, encoder.environment)
        session = {'lease': os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE'),
                   'check': check_encoder(encoder.encode)}
        run = _run(folder, {'model': name, 'freeze_sha256': digest, 'environment': encoder.environment}, session)
        blocks = {}
        for file, split, numbers, texts in _plan(load_rows(at)):
            path = folder / file
            if not path.exists():
                began = time.perf_counter()
                V, cut = encoder.encode(texts)
                seconds = time.perf_counter() - began
                if len(V) != len(texts) or not np.isfinite(V).all() or unit(V)[1]:
                    raise _refuse(f'{name}: a vector is missing, zero or not finite')
                about = {'run_id': run['run_id'], 'split': split, 'seconds': seconds, 'cut': cut,
                         'words': sum(len(t.split()) for t in texts), 'peak_bytes': encoder.peak_bytes()}
                held = io.BytesIO()
                np.savez(held, vectors=V, numbers=np.array(numbers), about=json.dumps(about))
                _write_bytes(path, held.getvalue())
            blocks[file] = {**_read_block(path, run['run_id'], split, numbers)[1], 'sentences': len(numbers),
                            'sha256': pr.sha256(path)}

        def total(key):
            return sum(b[key] for b in blocks.values())
        peaks = [b['peak_bytes'] for b in blocks.values() if b['peak_bytes'] is not None]
        done = {**run, 'sentences': total('sentences'), 'words': total('words'), 'cut': total('cut'),
                'seconds': total('seconds'), 'seconds_for_1000_words': total('seconds') / total('words') * 1000,
                'peak_bytes': max(peaks) if peaks else None, 'blocks': blocks}
        _write_json(folder / 'done.json', done)
    return {k: v for k, v in done.items() if k != 'blocks'}


def load_vectors(name, at, digest, rows) -> tuple[dict, dict]:
    """Vectors of each split in file order, from the finished run of this freeze."""
    folder = Path(at.out) / f'encode-{name}'
    if not (folder / 'done.json').exists():
        raise _refuse(f'{name} has not finished encoding')
    done, plan = _load_json(folder / 'done.json'), _plan(rows)
    if done['freeze_sha256'] != digest or done['model'] != name or set(done['blocks']) != {p[0] for p in plan}:
        raise _refuse(f'{name}: the encoding belongs to another freeze')
    _check_environment(name, done['environment'])
    got = {}
    for file, split, numbers, _ in plan:
        if pr.sha256(folder / file) != done['blocks'][file]['sha256']:
            raise _refuse(f'{name}: {file} has changed since it was encoded')
        V, _ = _read_block(folder / file, done['run_id'], split, numbers)
        n = sum(len(r['sentences']) for r in rows[split])
        got.setdefault(split, np.full((n, V.shape[1]), np.nan))[numbers] = V
    if not all(np.isfinite(V).all() for V in got.values()):
        raise _refuse(f'{name}: a sentence has no vector')
    return got, done


# --- evaluate -----------------------------------------------------------------------------------------------------

def _arm(V, train, read, pool_at) -> dict:
    """Both tasks for one model: predictions, neighbours and how the fit ended."""
    centred = {'train': pr.centre(unit(V['train'])[0], [r['abs'] for r in train]),
               'read': pr.centre(unit(np.concatenate([V['dev'], V['test']]))[0], [r['abs'] for r in read])}
    X, Z = pr._std(centred['train'], centred['read'])
    y = np.array([pr.LABELS.index(r['label']) for r in train])
    W, b, info = fit.minimise(X, y, len(pr.LABELS), L2, fit.MAX_ITER)
    P, short_train = unit(centred['train'][pool_at])
    Q, short_read = unit(centred['read'])
    return {'fit': info, 'roles': [pr.LABELS[i] for i in (Z @ W + b).argmax(axis=1)],
            'neighbours': pool_at[neighbours(Q, P)], 'zero_vectors': {'pool': short_train, 'read': short_read}}


def evaluate(at=PRODUCTION, merged=merged_on_main) -> dict:
    """Figures, intervals and readings of both tasks, once."""
    digest = _start(at, merged)
    target = Path(at.out) / 'results.json'
    if target.exists():
        raise _refuse('already evaluated')
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        return _evaluate(at, digest, target)


def _evaluate(at, digest, target) -> dict:
    rows = load_rows(at)
    train, read = pr.rows_of(rows['train']), read_rows(rows)
    pool_at = pool_rows([r['text'] for r in train], [r['text'] for r in read])
    y, abstract = [r['label'] for r in read], np.array([r['abs'] for r in read])
    train_roles = np.array([pr.LABELS.index(r['label']) for r in train])
    read_roles = np.array([pr.LABELS.index(lab) for lab in y])
    n = len(rows['dev']) + len(rows['test'])
    W, sizes = draw_weights(n), np.bincount(abstract, minlength=n)
    parts = {'all': np.arange(n), 'dev': np.arange(len(rows['dev'])), 'test': np.arange(len(rows['dev']), n)}
    encodings = {name: load_vectors(name, at, digest, rows) for name in NAMES}

    arms, predictions, draws = {}, {}, {}
    for name, (V, _) in encodings.items():
        got = _arm(V, train, read, pool_at)
        C = confusion(got['roles'], y, abstract, n)
        hit = hits(got['neighbours'], train_roles, read_roles)
        by_abstract = np.bincount(abstract, hit, minlength=n)

        def figures(part) -> dict:
            mine = np.flatnonzero(np.isin(abstract, parts[part]))
            return {'macro_f1': float(macro_f1(C[parts[part]].sum(0))),
                    'kappa': mi.kappa([got['roles'][i] for i in mine], [y[i] for i in mine]),
                    'p_at_5': float(_share(by_abstract[parts[part]].sum(), sizes[parts[part]].sum()))}
        whole = figures('all')
        f1, recall = role_f1(C.sum(0)), pr.recall(got['roles'], y)
        arms[name] = {
            'fit': got['fit'], 'zero_vectors': got['zero_vectors'],
            'task1': {'macro_f1': whole['macro_f1'], 'kappa': whole['kappa']}, 'task2': {'p_at_5': whole['p_at_5']},
            'beside': {'dev_test_apart': {p: figures(p) for p in ('dev', 'test')},
                       'roles': {lab: {'read_sentences': int((read_roles == i).sum()), 'f1': float(f1[i]),
                                       'recall': recall[lab],
                                       'p_at_5': float(hit[read_roles == i].mean() / K)
                                       if (read_roles == i).any() else None}
                                 for i, lab in enumerate(pr.LABELS)}}}
        predictions[name] = {'roles': got['roles'], 'neighbours': got['neighbours'].tolist()}
        draws[name] = {p: {'macro_f1': macro_f1(np.tensordot(W[:, a], C[a], 1)),
                           'p_at_5': _share(W[:, a] @ by_abstract[a], W[:, a] @ sizes[a])} for p, a in parts.items()}

    def against(name, part, key, have, base) -> dict:
        d = draws[name][part][key] - draws[BASELINE][part][key]
        kept = d[np.isfinite(d)]  # a draw without any abstract of the part has no P@5; it is left out and counted
        return {'difference': have[key] - base[key], 'interval': pr._q(kept.tolist()), 'left_out': len(d) - len(kept)}
    candidates_read = {}
    for name in CANDIDATES:
        mine, base = arms[name], arms[BASELINE]
        task1 = against(name, 'all', 'macro_f1', mine['task1'], base['task1'])
        task2 = against(name, 'all', 'p_at_5', mine['task2'], base['task2'])
        converged = mine['fit']['converged'] and base['fit']['converged']
        task1['reading'] = reading(task1['difference'], task1['interval'][0], converged)
        task2['reading'] = reading(task2['difference'], task2['interval'][0])
        done = encodings[name][1]
        candidates_read[name] = {
            'task1': task1, 'task2': task2, 'consequence': consequence(task1['reading'], task2['reading']),
            'beside': {**{k: done[k] for k in ('seconds_for_1000_words', 'peak_bytes', 'cut')},
                       'dev_test_apart': {p: {k: against(name, p, k, mine['beside']['dev_test_apart'][p],
                                                         base['beside']['dev_test_apart'][p])
                                              for k in ('macro_f1', 'p_at_5')} for p in ('dev', 'test')}}}
    result = {'row': ROW, 'freeze_sha256': digest,
              'basis': 'CSAbstruct dev and test, crowd labels of the dataset; no expert of this project judged anything',
              'read_sentences': len(read), 'read_abstracts': n, 'pool': len(pool_at),
              'left_out_of_the_pool': len(train) - len(pool_at), 'draws': DRAWS, 'seed': SEED,
              'runs': {name: done['run_id'] for name, (_, done) in encodings.items()},
              'candidates': candidates_read, 'arms': arms}
    _write_json(target, {**result, 'predictions': predictions})
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for cmd in ('fetch-models', 'count', 'freeze', 'verify-freeze', 'encode', 'evaluate'):
        p = sub.add_parser(cmd)
        for field in Paths._fields:
            p.add_argument(f'--{field}', type=Path, default=getattr(PRODUCTION, field))
        if cmd == 'verify-freeze':
            p.add_argument('--allow-step2-outputs', action='store_true')
        if cmd == 'encode':
            p.add_argument('--model', choices=NAMES, required=True)
    a = ap.parse_args(argv)
    at = Paths(*(getattr(a, f) for f in Paths._fields))
    if a.cmd == 'verify-freeze':
        got = verify_freeze(at, allow_step2=a.allow_step2_outputs)
    elif a.cmd == 'encode':
        got = encode(a.model, at)
    else:
        got = {'fetch-models': fetch_models, 'count': count, 'freeze': freeze, 'evaluate': evaluate}[a.cmd](at)
    print(json.dumps(got, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
