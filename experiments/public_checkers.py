"""BM-02: do the two support checkers agree with human labels on public data (row BM-02 of
docs/todo-08-evaluation.md, frozen by D-155; D-034, D-067, D-124, D-125)?

The row is the specification. Data: SciFact (Wadden et al. 2020), fetched once into the gitignored
``output/public/scifact/``. Part A: does a checker tell a supported claim from one that is not, the premise being the
whole abstract? Part B: does it rank the marked evidence sentences above the others better than plain similarity does?
A component check: no gate, no flag, no threshold, nothing about our own reports.

Callers, its own command line (unwired by design: a component check, D-155)::

    python -m experiments.public_checkers fetch | count | freeze | verify-freeze
    python -m experiments.public_checkers score --part checkers     # one RTX 3090, interpreter with torch
    python -m experiments.public_checkers score --part similarity   # CPU, interpreter with onnxruntime
    python -m experiments.public_checkers evaluate

``fetch`` alone uses the network (one GET); ``score`` runs with remote sockets denied.

Reused by import, not copied: MV-125's prompt, lengths, batching rule and control; MV-115's label indices, NLI polarity
control and snapshot pins; BM-04's encoder (``epistemic_corpus``) and opener (no proxy, no redirect). Importing those
modules defines path constants of private folders but opens no file there (tested). MV-125 and MV-115 make their
tokenizer calls inside ``score`` functions bound to private data, so those two calls are written out here.

What the row leaves open is fixed in ``CHOICES`` and is part of the freeze.

Scale (bounded by the pinned counts): 1,259 abstracts and the sentences of 508 of them for each checker, in batches
of at most 32 prompts under MV-125's bound; the corpus is read once and only cited abstracts are kept.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
import time
import urllib.request
import uuid

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_mv125_factcg_published_format_rescore as mv125
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import epistemic_corpus as ec
from experiments import move_tagger_multi as mtm
from experiments import preregistration
from experiments import public_roles
from service import candidates, embedder, normalize, vectors
from service import network_guard

ROW, GATE, DECISION = 'BM-02', 'public_checkers', 'D-155'
VERSION = 'public-checkers-v1'
REPO = Path(__file__).resolve().parent.parent
OUT = Path('/work/embed-write/output/public/scifact')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
CPU_PYTHON, GPU_PYTHON = mv125.CPU_PYTHON, mv125.TRAIN_PYTHON

# --- the data, as the row pins it ---------------------------------------------------------------------------------

HOST = 'scifact.s3-us-west-2.amazonaws.com'
URL = f'https://{HOST}/release/latest/data.tar.gz'
ARCHIVE = 'data.tar.gz'
ARCHIVE_BYTES = 3115079
ARCHIVE_SHA256 = '11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be'
FILES = {'claims_train.jsonl': 'f4c8fa82d8bd0653a9cc8d61a6ea48c25eacea64e90af5dbf390ebb1b74372f0',
         'claims_dev.jsonl': '86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217',
         'corpus.jsonl': 'b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62'}
MEMBER_DIR = 'data/'
# every file name of the archive, pinned when the one fetch showed it; only the three of FILES are ever read
LISTING = ('._data', *(f'data/{n}.jsonl' for n in ('claims_dev', 'claims_test', 'claims_train', 'corpus')),
           'data/cross_validation/._fold_1', 'data/cross_validation/._fold_4',
           *(f'data/cross_validation/fold_{k}/claims_{s}_{k}.jsonl' for k in range(1, 6) for s in ('dev', 'train')))
COUNTS = {'abstracts': 5183,
          'train': {'claims': 809, 'pairs': 919, 'SUPPORT': 370, 'CONTRADICT': 194, 'NO_EVIDENCE': 355},
          'dev': {'claims': 300, 'pairs': 340, 'SUPPORT': 138, 'CONTRADICT': 71, 'NO_EVIDENCE': 131}}
REPEATED = {'train': 0, 'dev': 1}  # dev claim 1245 lists one NO_EVIDENCE abstract twice; the row counts it twice
SPLITS = ('train', 'dev')
LABELS = ('SUPPORT', 'CONTRADICT', 'NO_EVIDENCE')
LICENCES = {'claims': 'CC BY 4.0', 'abstracts': 'ODC-By 1.0', 'source': 'github.com/allenai/scifact, LICENSE.md'}

# --- the models ---------------------------------------------------------------------------------------------------

CHECKERS = ('factcg', 'nli')
MODELS = {
    'factcg': {'dir': str(mv115.FACTCG_MODEL_DIR),
               'sha256': {**mv115.DEFAULT_EXPECTED_SHA256['factcg'],
                          **mv125.DEFAULT_EXPECTED_SHA256['factcg_snapshot_extra']}},
    'nli': {'dir': str(mv115.NLI_MODEL_DIR),
            'sha256': {**mv115.DEFAULT_EXPECTED_SHA256['deberta_nli'],  # and two small files MV-115 left unpinned
                       'added_tokens.json': 'cd0141b19e809eb963a8f8244fad72530233f729e1f6960d281e1fbb3537b2fb',
                       'special_tokens_map.json': 'fcfbeb4e25cd37fb5b8030406394253b245230fd3b552750092bab7d24d827da'}},
    # the three files BM-04 froze (output/public/csabstruct/freeze.json)
    'bge_m3': {'dir': str(public_roles.MODEL_DIR),
               'sha256': {'model.onnx': '97142bef4a6909ffd37adb83c63caa47a8f71f8bf8800f01734f388b98034769',
                          'model.onnx.data': '303112e49a08e26e450d7cf90c3fecf2978983433432db4d1bdc5eb2ecd8e1f0',
                          'tokenizer.json': '21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08'}},
}
CARD = 'NVIDIA GeForce RTX 3090'
PRECISION = 'bfloat16_autocast'
FACTCG_MAX, NLI_MAX = mv125.AUTHORS_MAX_LENGTH, mv115.MAX_LENGTH  # 2048, 512
REPORT_TOKENS = 512
BATCH = mv125.MV121_BATCH_SIZE  # 32
BLOCK = 128  # inputs written at once; an interrupted run continues at the first missing block

# --- the rules ----------------------------------------------------------------------------------------------------

BARS = {'auc_pass': 0.80, 'auc_low': 0.75, 'auc_fail': 0.70, 'map_pass': 0.05, 'map_fail': 0.02}
BOOT_SEED, DRAWS = 155002, 2000
READ_A = ('separates supported claims', 'does not separate them', 'not decided')
READ_B = ('finds evidence better than similarity', 'no better than similarity', 'not decided')
CONSEQUENCES = (
    'fails A or B: not offered again as evidence about support without a new reason in a decision',
    'passes both: while it is weak on our own pairs, this points at our model-built reference or at the genre; the '
    'reference is checked first when G-07 resumes after the scheme is frozen',
    'not decided: closes nothing; no second dataset without a new row')
RIVALS = ('bge_m3', 'word_overlap')
RULES = {
    'part_a': {'figure': 'ROC-AUC of SUPPORT against CONTRADICT and NO_EVIDENCE together, all pairs',
               READ_A[0]: 'AUC >= 0.80 and interval low >= 0.75', READ_A[1]: 'AUC < 0.70', READ_A[2]: 'otherwise'},
    'part_b': {'figure': 'mean average precision over the SUPPORT pairs, checker minus the better similarity rival',
               READ_B[0]: 'difference >= 0.05 and interval low > 0', READ_B[1]: 'difference < 0.02',
               READ_B[2]: 'otherwise'},
    'not_a_number': 'None, NaN, inf and bool meet no bar, so a figure that is one of them reads "not decided"; '
                    'evaluate refuses non-finite scores before any figure',
    'rounding': 'every reading is taken from the unrounded figures',
    'consequence': list(CONSEQUENCES),
}
CHOICES = {
    'repeated_citation': 'pairs are counted as the claims file lists them, which gives the 919 and 340 of the row; dev '
                         'claim 1245 lists one NO_EVIDENCE abstract twice, so 1,258 of the 1,259 pairs are distinct',
    'text': 'each sentence and claim is stripped at both ends, nothing else is changed; the title is not used',
    'abstract_as_premise': 'the sentences in file order joined by one space',
    'marked_sentences': 'the union of the sentence numbers of all rationales of the pair',
    'word_overlap': 'words are the runs of [a-z0-9] in the lower-cased text, each counted once; the score is the '
                    'share of the words of the claim that the sentence contains; 0 for a claim without words',
    'cosine': 'cosine of the BGE-M3 vectors of claim and sentence, each text embedded on its own',
    'ties_in_average_precision': 'the expected average precision over all orders of the tied sentences, in closed '
                                 'form; a random order is the case where every sentence is tied',
    'mean': 'every SUPPORT pair counts once',
    'auc_ties': 'a tie between a supported and another pair counts one half',
    'draws': 'default_rng(155002).integers(0, n, (2000, n)) over the n claims, train then dev in file order; '
             'one set of draws for both parts, all arms and all figures beside; quantiles 0.025 and 0.975; a draw in '
             'which a figure is not defined is left out of that figure and counted',
    'better_rival': 'the similarity rival with the higher mean average precision on all SUPPORT pairs, unrounded, '
                    'BGE-M3 on a tie; chosen once and kept in every draw',
    'cutoff': 'the train score c with the best balanced accuracy of "supported when the score is at least c", the '
              'lowest such c on a tie; applied unchanged to dev',
    'factcg_length': 'a prompt over 2048 tokens refuses the run before any score (D-125); a premise over 550 words, '
                     'where the authors would cut it into chunks, is scored whole and counted',
    'nli_length': 'over 512 tokens the premise alone is cut at its end; counted',
    'scores': 'FactCG: logit 1 minus logit 0; NLI: entailment logit minus contradiction logit',
    'control': 'FactCG: the 24 invented pairs and the margin rule of MV-125; NLI: the polarity check of MV-115. The '
               'two-pair FactCG check of MV-115 is not used: it expects an identical pair above 0, which holds for the '
               'plain-pair call and not for the published format',
}

STEP2_FILES = ('run.lock', 'run.json', 'control_check.json', 'blocks', 'scores_checkers.json',
               'scores_similarity.json', 'results.json')


def _refuse(msg) -> SystemExit:
    return SystemExit(f'refused: {msg}')


# --- fetch --------------------------------------------------------------------------------------------------------

def _check_url(url: str) -> None:
    try:
        network_guard.check_url(url, network_guard.NetworkPolicy.allow_remote([HOST]))
    except network_guard.NetworkGuardError as exc:
        raise _refuse(exc) from None
    if not url.startswith(f'https://{HOST}/'):
        raise _refuse(f'only https://{HOST}/')


def used_members(data: bytes) -> dict:
    """The three used files, read by exact name; nothing is extracted to disk."""
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        members = [m for m in tar.getmembers() if not m.isdir()]
        names = [m.name for m in members]
        unsafe = [n for n in names if n.startswith('/') or '\\' in n or '..' in n.split('/')]
        if unsafe or len(set(names)) != len(names) or any(not m.isreg() for m in members):
            raise _refuse(f'an unsafe archive member: {unsafe or "a repeated name or not a regular file"}')
        if sorted(names) != sorted(LISTING):
            raise _refuse(f'the archive members are not the pinned ones: {sorted(names)}')
        got = {m.name[len(MEMBER_DIR):]: tar.extractfile(m).read() for m in members
               if m.name in {MEMBER_DIR + f for f in FILES}}
    for name, want in FILES.items():
        if hashlib.sha256(got.get(name, b'')).hexdigest() != want:
            raise _refuse(f'{name} has another sha256 than the row')
    return got


def _checked_archive(data: bytes) -> bytes:
    if len(data) != ARCHIVE_BYTES:
        raise _refuse(f'the archive has {len(data)} bytes or more, not {ARCHIVE_BYTES}')
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise _refuse('the archive has another sha256 than the row')
    return data


def _write_bytes(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + '.part')
    part.write_bytes(data)
    part.replace(path)


def fetch(out=OUT, opener=None) -> dict:
    """One GET, checked before anything is unpacked; a checked archive already there is not fetched again."""
    out = Path(out)
    kept = out / ARCHIVE
    if kept.exists():
        if all((out / f).exists() for f in FILES):
            raise _refuse('already fetched')
        data = _checked_archive(kept.read_bytes())
    else:
        _check_url(URL)
        opener = opener or public_roles.default_opener()
        with opener.open(urllib.request.Request(URL, method='GET'), timeout=120) as resp:
            data = _checked_archive(resp.read(ARCHIVE_BYTES + 1))
        out.mkdir(parents=True, exist_ok=True)
        _write_bytes(kept, data)
    for name, raw in used_members(data).items():
        _write_bytes(out / name, raw)
    return {'archive_bytes': len(data), 'archive_sha256': ARCHIVE_SHA256, 'files': dict(FILES)}


# --- the pairs ----------------------------------------------------------------------------------------------------

def premise_of(sentences) -> str:
    return ' '.join(s.strip() for s in sentences)


def _rows(path):
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _label_and_marked(claim, doc, n) -> tuple[str, list]:
    rationales = claim['evidence'].get(str(doc))
    if rationales is None:
        return 'NO_EVIDENCE', []
    labels = {r['label'] for r in rationales}
    marked = sorted({i for r in rationales for i in r['sentences']})
    if not marked:
        raise _refuse(f'claim {claim["id"]}: evidence without a marked sentence')
    if len(labels) != 1 or not labels <= {'SUPPORT', 'CONTRADICT'}:
        raise _refuse(f'claim {claim["id"]}: more than one label, or an unknown label, in one pair')
    if any(not slow._is_strict_int(i) or not 0 <= i < n for i in marked):
        raise _refuse(f'claim {claim["id"]}: a marked sentence outside the abstract')
    return labels.pop(), marked


def load_data(out=OUT) -> dict:
    """Pairs of a claim and one cited abstract, train then dev, in file order."""
    out = Path(out)
    claims = [(s, c) for s in SPLITS for c in _rows(out / f'claims_{s}.jsonl')]
    if len({c['id'] for _, c in claims}) != len(claims):
        raise _refuse('a claim id appears more than once')
    cited = {d for _, c in claims for d in c['cited_doc_ids']}
    abstracts, n_abstracts = {}, 0
    for row in _rows(out / 'corpus.jsonl'):
        n_abstracts += 1
        if row['doc_id'] in cited:
            abstracts[row['doc_id']] = row['abstract']
    pairs = []
    for index, (split, c) in enumerate(claims):
        docs = c['cited_doc_ids']
        if not {str(d) for d in docs} >= set(c['evidence']):
            raise _refuse(f'claim {c["id"]}: evidence in an abstract that is not cited')
        for doc in docs:
            if doc not in abstracts:
                raise _refuse(f'claim {c["id"]}: a cited abstract is not in the corpus')
            sentences = [s.strip() for s in abstracts[doc]]
            if not sentences or not all(sentences) or not c['claim'].strip():
                raise _refuse(f'claim {c["id"]}: a blank claim, abstract or sentence')
            label, marked = _label_and_marked(c, doc, len(sentences))
            pairs.append({'claim_index': index, 'claim_id': c['id'], 'split': split, 'doc_id': doc,
                          'claim': c['claim'].strip(), 'sentences': sentences, 'label': label, 'marked': marked})
    return {'claims': [(s, c['id']) for s, c in claims], 'abstracts': n_abstracts, 'pairs': pairs}


def inputs_a(data) -> list:
    return [(premise_of(p['sentences']), p['claim']) for p in data['pairs']]


def support_pairs(data) -> list:
    return [p for p in data['pairs'] if p['label'] == 'SUPPORT']


def inputs_b(data) -> list:
    return [(s, p['claim']) for p in support_pairs(data) for s in p['sentences']]


def _data_hashes(out) -> dict:
    got = {n: mtm._sha256_file(Path(out) / n) for n in (ARCHIVE, *FILES)}
    if got != {ARCHIVE: ARCHIVE_SHA256, **FILES}:
        raise _refuse(f'a data file has another sha256 than the row: {got}')
    return got


def count(out=OUT) -> dict:
    """Refuses any hash or count that differs from the row. Counts only; no text is looked at or printed."""
    missing = [n for n in (ARCHIVE, *FILES) if not (Path(out) / n).is_file()]
    if missing:
        raise _refuse(f'missing {missing}; run fetch')
    hashes = _data_hashes(out)
    data = load_data(out)
    keys = [(p['split'], p['claim_id'], p['doc_id']) for p in data['pairs']]
    repeated = {s: sum(k[0] == s for k in keys) - sum(k[0] == s for k in set(keys)) for s in SPLITS}
    if repeated != REPEATED:
        raise _refuse(f'an abstract is cited twice by one claim, other than the pinned case: {repeated}')
    have = {'abstracts': data['abstracts']}
    for s in SPLITS:
        labels = [p['label'] for p in data['pairs'] if p['split'] == s]
        have[s] = {'claims': sum(x == s for x, _ in data['claims']), 'pairs': len(labels),
                   **{lab: labels.count(lab) for lab in LABELS}}
    if have != COUNTS:
        raise _refuse(f'counts differ from the row: {have}')
    return {'sha256': hashes, 'counts': have, 'repeated_pairs': repeated,
            'inputs': {'pairs': len(data['pairs']), 'support_pairs': len(support_pairs(data)),
                       'sentences': len(inputs_b(data))}}


# --- figures (pure) -----------------------------------------------------------------------------------------------

def words(text: str) -> set:
    return set(re.findall(r'[a-z0-9]+', text.lower()))


def word_overlap(claim: str, sentence: str) -> float:
    c = words(claim)
    return len(c & words(sentence)) / len(c) if c else 0.0


def average_precision(scores, marked) -> float:
    """Expected average precision over the orders of tied sentences (exact, per group of equal scores)."""
    scores, marked = list(scores), set(marked)
    before = hits = 0
    total = 0.0
    for value in sorted(set(scores), reverse=True):
        group = [i for i, s in enumerate(scores) if s == value]
        g, m = len(group), sum(i in marked for i in group)
        for j in range(g if m else 0):  # place j of the group holds a marked sentence with probability m / g
            others = j * (m - 1) / (g - 1) if g > 1 else 0.0
            total += m / g * (hits + 1 + others) / (before + j + 1)
        before, hits = before + g, hits + m
    return total / len(marked)


def random_precision(n: int, m: int) -> float:
    return average_precision([0.0] * n, range(m))


def _wins(scores, positive):
    s, y = np.asarray(scores, float), np.asarray(positive, bool)
    return (s[y][:, None] > s[~y][None, :]) + 0.5 * (s[y][:, None] == s[~y][None, :]), y


def roc_auc(scores, positive, weights=None):
    """Share of (positive, other) pairs in the right order, a tie one half; None without both kinds."""
    wins, y = _wins(scores, positive)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    total = w[y].sum() * w[~y].sum()
    return float(w[y] @ wins @ w[~y] / total) if total else None


def draw_weights(n_claims: int) -> np.ndarray:
    """How often each claim is drawn, one row per draw."""
    idx = np.random.default_rng(BOOT_SEED).integers(0, n_claims, (DRAWS, n_claims))
    return np.stack([np.bincount(row, minlength=n_claims) for row in idx]).astype(float)


def _ratio(num, den) -> np.ndarray:
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)


def draw_means(values, claim_index, weights) -> np.ndarray:
    w = weights[:, np.asarray(claim_index, int)]
    return _ratio(w @ np.asarray(values, float), w.sum(1))


def draw_aucs(scores, positive, claim_index, weights) -> np.ndarray:
    wins, y = _wins(scores, positive)
    w = weights[:, np.asarray(claim_index, int)]
    return _ratio(((w[:, y] @ wins) * w[:, ~y]).sum(1), w[:, y].sum(1) * w[:, ~y].sum(1))


def interval(draws) -> dict:
    d = np.asarray(draws, float)
    kept = d[~np.isnan(d)]
    low, high = (float(x) for x in np.quantile(kept, [0.025, 0.975])) if len(kept) else (None, None)
    return {'low': low, 'high': high, 'left_out': int(len(d) - len(kept))}


def balanced_accuracy(scores, positive, cutoff) -> float:
    said, y = np.asarray(scores, float) >= cutoff, np.asarray(positive, bool)
    return float((said[y].mean() + (~said[~y]).mean()) / 2)


def best_cutoff(scores, positive) -> float:
    return max(sorted(set(scores)), key=lambda c: balanced_accuracy(scores, positive, c))  # the first, so lowest


def reading_a(auc, low) -> str:
    num = g05._is_finite_num
    if num(auc) and num(low) and auc >= BARS['auc_pass'] and low >= BARS['auc_low']:
        return READ_A[0]
    return READ_A[1] if num(auc) and auc < BARS['auc_fail'] else READ_A[2]


def reading_b(difference, low) -> str:
    num = g05._is_finite_num
    if num(difference) and num(low) and difference >= BARS['map_pass'] and low > 0:
        return READ_B[0]
    return READ_B[1] if num(difference) and difference < BARS['map_fail'] else READ_B[2]


def consequence(a: str, b: str) -> str:
    if a not in READ_A or b not in READ_B:
        raise _refuse('not a reading of this row')
    if a == READ_A[1] or b == READ_B[1]:
        return CONSEQUENCES[0]
    return CONSEQUENCES[1] if (a, b) == (READ_A[0], READ_B[0]) else CONSEQUENCES[2]


def better_rival(means: dict) -> str:
    return max(RIVALS, key=lambda r: means[r])  # the first of RIVALS on a tie


# --- freeze -------------------------------------------------------------------------------------------------------

def code_hashes() -> dict:
    """Every file of this repository whose functions run in ``score`` or ``evaluate`` (tested by tracing)."""
    modules = (g05, mv115, mv125, slow, ood, ec, mtm, public_roles, preregistration, candidates, embedder, normalize,
               vectors, network_guard)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {str(f.resolve().relative_to(REPO)): mtm._sha256_file(f) for f in sorted(files)}


def _model_hashes() -> dict:
    got = {}
    for name, m in MODELS.items():
        got[name] = mv115._verify_file_hashes_realpath(Path(m['dir']), tuple(m['sha256']), m['sha256'], name)
    return got


def step2_commands(out, record) -> dict:
    with contextlib.suppress(ValueError):
        record = Path(record).resolve().relative_to(REPO)
    where = f'--out {out} --record {record}'

    def cmd(claims, minutes, note, python, what, env=''):
        n = [c.split(':')[1] for c in claims if c.startswith('cpu:')][0]
        return (f'/work/gpuqueue/bin/gq run {" ".join(f"-c {c}" for c in claims)} -e {minutes}m '
                f'-n "embed-write BM-02 {note} (thread cap {n})" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
                f'OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} {env}'
                f'{python} -m experiments.{GATE} {what} {where}')
    offline = 'RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
    return {
        'verify_freeze': cmd(['cpu:2'], 3, 'verify-freeze', CPU_PYTHON, 'verify-freeze'),
        'score_checkers': cmd(['gpu.3090:1', 'cpu:2'], 8, 'step 2 score checkers', GPU_PYTHON,
                              'score --part checkers', offline),
        'score_similarity': cmd(['cpu:4'], 20, 'step 2 score similarity', CPU_PYTHON, 'score --part similarity'),
        'evaluate': cmd(['cpu:2'], 5, 'step 2 evaluate', CPU_PYTHON, 'evaluate'),
    }


def _spec() -> dict:
    return {
        'row': ROW, 'gate': GATE, 'decision': DECISION, 'version': VERSION,
        'component_check': 'no gate, no flag, no threshold, nothing about our own reports',
        'step2_run': False, 'dataset_scores_made': 0, 'gpu_runs': 0,
        'data': {'url': URL, 'archive_bytes': ARCHIVE_BYTES, 'listing': list(LISTING), 'licences': LICENCES,
                 'counts': COUNTS, 'repeated_pairs': REPEATED},
        'bars': BARS, 'rules': RULES, 'choices': CHOICES, 'boot_seed': BOOT_SEED, 'draws': DRAWS,
        'checkers': {'factcg': {'model': mv115.FACTCG_MODEL_ID, 'max_tokens': FACTCG_MAX,
                                'template': mv125.PRIMARY_CALL,
                                'prompt_sha256': mv125.template_sha256(mv125.PRIMARY_CALL)},
                     'nli': {'model': mv115.NLI_MODEL_ID, 'max_tokens': NLI_MAX}},
        'card': CARD, 'precision': PRECISION,
        'batching': {'inputs_per_batch_at_most': BATCH, 'n_times_longest_squared_at_most': mv125.BATCH_QUADRATIC_CAP,
                     'block': BLOCK},
        'step2_files': list(STEP2_FILES),
    }


def _pinned(out, record) -> dict:
    return json.loads(json.dumps({
        **_spec(), 'inputs': count(out)['inputs'], 'step2_commands': step2_commands(out, record),
        'data_sha256': _data_hashes(out), 'model_sha256': _model_hashes(), 'code_sha256': code_hashes()}))


def _present(out) -> set:
    return {p.name for p in Path(out).iterdir()}


def freeze(out=OUT, record=RECORD) -> dict:
    """Write ``freeze.json`` and the run record. Hashes, counts and rules; no model is loaded."""
    out = Path(out)
    if out.exists() and _present(out) & set(STEP2_FILES):
        raise _refuse('a step 2 output exists; the freeze stands')
    body = _pinned(out, record)
    ood._atomic_json(out / 'freeze.json', body)
    ood._atomic_json(Path(record), {'status': 'frozen', 'freeze_sha256': mtm._sha256_file(out / 'freeze.json'), **body})
    return body


def verify_freeze(out=OUT, record=RECORD, allow_step2=False) -> dict:
    out, record = Path(out), Path(record)
    frozen = mtm._load_json(out / 'freeze.json', 'freeze.json')
    digest = mtm._sha256_file(out / 'freeze.json')
    rec = mtm._load_json(record, 'the run record')
    if rec != {'status': 'frozen', 'freeze_sha256': digest, **frozen}:
        raise _refuse('the run record does not match freeze.json')
    if frozen.get('code_sha256') != code_hashes():
        raise _refuse('a code file has changed since the freeze')
    present = _present(out)
    if present & set(STEP2_FILES) and not allow_step2:
        raise _refuse('a step 2 output exists')
    unknown = {n for n in present if not n.endswith('.tmp')} - {'freeze.json', ARCHIVE, *FILES, *STEP2_FILES}
    if unknown:
        raise _refuse(f'unknown files {sorted(unknown)}')
    now = _pinned(out, record)
    if now != frozen:
        differs = sorted(k for k in {*now, *frozen} if now.get(k) != frozen.get(k))
        raise _refuse(f'field {differs} differs from the freeze')
    return {'ok': True, 'row': ROW, 'freeze_sha256': digest, 'record_sha256': mtm._sha256_file(record),
            'files': sorted(present)}


# --- score: the two checkers --------------------------------------------------------------------------------------

def encode_factcg(tok, premises, claims):
    """The authors' inference call, as MV-125 makes it (D-124 item 1)."""
    return tok([mv125.build_prompt(p, c, mv125.PRIMARY_CALL) for p, c in zip(premises, claims)], max_length=FACTCG_MAX,
               truncation=mv125.AUTHORS_TRUNCATION, padding=mv125.AUTHORS_PADDING, return_tensors='pt')


def encode_nli(tok, premises, claims):
    """MV-115's pair call; ``only_first`` because only the premise may be cut."""
    return tok(list(premises), list(claims), max_length=NLI_MAX, truncation='only_first', padding=True,
               return_tensors='pt')


class _Checker:
    def __init__(self, name, device, amp):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        folder = MODELS[name]['dir']
        self.name, self.device, self.amp = name, device, amp
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        if name == 'factcg':
            self.tok.pad_token = self.tok.eos_token  # as the authors' code and MV-125 set it
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).to(device).eval()
        self.id2label = dict(self.model.config.id2label)

    def lengths(self, premises, claims) -> list:
        """Token counts without truncation."""
        if self.name == 'factcg':
            args = ([mv125.build_prompt(p, c, mv125.PRIMARY_CALL) for p, c in zip(premises, claims)],)
        else:
            args = (list(premises), list(claims))
        return [len(x) for x in self.tok(*args, truncation=False, padding=False)['input_ids']]

    def logits(self, premises, claims) -> np.ndarray:
        import torch
        enc = (encode_factcg if self.name == 'factcg' else encode_nli)(self.tok, premises, claims)
        names = list(enc) if self.name == 'factcg' else ['input_ids', 'attention_mask']  # as each audited call does
        with torch.no_grad(), self.amp():
            out = self.model(**{k: enc[k].to(self.device) for k in names}).logits
        return out.float().cpu().numpy().astype(np.float64)


class Runtime:
    """Both checkers on one device. On a CPU it serves only a trial on invented text: ``score`` refuses it."""

    def __init__(self):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
        import torch
        import transformers
        cuda = torch.cuda.is_available()
        bf16 = cuda and torch.cuda.is_bf16_supported()
        self.environment = {'card': torch.cuda.get_device_name(0) if cuda else None,
                            'precision': PRECISION if bf16 else 'other', 'torch': torch.__version__,
                            'transformers': transformers.__version__}
        self._cuda, self._torch = cuda, torch
        self.checkers = {}

    def load(self):
        torch = self._torch
        amp = ((lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if self._cuda else contextlib.nullcontext)
        self.checkers = {n: _Checker(n, 'cuda' if self._cuda else 'cpu', amp) for n in CHECKERS}


def score_of(name, logits) -> np.ndarray:
    z = np.asarray(logits, float)
    if z.ndim != 2 or z.shape[1] != (2 if name == 'factcg' else 3) or not np.isfinite(z).all():
        raise _refuse(f'{name}: logits of the wrong shape or not finite')
    if name == 'factcg':
        return z[:, mv115.FACTCG_GROUNDED_LABEL_IDX] - z[:, mv115.FACTCG_UNGROUNDED_LABEL_IDX]
    return z[:, mv115.NLI_ENTAIL_LABEL_IDX] - z[:, mv115.NLI_CONTRA_LABEL_IDX]


def run_controls(checkers) -> dict:
    """Invented pairs through both checkers; refuses unless both behave."""
    by_class = {}
    for cls, pairs in mv125.control_pairs().items():
        by_class[cls] = score_of('factcg', checkers['factcg'].logits(*zip(*pairs))).tolist()
    factcg = mv125.evaluate_control_call(by_class)
    if factcg['verdict'] != mv125.CONTROL_SEPARATES:
        raise _refuse(f'the FactCG control does not separate entailed from unrelated pairs: {factcg}')
    pairs = [mv115.POLARITY_ENTAILED_PAIR, mv115.POLARITY_CONTRADICTED_PAIR]
    nli = mv115.check_nli_polarity_logits(checkers['nli'].logits(*zip(*pairs)), id2label=checkers['nli'].id2label)
    return {'factcg': {**factcg, 'scores': by_class}, 'nli': nli}


@contextlib.contextmanager
def run_lock(out):
    """Held by one scoring process; the system frees it when the process ends, however it ends."""
    with open(Path(out) / 'run.lock', 'a') as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise _refuse('a scoring run is already running') from None
        yield


def _run_id(out, digest, environment) -> str:
    """A new run, or the interrupted one when the freeze and the environment are the same."""
    path = Path(out) / 'run.json'
    lease = slow._active_lease_id()
    if path.exists():
        run = mtm._load_json(path, 'run.json')
        if run['freeze_sha256'] != digest or run['environment'] != environment:
            raise _refuse('the interrupted run had another freeze or environment; two runs are never mixed')
        run['leases'].append(lease)
    else:
        if (Path(out) / 'blocks').exists():
            raise _refuse('blocks of another run exist without run.json')
        run = {'run_id': uuid.uuid4().hex, 'freeze_sha256': digest, 'environment': environment, 'leases': [lease]}
    ood._atomic_json(path, run)
    return run['run_id']


def _lengths_report(name, inputs, lengths) -> dict:
    limit = FACTCG_MAX if name == 'factcg' else NLI_MAX
    return {'inputs': len(inputs), 'max_tokens': max(lengths), 'over_512': sum(n > REPORT_TOKENS for n in lengths),
            'truncated': sum(n > limit for n in lengths)}


def _score_block(checker, inputs, lengths) -> list:
    got = []
    cut = [min(n, NLI_MAX) for n in lengths] if checker.name == 'nli' else lengths
    for start, stop in mv125.form_batches(cut, BATCH):
        got += score_of(checker.name, checker.logits(*zip(*inputs[start:stop]))).tolist()
    return got


def _all_blocks(out, checker, part, inputs, lengths, stamp) -> list:
    scores = []
    for start in range(0, len(inputs), BLOCK):
        path = Path(out) / 'blocks' / f'{checker.name}-{part}-{start:05d}.json'
        stop = min(start + BLOCK, len(inputs))
        key = {**stamp, 'checker': checker.name, 'part': part, 'start': start, 'stop': stop}
        if path.exists():
            block = mtm._load_json(path, path.name)
            if {k: block.get(k) for k in key} != key or len(block['scores']) != stop - start:
                raise _refuse(f'{path.name} belongs to another run')
        else:
            block = {**key, 'scores': _score_block(checker, inputs[start:stop], lengths[start:stop])}
            ood._atomic_json(path, block)
        scores += block['scores']
    return scores


def score_checkers(out=OUT, record=RECORD, load=Runtime) -> dict:
    """Controls first, then both parts for both checkers; continues an interrupted run block by block."""
    out, started = Path(out), time.time()
    digest = verify_freeze(out, record, allow_step2=True)['freeze_sha256']
    with run_lock(out), network_guard.guard_sockets(network_guard.NetworkPolicy()):
        if (out / 'scores_checkers.json').exists():
            raise _refuse('the checkers have already scored')
        runtime = load()
        env = runtime.environment
        if env['card'] != CARD or env['precision'] != PRECISION:
            raise _refuse(f'needs an RTX 3090 in bfloat16, got {env}')
        runtime.load()
        controls = run_controls(runtime.checkers)
        stamp = {'run_id': _run_id(out, digest, env), 'freeze_sha256': digest}
        ood._atomic_json(out / 'control_check.json', {**stamp, 'environment': env, 'controls': controls})

        data = load_data(out)
        inputs = {'A': inputs_a(data), 'B': inputs_b(data)}
        lengths = {n: {p: c.lengths(*zip(*x)) for p, x in inputs.items()} for n, c in runtime.checkers.items()}
        longest = max(max(v) for v in lengths['factcg'].values())
        if longest > FACTCG_MAX:
            raise _refuse(f'a FactCG prompt has {longest} tokens, over 2048 (D-125); nothing was scored')
        scores = {n: {p: _all_blocks(out, c, p, x, lengths[n][p], stamp) for p, x in inputs.items()}
                  for n, c in runtime.checkers.items()}
        result = {**stamp, 'environment': env, 'leases': mtm._load_json(out / 'run.json', 'run.json')['leases'],
                  'lengths': {n: {p: _lengths_report(n, inputs[p], v) for p, v in by.items()}
                              for n, by in lengths.items()},
                  'premises_over_550_words': sum(len(p.split()) > mv125.AUTHORS_CHUNK_WORD_TOKENS
                                                 for p, _ in inputs['A']),
                  'seconds_of_last_session': time.time() - started, 'scores': scores}
        ood._atomic_json(out / 'scores_checkers.json', result)
    return {k: v for k, v in result.items() if k != 'scores'}


# --- score: the similarity rivals ---------------------------------------------------------------------------------

def _bge_m3(texts) -> np.ndarray:
    threads = int(os.environ.get('OMP_NUM_THREADS', '2'))
    return ec.vectors(ec.bge_m3(MODELS['bge_m3']['dir'], threads), texts)


def score_similarity(out=OUT, record=RECORD, encode=_bge_m3) -> dict:
    """BGE-M3 cosine and word overlap for part B. One pass, written at the end; interrupted, it starts again."""
    out, started = Path(out), time.time()
    digest = verify_freeze(out, record, allow_step2=True)['freeze_sha256']
    if (out / 'scores_similarity.json').exists():
        raise _refuse('the similarity rivals have already scored')
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        inputs = inputs_b(load_data(out))
        texts = sorted({t for pair in inputs for t in pair})
        at = {t: i for i, t in enumerate(texts)}
        V = np.asarray(encode(texts), float)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        cosine = [float(V[at[s]] @ V[at[c]]) for s, c in inputs]
        result = {'freeze_sha256': digest, 'lease': slow._active_lease_id(), 'seconds': time.time() - started,
                  'scores': {'bge_m3': cosine, 'word_overlap': [word_overlap(c, s) for s, c in inputs]}}
    ood._atomic_json(out / 'scores_similarity.json', result)
    return {k: v for k, v in result.items() if k != 'scores'}


# --- evaluate -----------------------------------------------------------------------------------------------------

def _load_scores(path, digest, names, sizes) -> dict:
    if not path.exists():
        raise _refuse(f'{path.name} is missing: that part of score has not finished')
    body = mtm._load_json(path, path.name)
    if body.get('freeze_sha256') != digest or set(body['scores']) != set(names):
        raise _refuse(f'{path.name}: the scores belong to another freeze or name other arms')
    for arm in body['scores'].values():
        lists = arm if isinstance(arm, dict) else {'B': arm}
        for part, values in lists.items():
            if len(values) != sizes[part] or not all(g05._is_finite_num(v) for v in values):
                raise _refuse(f'{path.name}: scores are missing or not finite')
    return body


def _auc_block(scores, pairs, W, keep) -> dict:
    """AUC of SUPPORT against the other kept pairs, on the shared draws."""
    at = [i for i, p in enumerate(pairs) if keep(p)]
    s, y = [scores[i] for i in at], [pairs[i]['label'] == 'SUPPORT' for i in at]
    return {'auc': roc_auc(s, y), 'interval': interval(draw_aucs(s, y, [pairs[i]['claim_index'] for i in at], W)),
            'pairs': len(at)}


def _part_a(scores, pairs, W) -> dict:
    main = _auc_block(scores, pairs, W, lambda p: True)
    by = {s: ([x for x, p in zip(scores, pairs) if p['split'] == s],
              [p['label'] == 'SUPPORT' for p in pairs if p['split'] == s]) for s in SPLITS}
    cut = best_cutoff(*by['train'])
    return {**main, 'reading': reading_a(main['auc'], main['interval']['low']), 'beside': {
        'support_against_contradict': _auc_block(scores, pairs, W, lambda p: p['label'] != 'NO_EVIDENCE'),
        'support_against_no_evidence': _auc_block(scores, pairs, W, lambda p: p['label'] != 'CONTRADICT'),
        **{s: _auc_block(scores, pairs, W, lambda p, s=s: p['split'] == s) for s in SPLITS},
        'cutoff': {'from_train': cut, **{f'balanced_accuracy_{s}': balanced_accuracy(*by[s], cut) for s in SPLITS}}}}


def evaluate(out=OUT, record=RECORD) -> dict:
    """Figures, intervals and readings of both parts, once."""
    out = Path(out)
    digest = verify_freeze(out, record, allow_step2=True)['freeze_sha256']
    if (out / 'results.json').exists():
        raise _refuse('already evaluated')
    data = load_data(out)
    pairs, support = data['pairs'], support_pairs(data)
    sizes = {'A': len(pairs), 'B': len(inputs_b(data))}
    checkers = _load_scores(out / 'scores_checkers.json', digest, CHECKERS, sizes)
    similarity = _load_scores(out / 'scores_similarity.json', digest, RIVALS, sizes)
    W = draw_weights(len(data['claims']))
    claim_index = [p['claim_index'] for p in support]

    def precisions(scores) -> list:
        got, at = [], 0
        for p in support:
            got.append(average_precision(scores[at:at + len(p['sentences'])], p['marked']))
            at += len(p['sentences'])
        return got
    ap = {**{n: precisions(checkers['scores'][n]['B']) for n in CHECKERS},
          **{r: precisions(similarity['scores'][r]) for r in RIVALS},
          'random': [random_precision(len(p['sentences']), len(p['marked'])) for p in support]}
    means = {n: float(np.mean(v)) for n, v in ap.items()}
    draws = {n: draw_means(v, claim_index, W) for n, v in ap.items()}
    rival = better_rival(means)

    def against(name, other) -> dict:
        return {'difference': means[name] - means[other], 'interval': interval(draws[name] - draws[other])}

    def by_split(name) -> dict:
        return {s: float(np.mean([v for v, p in zip(ap[name], support) if p['split'] == s])) for s in SPLITS}
    result = {'row': ROW, 'freeze_sha256': digest, 'run_id': checkers['run_id'],
              'basis': 'SciFact train and dev, human labels of the dataset; no expert of this project judged anything',
              'claims': len(data['claims']), 'draws': DRAWS, 'boot_seed': BOOT_SEED, 'better_rival': rival,
              'rivals': {n: {'map': means[n], 'interval': interval(draws[n]), 'by_split': by_split(n)}
                         for n in (*RIVALS, 'random')},
              'lengths': checkers['lengths'], 'premises_over_550_words': checkers['premises_over_550_words'],
              'checkers': {}}
    for name in CHECKERS:
        a = _part_a(checkers['scores'][name]['A'], pairs, W)
        main, chance = against(name, rival), against(name, 'random')
        low, high = chance['interval']['low'], chance['interval']['high']
        b = {'map': means[name], 'interval': interval(draws[name]), 'pairs': len(support),
             'against_better_rival': {'rival': rival, **main},
             'reading': reading_b(main['difference'], main['interval']['low']),
             'against_random': {**chance, 'interval_includes_0': low <= 0 <= high},
             'beside': {'against_each_rival': {r: against(name, r) for r in RIVALS}, 'by_split': by_split(name)}}
        result['checkers'][name] = {'part_a': a, 'part_b': b, 'consequence': consequence(a['reading'], b['reading'])}
    ood._atomic_json(out / 'results.json', result)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('fetch', 'count', 'freeze', 'verify-freeze', 'score', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=OUT)
        if name not in ('fetch', 'count'):
            p.add_argument('--record', type=Path, default=RECORD)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2-outputs', action='store_true')
        if name == 'score':
            p.add_argument('--part', choices=('checkers', 'similarity'), required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'fetch':
        got = fetch(a.out)
    elif a.cmd == 'count':
        got = count(a.out)
    elif a.cmd == 'freeze':
        freeze(a.out, a.record)
        got = {'freeze_sha256': mtm._sha256_file(a.out / 'freeze.json')}
    elif a.cmd == 'verify-freeze':
        got = verify_freeze(a.out, a.record, allow_step2=a.allow_step2_outputs)
    elif a.cmd == 'score':
        got = (score_checkers if a.part == 'checkers' else score_similarity)(a.out, a.record)
    else:
        got = evaluate(a.out, a.record)
    print(json.dumps(got, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
