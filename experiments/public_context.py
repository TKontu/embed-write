"""BM-07: does context help BGE-M3 carry sentence roles that people labelled (row BM-07 of
docs/todo-08-evaluation.md, frozen by D-157; D-034, D-156)?

The row is the specification. Data, tasks and bars are BM-06's; one encoder, four arms: the sentence alone (S), with the
sentence before it as a prefix (P), late chunking over the abstract (L), and the sentence alone with the mean over its
tokens (M), the control for L. A component check: no gate, no flag, no default, nothing about our own reports.

Callers, its own command line (unwired by design: a component check, D-157). No command uses the network::

    python -m experiments.public_context count | freeze | verify-freeze   # CPU; ``freeze`` needs onnxruntime
    python -m experiments.public_context encode                           # one RTX 3090, interpreter with torch
    python -m experiments.public_context evaluate                         # CPU

Reused by import, not copied: BM-06's loading, pool, vectors of length 1, macro-F1, neighbours, P@5, readings' form and
run files (``public_encoders``); BM-04's position and length columns, centring, standardising and draws
(``public_roles``); BM-05's fit (``public_roles_fit.minimise``); the prefix (``arms.contextual_prefix``). Late chunking
is ``arms.late_chunking``'s definition in a faster form, which a test holds equal to ``late_chunk``.

What the row leaves open is fixed in ``CHOICES`` and is part of the freeze.

Memory: the hidden states of one batch (32 abstracts of some 1,300 tokens at most: about 170 MB) and the vectors of all
four arms (4 x 14,708 x 1,024 in float32: about 240 MB); ``evaluate`` makes float64 copies of one arm at a time.
"""
from __future__ import annotations

import argparse
from collections import namedtuple
import contextlib
from importlib import metadata
import io
import json
import os
from pathlib import Path

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import moves_inventory as mi
from experiments import public_encoders as pe
from experiments import public_roles as pr
from experiments import public_roles_fit as fit
from experiments.arms import contextual_prefix, late_chunking
from experiments.arms.contextual_prefix import build_prefixed_text
from service import candidates, embedder, network_guard, normalize, vectors

ROW, GATE, DECISION = 'BM-07', 'public_context', 'D-157'
VERSION = 'public-context-v1'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MODEL, REVISION = 'BAAI/bge-m3', '5617a9f61b028005a4858fdac845db406aefb181'
Paths = namedtuple('Paths', 'data out model onnx record')
PRODUCTION = Paths(
    data=pr.OUT, out=pr.OUT / 'bm07',
    model=Path('~/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots').expanduser() / REVISION,
    onnx=pr.MODEL_DIR, record=HERE / 'preregistration' / f'{GATE}.json')
MODEL_SHA256 = {  # every file of the snapshot folder
    'config.json': '26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa',
    'pytorch_model.bin': 'b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38',
    'sentencepiece.bpe.model': 'cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865',
    'special_tokens_map.json': '8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835',
    'tokenizer.json': '21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08',
    'tokenizer_config.json': 'a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4'}

ARMS = ('S', 'P', 'L', 'M')
BASE = 'S'
POOLING = {'S': 'first', 'P': 'first', 'L': 'mean', 'M': 'mean'}
READ_AGAINST_BASE = (('P', 'S'), ('L', 'S'))
BESIDE = (('L', 'M'), ('M', 'S'))
MAX_TOKENS, BATCH, BLOCK = 8192, pe.BATCH, pe.BLOCK
ONNX_TOLERANCE = 1e-4
REFERENCE = 'invented-onnx.npy'
CONTEXTS = ('The notes were written on the same day.', 'A second group had already left for the coast by then.')

# --- the rules ----------------------------------------------------------------------------------------------------

SEED = 91000106
READINGS = ('better than the sentence alone', 'no better than the sentence alone', 'not decided')
AS_BM06 = {**dict(zip(READINGS, pe.READINGS)), pe.NOT_CONVERGED: pe.NOT_CONVERGED}
CONSEQUENCES = (
    'better on both tasks: the arm is measured first on our own roles once the scheme is frozen, and is named to the '
    'operator with G-03',
    'no better on both: it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason',
    'it stays on the list of G-03.2 undecided; no other prefix, length or pooling without a new row')
OPPOSITE = ("if L minus M and M minus S have opposite signs, MV-92's fall cannot be read as the effect of context")
RULES = {
    READINGS[0]: 'difference >= 0.03 and the lower end of its interval > 0', READINGS[1]: 'difference < 0.01',
    READINGS[2]: 'otherwise', pe.NOT_CONVERGED: 'task 1 only, read first: the fit of the arm or of S',
    'difference': 'P minus S and L minus S, unrounded; a difference or interval end that is no finite number refuses',
    'consequence': list(CONSEQUENCES), 'opposite_signs': OPPOSITE}
ARM_RULES = {
    'S': 'the sentence alone, first token',
    'P': "contextual_prefix.build_prefixed_text with its defaults, the context being the one sentence before it in the "
         'abstract (stripped, its first 256 characters, a blank line, then the sentence); the first sentence of an '
         'abstract has none; first token',
    'L': "the abstract's sentences joined by one space and encoded once; the mean over the tokens that overlap the "
         'sentence',
    'M': 'the sentence alone; the mean over its tokens without the special ones'}
CHOICES = {
    'seed': f'default_rng({SEED}).integers(0, n, (2000, n)) over the n read abstracts, dev then test in file order; '
            'one set of draws for every arm, both tasks and the figures beside; quantiles 0.025 and 0.975',
    'too_long': 'cut at the end at 8,192 tokens, the end token kept, and counted for each arm; a sentence that then '
                'has no token in L or M refuses',
    'batch': '32 inputs at most, padded on the right to the longest; inputs of one arm and split in order of length in '
             'characters, shortest first, as BM-06 orders them; an input is a sentence, in L an abstract',
    'order': 'arms S, P, L, M, each with a pass of its own in one run on one card; splits train, dev, test',
    'number_format': 'float32 weights and arithmetic, PyTorch scaled-dot-product attention; pooling and figures in '
                     'float64',
    'special_tokens': 'the first token is the start token the tokenizer adds; start, end and padding tokens cover no '
                      'characters and take part in no mean',
    'tokens_of_a_sentence': 'a token counts for a sentence when their characters overlap, each such token once with '
                            'the same weight; one that crosses a boundary counts for both sentences; one that lies '
                            'only in the joining space counts for none; two tokens that share characters (the '
                            'tokenizer sometimes gives the word mark a token of its own on the first letter of the '
                            'word) both count, as in MV-92, where late_chunk as it stands refuses its input; M is L '
                            'for an abstract that is the sentence alone',
    'task1': "BM-04's 45 columns of position and length (cut points from train), then the centred vectors, each column "
             "standardised on the train rows, then BM-05's minimise; equal scores go to the first label in the order "
             'of the dataset table',
    'same_fifth': 'fifth of sentence i of n, counted from 0: min(4, floor(5 i / n)), as in the position columns; the '
                  'share over all five neighbours of all read sentences',
    'opposite_signs': 'for each task, one difference above 0 and the other under 0, unrounded; decides nothing',
    'bm06': "if bm06/results.json exists: S from the vectors alone and S's P@5, minus BM-06's BGE-M3; its sha256 is "
            'noted',
    'as_bm06': {k: pe.CHOICES[k] for k in ('same_text', 'macro_f1', 'zero_vectors', 'ties', 'share')},
    'check': f'on BM-06\'s invented sentences, each after the same invented sentence: in every arm each paraphrase '
             f'nearer by cosine than the unrelated sentence, and alone or in a batch no entry of a vector of length 1 '
             f'differs by more than {pe.BATCH_TOLERANCE}; S differs from the ONNX copy by at most {ONNX_TOLERANCE} in '
             f'any entry; in P and L the context, and another context, changes every vector by more than '
             f'{pe.BATCH_TOLERANCE} in some entry; without context P is S and L is M within {pe.BATCH_TOLERANCE}'}


_refuse = pe._refuse


def reading(difference, low, converged=True) -> str:
    """BM-06's bars and order, in the words of this row."""
    got = pe.reading(difference, low, converged)
    return next(mine for mine, theirs in AS_BM06.items() if theirs == got)


def consequence(task1, task2) -> str:
    if task1 not in AS_BM06 or task2 not in READINGS:
        raise _refuse('not a reading of this row')
    return CONSEQUENCES[pe.CONSEQUENCES.index(pe.consequence(AS_BM06[task1], AS_BM06[task2]))]


def opposite(context, pooling) -> bool:
    return context > 0 > pooling or context < 0 < pooling


def draw_weights(n) -> np.ndarray:
    """How often each abstract is drawn, one row for each draw (BM-04's draws, this row's seed)."""
    return np.stack(pr._boot_weights(range(n), n, SEED, pe.DRAWS))


# --- what each arm reads ------------------------------------------------------------------------------------------

Input = namedtuple('Input', 'text spans numbers')  # the characters of each sentence in the text, and its number


def inputs(arm, abstracts) -> list:
    """The inputs of one arm over the abstracts of one split; sentences are numbered through the split."""
    if arm not in ARMS:
        raise _refuse(f'no arm {arm!r}')
    got, number = [], 0
    for r in abstracts:
        sentences = r['sentences']
        numbers = tuple(range(number, number + len(sentences)))
        number += len(sentences)
        if arm == 'L':
            spans, start = [], 0
            for s in sentences:
                spans.append((start, start + len(s)))
                start += len(s) + 1
            got.append(Input(' '.join(sentences), tuple(spans), numbers))
            continue
        for i, s in enumerate(sentences):
            text = build_prefixed_text(s, sentences[i - 1:i] if i else []) if arm == 'P' else s
            got.append(Input(text, ((len(text) - len(s), len(text)),), numbers[i:i + 1]))
    return got


def mean_over(hidden, offsets, spans) -> np.ndarray:
    """The mean over the tokens that overlap each sentence, as ``late_chunking.late_chunk`` defines it, not scaled."""
    hidden, (first, end) = np.asarray(hidden, float), np.asarray(offsets, int).T
    start, stop = np.asarray(spans, int).T[:, :, None]
    takes = (end > first) & (end > start) & (first < stop)
    tokens = takes.sum(1, keepdims=True)
    if not tokens.all():
        raise _refuse('a sentence has no token')
    return takes @ hidden / tokens


def shape_of(rows) -> dict:
    """Numbers of inputs and what the arms depend on; refuses a line break, which the prefix cannot hold."""
    sentences = [s for split in rows.values() for r in split for s in r['sentences']]
    breaks = sum('\n' in s or '\r' in s for s in sentences)
    if breaks:
        raise _refuse(f'{breaks} sentences hold a line break')
    return {'arms': {a: sum(len(inputs(a, split)) for split in rows.values()) for a in ARMS},
            'line_breaks': breaks,
            'prefixes_cut': sum(len(s.strip()) > 256 for split in rows.values() for r in split
                                for s in r['sentences'][:-1]),
            'longest_abstract_characters': max(len(' '.join(r['sentences'])) for split in rows.values() for r in split)}


def count(at=PRODUCTION) -> dict:
    """BM-06's hashes and counts, and the inputs of each arm. Counts only; no text is shown."""
    return {**pe.count(at), **shape_of(pe.load_rows(at))}


# --- freeze -------------------------------------------------------------------------------------------------------

def onnx_vectors(at, texts) -> np.ndarray:
    """BGE-M3 as BM-04 encodes it, for the comparison with S: the two libraries are in different interpreters."""
    return ec.vectors(ec.bge_m3(Path(at.onnx), int(os.environ.get('OMP_NUM_THREADS', '2'))), list(texts))


def invented() -> list:
    return [t for triple in pe.INVENTED for t in triple]


def code_hashes() -> dict:
    """Every file of this repository whose functions run in ``encode`` or ``evaluate`` (a test traces both, with the
    real encoder class over invented libraries), those that make the ONNX vectors in ``freeze``, and the definition of
    late chunking. Files that are only imported are not in the list."""
    files = [Path(__file__), *(Path(m.__file__) for m in (
        ec, mi, pe, pr, fit, contextual_prefix, late_chunking, candidates, embedder, network_guard, normalize,
        vectors))]
    return {str(f.resolve().relative_to(REPO)): pr.sha256(f) for f in sorted(files)}


def model_hashes(at) -> dict:
    """Refuses a missing, extra or changed file in the model's folder or in that of the ONNX copy."""
    got = {}
    for name, folder, want in (('pytorch', Path(at.model), MODEL_SHA256), ('onnx', Path(at.onnx), pe.BASELINE_SHA256)):
        missing = [f for f in want if not (folder / f).is_file()]
        if missing:
            raise _refuse(f'{folder} lacks {missing}')
        pe._unexpected(folder, want)
        got[name] = {f: pr.sha256(folder / f) for f in want}
        if got[name] != want:
            raise _refuse(f'{name}: a file has another sha256 than the pin')
    return got


def step2_commands(at) -> dict:
    record = Path(at.record)
    with contextlib.suppress(ValueError):
        record = record.resolve().relative_to(REPO)
    where = ' '.join(f'--{k} {v}' for k, v in {**at._asdict(), 'record': record}.items())

    def cmd(claims, minutes, python, what, env=''):
        n = claims[-1].split(':')[1]
        return (f'/work/gpuqueue/bin/gq run {" ".join(f"-c {c}" for c in claims)} -e {minutes}m '
                f'-n "embed-write BM-07 step 2 {what} (thread cap {n})" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
                f'OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} {env}'
                f'{python} -m experiments.{GATE} {what} {where}')
    return {'verify_freeze': cmd(['cpu:2'], 5, pe.CPU_PYTHON, 'verify-freeze'),
            'encode': cmd(['gpu.3090:1', 'cpu:2'], 10, pe.GPU_PYTHON, 'encode',
                          'RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '),
            'evaluate': cmd(['cpu:4'], 10, pe.CPU_PYTHON, 'evaluate')}


def _pinned(at) -> dict:
    counted, reference = count(at), Path(at.out) / REFERENCE
    if not reference.is_file():
        raise _refuse(f'{reference} is missing')
    return json.loads(json.dumps({
        'row': ROW, 'gate': GATE, 'decision': DECISION, 'version': VERSION,
        'component_check': 'no gate, no flag, no default, nothing about our own reports',
        'dataset_texts_encoded': 0, 'gpu_runs': 0,
        'data': {'licence': 'Apache-2.0 (repository licence)', 'sha256': counted['sha256'],
                 'counts': counted['counts'], 'inputs': counted['inputs'],
                 **{k: counted[k] for k in ('arms', 'line_breaks', 'prefixes_cut', 'longest_abstract_characters')}},
        'model': {'repo': MODEL, 'revision': REVISION}, 'arms': ARM_RULES, 'pooling': POOLING, 'base': BASE,
        'contrasts': {'read': READ_AGAINST_BASE, 'beside': BESIDE},
        'bars': pe.BARS, 'rules': RULES, 'choices': CHOICES, 'seed': SEED, 'draws': pe.DRAWS, 'k': pe.K,
        'fit': {'l2': pe.L2, 'gradient': fit.TOL, 'max_iterations': fit.MAX_ITER},
        'card': pe.CARD, 'number_format': pe.NUMBER_FORMAT, 'versions': pe.VERSIONS, 'max_tokens': MAX_TOKENS,
        'batch': BATCH, 'block': BLOCK, 'batch_tolerance': pe.BATCH_TOLERANCE, 'onnx_tolerance': ONNX_TOLERANCE,
        'invented': pe.INVENTED, 'invented_contexts': CONTEXTS, 'invented_onnx_sha256': pr.sha256(reference),
        'step2_commands': step2_commands(at), 'model_sha256': model_hashes(at), 'code_sha256': code_hashes()}))


STEP2 = {'results.json', 'encode'}


def freeze(at=PRODUCTION, reference=onnx_vectors) -> dict:
    """Write the ONNX vectors of the invented sentences, ``freeze.json`` and the run record. Hashes, counts and rules;
    no text of the dataset goes through a model or its tokenizer."""
    out = Path(at.out)
    out.mkdir(exist_ok=True)
    if {p.name for p in out.iterdir()} & STEP2:
        raise _refuse('a step 2 output exists; the freeze stands')
    model_hashes(at)
    held = io.BytesIO()
    np.save(held, np.asarray(reference(at, invented()), np.float32))
    pe._write_bytes(out / REFERENCE, held.getvalue())
    body = _pinned(at)
    pe._write_json(out / 'freeze.json', body)
    digest = pr.sha256(out / 'freeze.json')
    pe._write_json(at.record, pe._record(digest, body))
    return {'freeze_sha256': digest}


def verify_freeze(at=PRODUCTION, allow_step2=False) -> dict:
    out = Path(at.out)
    frozen, digest = pe._load_json(out / 'freeze.json'), pr.sha256(out / 'freeze.json')
    record = Path(at.record)
    if not record.is_file() or record.read_bytes() != pe._json_bytes(pe._record(digest, frozen)):
        raise _refuse('the run record does not match freeze.json')
    if frozen.get('code_sha256') != code_hashes():
        raise _refuse('a code file has changed since the freeze')
    present = {p.name for p in out.iterdir()}
    if present & STEP2 and not allow_step2:
        raise _refuse('a step 2 output exists')
    unknown = sorted(present - STEP2 - {'freeze.json', REFERENCE})
    if unknown:
        raise _refuse(f'unknown files {unknown}')
    now = _pinned(at)
    if now != frozen:
        raise _refuse(f'{sorted(k for k in {*now, *frozen} if now.get(k) != frozen.get(k))} differ from the freeze')
    return {'ok': True, 'row': ROW, 'freeze_sha256': digest, 'record_sha256': pr.sha256(record),
            'files': sorted(present)}


def _start(at, merged) -> str:
    digest = verify_freeze(at, allow_step2=True)['freeze_sha256']
    if not merged(at.record):
        raise _refuse('the run record is not on origin/main as it stands here (fetch first, if it was just merged)')
    return digest


# --- encode -------------------------------------------------------------------------------------------------------

class TorchEncoder:
    """BGE-M3 on one device. On a CPU it serves only a trial on invented text: ``encode`` refuses it."""

    def __init__(self, at=PRODUCTION):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, folder = torch, str(at.model)
        cuda = torch.cuda.is_available()
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                                 padding_side='right', truncation_side='right')
        model, info = AutoModel.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=False, dtype=torch.float32,
                                                attn_implementation='sdpa', output_loading_info=True)
        wrong = {k: sorted(map(str, v)) for k, v in info.items() if v}
        if wrong:
            raise _refuse(f'the weights do not fit the model: {wrong}')
        self.model = model.to('cuda' if cuda else 'cpu').eval()
        formats = {str(p.dtype).removeprefix('torch.') for p in model.parameters()}
        self.environment = {'device': torch.cuda.get_device_name(0) if cuda else 'cpu',
                            'number_format': '+'.join(sorted(formats)), 'cuda': torch.version.cuda,
                            'versions': {p: metadata.version(p) for p in pe.VERSIONS['gpu']}}

    def encode(self, arm, items) -> tuple[np.ndarray, int]:
        """One vector for each sentence, in the order of the items and their spans, and how many inputs were cut."""
        got, cut = [], 0
        for k in range(0, len(items), BATCH):
            batch = items[k:k + BATCH]
            texts = [i.text for i in batch]
            enc = self.tok(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_offsets_mapping=True,
                           return_tensors='pt')
            if enc['input_ids'].shape[1] >= MAX_TOKENS:
                cut += sum(len(ids) > MAX_TOKENS for ids in self.tok(texts, truncation=False)['input_ids'])
            ids, mask = (enc[name].to(self.model.device) for name in ('input_ids', 'attention_mask'))
            with self.torch.inference_mode():
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                if POOLING[arm] == 'first':
                    got.append(hidden[:, 0].cpu().numpy())
                    continue
                hidden = hidden.cpu().numpy()
            got += [mean_over(h, o, i.spans) for h, o, i in zip(hidden, enc['offset_mapping'].numpy(), batch)]
        return np.concatenate(got).astype(np.float32), cut


def _after(encode, arm, texts, context=None) -> np.ndarray:
    """Vectors of length 1 of invented sentences, each in an abstract of its own after ``context``."""
    before = [context] if context else []
    last = len(before)
    items = [i for t in texts for i in inputs(arm, [{'sentences': [*before, t]}]) if i.numbers[-1] == last]
    each = len(items[0].numbers)
    return pe.unit(encode(arm, items)[0][each - 1::each])[0]


def check_arms(encode, reference) -> dict:
    """Invented sentences only; stops unless every arm does what its name says. See ``CHOICES['check']``."""
    texts, arms, changes = invented(), {}, {}
    for arm in ARMS:
        try:
            arms[arm] = pe.check_encoder(lambda some: (_after(encode, arm, some, CONTEXTS[0]), 0))
        except SystemExit as exc:
            raise _refuse(f'arm {arm}: {exc}') from None
    bare = {arm: _after(encode, arm, texts) for arm in ARMS}
    off = float(np.abs(bare[BASE] - pe.unit(reference)[0]).max())
    if not off <= ONNX_TOLERANCE:
        raise _refuse(f'the check failed: arm S differs by {off} from the ONNX copy')
    for arm, control in (('P', 'S'), ('L', 'M')):
        apart = float(np.abs(bare[arm] - bare[control]).max())
        if not apart <= pe.BATCH_TOLERANCE:
            raise _refuse(f'the check failed: without context arm {arm} is not arm {control}, by {apart}')
        one, two = (_after(encode, arm, texts, c) for c in CONTEXTS)
        changes[arm] = min(float(np.abs(a - b).max(1).min()) for a, b in ((one, bare[arm]), (one, two)))
        if not changes[arm] > pe.BATCH_TOLERANCE:
            raise _refuse(f'the check failed: arm {arm}: the context does not change a vector')
    return {'arms': arms, 'largest_difference_to_onnx': off, 'smallest_change_by_context': changes}


def _plan(rows) -> list:
    """Every block of the run: file name, arm, split, inputs and the sentence numbers of its vectors."""
    got = []
    for arm in ARMS:
        for s in pr.SPLITS:
            items = inputs(arm, rows[s])
            for k, block in enumerate(pe.blocks_of([i.text for i in items], BLOCK)):
                mine = [items[j] for j in block]
                got.append((f'{arm}-{s}-{k:03d}.npz', arm, s, mine, [n for i in mine for n in i.numbers]))
    return got


def encode(at=PRODUCTION, load=TorchEncoder, merged=pe.merged_on_main) -> dict:
    """The check on invented sentences, then every input of every arm once; continues an interrupted run."""
    digest = _start(at, merged)
    folder = Path(at.out) / 'encode'
    with pe.run_lock(folder), network_guard.guard_sockets(network_guard.NetworkPolicy()):
        if (folder / 'done.json').exists():
            raise _refuse('already encoded')
        encoder = load(at)
        pe._check_environment(ROW, encoder.environment)
        reference = np.load(Path(at.out) / REFERENCE, allow_pickle=False)
        session = {'lease': os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE'),
                   'check': check_arms(encoder.encode, reference)}
        run = pe._run(folder, {'freeze_sha256': digest, 'environment': encoder.environment}, session)
        blocks = {}
        for file, arm, split, items, numbers in _plan(pe.load_rows(at)):
            path, place = folder / file, f'{arm}-{split}'
            if not path.exists():
                V, cut = encoder.encode(arm, items)
                if len(V) != len(numbers) or not np.isfinite(V).all() or pe.unit(V)[1]:
                    raise _refuse(f'arm {arm}: a vector is missing, zero or not finite')
                held = io.BytesIO()
                np.savez(held, vectors=V, numbers=np.array(numbers),
                         about=json.dumps({'run_id': run['run_id'], 'split': place, 'cut': cut}))
                pe._write_bytes(path, held.getvalue())
            about = pe._read_block(path, run['run_id'], place, numbers)[1]
            blocks[file] = {'arm': arm, 'inputs': len(items), 'cut': about['cut'], 'sha256': pr.sha256(path)}
        done = {**run, **{key: {a: sum(b[key] for b in blocks.values() if b['arm'] == a) for a in ARMS}
                          for key in ('inputs', 'cut')}, 'blocks': blocks}
        pe._write_json(folder / 'done.json', done)
    return {k: v for k, v in done.items() if k != 'blocks'}


def load_vectors(at, digest, rows) -> tuple[dict, dict]:
    """Vectors of each arm and split in file order, from the finished run of this freeze."""
    folder = Path(at.out) / 'encode'
    if not (folder / 'done.json').exists():
        raise _refuse('the encoding has not finished')
    done, plan = pe._load_json(folder / 'done.json'), _plan(rows)
    if done['freeze_sha256'] != digest or set(done['blocks']) != {p[0] for p in plan}:
        raise _refuse('the encoding belongs to another freeze')
    pe._check_environment(ROW, done['environment'])
    got = {a: {} for a in ARMS}
    for file, arm, split, _, numbers in plan:
        if pr.sha256(folder / file) != done['blocks'][file]['sha256']:
            raise _refuse(f'{file} has changed since it was encoded')
        V, _ = pe._read_block(folder / file, done['run_id'], f'{arm}-{split}', numbers)
        n = sum(len(r['sentences']) for r in rows[split])
        got[arm].setdefault(split, np.full((n, V.shape[1]), np.nan, np.float32))[numbers] = V
    return got, done


# --- evaluate -----------------------------------------------------------------------------------------------------

def _fit(X, Z, y) -> tuple[list, dict]:
    """BM-05's fit on the train rows X; the labels it gives the rows Z, and how it ended."""
    X, Z = pr._std(X, Z)
    W, b, info = fit.minimise(X, y, len(pr.LABELS), pe.L2, fit.MAX_ITER)
    return [pr.LABELS[i] for i in (Z @ W + b).argmax(axis=1)], info


def against_bm06(at, arm):
    """S minus BM-06's BGE-M3, if BM-06 has been read; nothing otherwise."""
    path = Path(at.data) / 'bm06' / 'results.json'
    if not path.is_file():
        return None
    theirs = pe._load_json(path)
    if theirs.get('row') != pe.ROW:
        raise _refuse(f'{path} is not a result of BM-06')
    base, alone = theirs['arms'][pe.BASELINE], arm['beside']['vectors_alone']
    return {'results_sha256': pr.sha256(path),
            **{f'{k}_vectors_alone': alone[k] - base['task1'][k] for k in ('macro_f1', 'kappa')},
            'p_at_5': arm['task2']['p_at_5'] - base['task2']['p_at_5']}


def evaluate(at=PRODUCTION, merged=pe.merged_on_main) -> dict:
    """Figures, intervals and readings of both tasks, once."""
    digest = _start(at, merged)
    target = Path(at.out) / 'results.json'
    if target.exists():
        raise _refuse('already evaluated')
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        return _evaluate(at, digest, target)


def _evaluate(at, digest, target) -> dict:
    rows = pe.load_rows(at)
    train, read = pr.rows_of(rows['train']), pe.read_rows(rows)
    pool_at = pe.pool_rows([r['text'] for r in train], [r['text'] for r in read])
    y, abstract = [r['label'] for r in read], np.array([r['abs'] for r in read])
    train_roles, read_roles = (np.array([pr.LABELS.index(r['label']) for r in some]) for some in (train, read))
    place_train, place_read = pr.arm_a(train, read)
    train_fifth, read_fifth = (A[:, 20:25].argmax(1) for A in (place_train, place_read))
    n = len(rows['dev']) + len(rows['test'])
    W, sizes = draw_weights(n), np.bincount(abstract, minlength=n)
    parts = {'all': np.arange(n), 'dev': np.arange(len(rows['dev'])), 'test': np.arange(len(rows['dev']), n)}
    V, done = load_vectors(at, digest, rows)

    def role_figures(roles, part='all') -> dict:
        mine = np.flatnonzero(np.isin(abstract, parts[part]))
        some, true = [roles[i] for i in mine], [y[i] for i in mine]
        return {'macro_f1': float(pe.macro_f1(pe.confusion(some, true, abstract[mine], n).sum(0))),
                'kappa': mi.kappa(some, true)}

    roles, info = _fit(place_train, place_read, train_roles)
    position = {'fit': info, **role_figures(roles)}
    arms, draws, predictions = {}, {}, {'position_and_length_alone': roles}
    for arm in ARMS:
        X = pr.centre(pe.unit(V[arm]['train'])[0], [r['abs'] for r in train])
        Z = pr.centre(pe.unit(np.concatenate([V[arm]['dev'], V[arm]['test']]))[0], [r['abs'] for r in read])
        roles, info = _fit(np.hstack([place_train, X]), np.hstack([place_read, Z]), train_roles)
        alone, alone_info = _fit(X, Z, train_roles)
        (P, short_pool), (Q, short_read) = pe.unit(X[pool_at]), pe.unit(Z)
        near = pool_at[pe.neighbours(Q, P)]
        hit = pe.hits(near, train_roles, read_roles)
        C, by_abstract = pe.confusion(roles, y, abstract, n), np.bincount(abstract, hit, minlength=n)
        share = {p: float(pe._share(by_abstract[a].sum(), sizes[a].sum())) for p, a in parts.items()}
        f1, recall = pe.role_f1(C.sum(0)), pr.recall(roles, y)
        arms[arm] = {
            'fit': info, 'zero_vectors': {'pool': short_pool, 'read': short_read},
            'task1': role_figures(roles), 'task2': {'p_at_5': share['all']},
            'beside': {
                'vectors_alone': {'fit': alone_info, **role_figures(alone)},
                'same_fifth': float(pe.hits(near, train_fifth, read_fifth).mean() / pe.K),
                'dev_test_apart': {p: {**role_figures(roles, p), 'p_at_5': share[p]} for p in ('dev', 'test')},
                'roles': {lab: {'read_sentences': int((read_roles == i).sum()), 'f1': float(f1[i]),
                                'recall': recall[lab],
                                'p_at_5': float(hit[read_roles == i].mean() / pe.K) if (read_roles == i).any()
                                else None} for i, lab in enumerate(pr.LABELS)}}}
        draws[arm] = {p: {'macro_f1': pe.macro_f1(np.tensordot(W[:, a], C[a], 1)),
                          'p_at_5': pe._share(W[:, a] @ by_abstract[a], W[:, a] @ sizes[a])} for p, a in parts.items()}
        predictions[arm] = {'roles': roles, 'vectors_alone': alone, 'neighbours': near.tolist()}

    def minus(a, b) -> dict:
        def one(part, key, have, base):
            d = draws[a][part][key] - draws[b][part][key]
            kept = d[np.isfinite(d)]  # a draw without any abstract of the part has no P@5; left out and counted
            return {'difference': have[key] - base[key], 'interval': pr._q(kept.tolist()),
                    'left_out': len(d) - len(kept)}
        apart = [arms[x]['beside']['dev_test_apart'] for x in (a, b)]
        return {'task1': one('all', 'macro_f1', arms[a]['task1'], arms[b]['task1']),
                'task2': one('all', 'p_at_5', arms[a]['task2'], arms[b]['task2']),
                'dev_test_apart': {p: {k: one(p, k, *(x[p] for x in apart)) for k in ('macro_f1', 'p_at_5')}
                                   for p in ('dev', 'test')}}
    readings = {}
    for a, b in READ_AGAINST_BASE:
        got = minus(a, b)
        converged = arms[a]['fit']['converged'] and arms[b]['fit']['converged']
        got['task1']['reading'] = reading(got['task1']['difference'], got['task1']['interval'][0], converged)
        got['task2']['reading'] = reading(got['task2']['difference'], got['task2']['interval'][0])
        got['consequence'] = consequence(got['task1']['reading'], got['task2']['reading'])
        readings[f'{a} minus {b}'] = got
    beside = {f'{a} minus {b}': minus(a, b) for a, b in BESIDE}
    beside['opposite_signs'] = {'if_true': OPPOSITE, **{
        t: opposite(beside['L minus M'][t]['difference'], beside['M minus S'][t]['difference'])
        for t in ('task1', 'task2')}}
    beside['S_minus_BM06'] = against_bm06(at, arms[BASE])
    result = {'row': ROW, 'freeze_sha256': digest,
              'basis': 'CSAbstruct dev and test, crowd labels of the dataset; no expert of this project judged any',
              'read_sentences': len(read), 'read_abstracts': n, 'pool': len(pool_at),
              'left_out_of_the_pool': len(train) - len(pool_at), 'draws': pe.DRAWS, 'seed': SEED,
              'run': done['run_id'], 'cut': done['cut'], 'readings': readings, 'beside': beside,
              'position_and_length_alone': position, 'arms': arms}
    pe._write_json(target, {**result, 'predictions': predictions})
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    commands = {'count': count, 'freeze': freeze, 'verify-freeze': verify_freeze, 'encode': encode,
                'evaluate': evaluate}
    for cmd in commands:
        p = sub.add_parser(cmd)
        for field in Paths._fields:
            p.add_argument(f'--{field}', type=Path, default=getattr(PRODUCTION, field))
        if cmd == 'verify-freeze':
            p.add_argument('--allow-step2-outputs', action='store_true')
    a = ap.parse_args(argv)
    at = Paths(*(getattr(a, f) for f in Paths._fields))
    extra = {'allow_step2': a.allow_step2_outputs} if a.cmd == 'verify-freeze' else {}
    print(json.dumps(commands[a.cmd](at, **extra), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
