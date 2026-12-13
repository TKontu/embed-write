"""MV-36: does one encoder that reads the whole section, trained on two language models' stored labels, give a
sentence's move on documents it has not seen (D-088)?

The rule is frozen in row MV-36 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_tagger {freeze,smoke,fit,read}

``freeze`` and ``read`` run in the gate's Python. ``smoke`` and ``fit`` run in the training environment (``PYTHON``),
the only place with a training library, under a lease for a card and ``cpu:8``. Every stage after ``freeze`` refuses
until the confirmed record stands on ``origin/main`` as it stands here. No request to any language model; no corpus
text, label or document id leaves the private output folder.

Memory: the text and labels of the 204 sections (4,358 frame sentences) are held, and one section per step goes to the
card. The sections' vectors are read as ``move_probe`` reads them, in ``read`` only. One model is held at a time, three
while the three together are timed.

Points the row leaves open, settled here before any fit on the stored labels:

- The start and separator tokens are those the tokenizer's own template puts round an empty text. Each sentence is
  tokenised by itself; a special token written in the corpus text is read as ordinary text, and a sentence's separator
  is known by where it was put, never by looking for its number.
- The length of a section counts its start token and its separators. Equal in sentences: the smallest sum of the
  squared numbers of sentences, then the earliest cuts. A part is a section of its own in training; a paragraph over
  the limit stops the run.
- The loss of a forward pass is the mean over its sentences with a target, and the gradients of the two passes of an
  update are added, not averaged. A section without a target counts in the order and adds no loss (only the arm on
  agreed sentences can have one).
- Warm-up: over w = the 10 % of all updates rounded up, update i (from 0) runs at (i + 1) / w of the rate, so that none
  runs at 0; from there (T - i) / (T - w), which is 0 after the last update T of the twelfth epoch.
- AdamW with the library's betas and epsilon (0.9, 0.999, 1e-8), weight decay on every parameter, clipping over the
  encoder and the linear layer together.
- The seed is set after the weights are read and before the linear layer is drawn (the library's default draw); it
  also gives dropout and, through ``default_rng(seed)``, one permutation of the sections per epoch. The sections stand
  in the order MV-20, MV-27, MV-28 were drawn. Runs on a card are not bitwise repeatable; the models are stored.
- Autocast covers the encoder; its final states are taken to 32-bit before dropout, the linear layer and the loss. The
  weights are 32-bit. Attention is the library's ``sdpa``, and the library's downloaded kernels are switched off. The
  encoder's own dropouts stay at the published 0.
- The final state is the encoder's last hidden state, after its closing normalisation.
- A section loss that is not a number ends that model's training. Its further set-aside kappas are not numbers; a final
  model is stored with that fact, and a sentence it gives no number for has no class, which is a miss everywhere.
- Reading (1)'s share is taken after training, dropout off, by the model alone.
- A confidence interval's documents are those with a sentence of that figure. C is refitted in ``read``. Q rests on
  680 sentences: L left one of MV-20's 681 agreed sentences unanswered (the 0.749 on record counts it as a miss).
- Beside: "labelled by both readers" is every sentence both answered, ``other`` a class of its own. The bands hold
  equal numbers of sentences, as nearly as they divide, and give the share matching M and the share matching D. The
  arm on agreed sentences keeps the main order and number of updates. Seconds cover tokenising, the forward pass and
  the probabilities back on the CPU, after one untimed section; CPU times are in 32-bit. Those beside per 1,000 words
  are taken per section, over the whitespace words of its frame sentences. The times use fold 0's final models.
- MV-32's labels are not read here at all: it is unread when this is written.
"""
import argparse
from collections import Counter
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from experiments import move_groups
from experiments import move_line
from experiments import move_opening_names as names
from experiments import move_order
from experiments import move_probe as probe
from experiments import move_segments as ms
from experiments import moves_inventory as mi
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import public_roles_fit
from experiments.move_windows import MOVES, _plain

GATE = 'move_tagger'
OUT = mt.OUT.with_name('mv36-r313')
TRAIN_ROOT = Path('/work/embed-write-train')  # outside every checkout (D-087)
PYTHON = TRAIN_ROOT/'venv/bin/python'
MODEL, REVISION = 'answerdotai/ModernBERT-base', '8949b909ec900327062f0ebf497f51aef5e6f0c8'
MODEL_DIR = TRAIN_ROOT/'ModernBERT-base'/REVISION
FILES = {
    'config.json': '1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f',
    'model.safetensors': '340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9',
    'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
    'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
    'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2'}
MV31_SHA256 = {'results.json': '0fbba755d5ea6e19a1b303ebf7cd8d3e154db89a6f5fdddaef50da6b316b24cd'}  # as its record
# The row's population; a freeze of anything else would not be the row's.
EXPECTED = dict(
    sentences=4153, documents=48, sections=204, frame_sentences=4358, both_answered=4153, both_a_move=4105,
    agreed=3063, agreed_by_source={'MV-20': 681, 'MV-27': 1125, 'MV-28': 1257},
    mv20=dict(sections=40, sentences=926, answered_by_L=925, agreed_and_answered_by_L=680),
    folds=[dict(fold=0, documents=9, agreed=609), dict(fold=1, documents=9, agreed=606),
           dict(fold=2, documents=10, agreed=615), dict(fold=3, documents=10, agreed=616),
           dict(fold=4, documents=10, agreed=617)])
CLASSES = (*MOVES, mi.OTHER)
FOLDS, LIMIT, DRAWS, ARM_C, BANDS, CPU_THREADS = probe.FOLDS, 8000, 2000, .4242, 8, 8
SETTINGS = dict(
    rates=[2e-5, 5e-5, 1e-4], epochs=12, search_seed=36000, final_seeds=[36001, 36002, 36003], agreed_only_seed=36001,
    optimiser='AdamW', betas=[.9, .999], epsilon=1e-8, weight_decay=.01, sections_per_update=2, warm_up=.1, clip=1.,
    dropout=.1, classes=list(CLASSES), token_limit=LIMIT, attention='sdpa', hub_kernels=False, weights='32-bit',
    mixed_precision='bfloat16 autocast of the encoder if the card gives it, else 32-bit; never float16',
    draws=DRAWS, interval_seed=36100, interval_seed_mv20=36101, arm_C=ARM_C, cpu_threads=CPU_THREADS)
A_BAR, Q_BAR, P_BAR, TRAINED_BAR = .55, -.10, .10, .60
QUALIFIER = ('against labels of two language models, which also trained it; documents held out; no expert or operator '
             'judgment')
READINGS = {
    1: ('not decided: a model did not train', 'the planner decides'),
    2: ('a tagger that reads the section gives the moves two language models agree on, about as the local reader does',
        "no product use yet: MV-33's `read` scores the tagger's held-out predictions against the marker beside L's; "
        'then, frozen one by one, a row that reads more of the corpus for labels, a row for calibration on the gold '
        "set, and the wiring behind a flag; the architecture's roles are settled by a decision after MV-33"),
    3: ('the section tagger does not get clearly past the probe',
        'the fine-tuned tagger is not tried again in this form; the local reader stays the only labeller and the '
        'planner says so in a decision'),
    4: ('the section tagger is clearly better than the probe; it is not shown to come as near the local reader as the '
        'bar asks',
        'one row decides between more labels (4,153 are stored; the research asks for 10,000 to 30,000) and the '
        'tagger as a provisional layer under the reader'),
    5: ('cannot tell at this size', 'the planner decides'),
}
REUSED = (probe, move_groups, move_line, names, move_order, ms, mi, mv18, mt, mz, preregistration, public_roles_fit)
_publish = mt._publish


# --- input --------------------------------------------------------------------------------------------------------

def load_tokenizer(folder):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(folder/'tokenizer.json'))


def special_tokens(tokenizer):
    """The tokenizer's own start and separator token: what its template puts round an empty text."""
    ids = tokenizer.encode('').ids
    if len(ids) != 2 or ids[0] == ids[1]:
        raise SystemExit('refused: the tokenizer gives no start and separator token')
    return tuple(ids)


def parts(sizes, limit=LIMIT):
    """Paragraph ranges of the fewest parts within the limit, as equal in sentences as the paragraph ends allow.
    ``sizes`` holds (sentences, tokens with separators) per paragraph; every part has a start token of its own."""
    if any(1 + tokens > limit for _, tokens in sizes):
        raise SystemExit('refused: a paragraph is over the token limit')
    best = [(0, 0, ())]  # per paragraph end: parts, squared sentences, cuts
    for b in range(1, len(sizes) + 1):
        best.append(min((best[a][0] + 1, best[a][1] + sum(n for n, _ in sizes[a:b]) ** 2, (*best[a][2], b))
                        for a in range(b) if 1 + sum(tokens for _, tokens in sizes[a:b]) <= limit))
    cuts = (0, *best[-1][2])
    return list(zip(cuts, cuts[1:]))


def inputs(tokenizer, paragraphs, limit=LIMIT):
    """One dict per part: its token ids, the place of each sentence's separator and its sentences in the section."""
    start, separator = special_tokens(tokenizer)
    tokenizer.encode_special_tokens = True  # a special token written in the text is text
    tokens = [[tokenizer.encode(text, add_special_tokens=False).ids for text in texts] for texts in paragraphs]
    out, at = [], 0
    for a, b in parts([(len(p), sum(len(s) + 1 for s in p)) for p in tokens], limit):
        ids, marks = [start], []
        for sentence in (s for p in tokens[a:b] for s in p):
            ids += [*sentence, separator]
            marks.append(len(ids) - 1)
        out.append(dict(ids=ids, marks=marks, span=(at, at + len(marks))))
        at += len(marks)
    return out


def targets(M, D):
    """Per sentence the mean of both readers' one-hot labels, and the agreed move alone; zeros carry no loss."""
    soft, hard = np.zeros((len(M), len(CLASSES))), np.zeros((len(M), len(CLASSES)))
    for i, (m, d) in enumerate(zip(M, D, strict=True)):
        if m is not None and d is not None:
            soft[i, CLASSES.index(m)] += .5
            soft[i, CLASSES.index(d)] += .5
            if m == d and m in MOVES:
                hard[i, CLASSES.index(m)] = 1
    return soft, hard


# --- plan ---------------------------------------------------------------------------------------------------------

@dataclass
class Plan:
    sections: list  # dict(key, doc, source, fold, start, sentences, texts, words, tokens), in drawn order
    units: list     # what one forward pass reads: dict(section, ids, marks, span, soft, hard)
    rows: list      # the asked sentences as ``move_probe`` orders them, each with its number ``n`` among all
    labels: list    # per row the agreed move or None
    fold: dict      # {document: fold}
    snapshot: dict = None


def assemble(rows, texts, L, tokenizer):
    """``rows``: ``move_probe``'s with both readers' labels; ``texts``: per section its paragraphs' frame sentences;
    ``L``: {(section, position): the local reader's label} on MV-20's sections."""
    rows = [dict(r) for r in rows]
    labels = [r['M'] if r['M'] == r['D'] and r['M'] in MOVES else None for r in rows]
    fold = probe.folds([r['doc'] for r in rows], labels)
    sections, units, number, at = [], [], {}, 0
    source = {r['section']: r['source'] for r in rows}
    for key in dict.fromkeys(r['section'] for r in rows):
        n = sum(map(len, texts[key]))
        number[key] = len(sections)
        sections.append(dict(key=key, doc=key[0], source=source[key], fold=fold[key[0]], start=at, sentences=n,
                             texts=texts[key], words=sum(len(s.split()) for p in texts[key] for s in p)))
        at += n
    M, D = [None] * at, [None] * at
    for r in rows:
        r['section_number'] = number[r['section']]
        r['n'] = sections[r['section_number']]['start'] + r['at']
        M[r['n']], D[r['n']] = r['M'], r['D']
        r['L'] = L.get((r['section'], r['at']))
    soft, hard = targets(M, D)
    for i, s in enumerate(sections):
        made = inputs(tokenizer, s['texts'])
        s['tokens'] = 1 + sum(len(u['ids']) - 1 for u in made)
        for u in made:
            a, b = (s['start'] + x for x in u['span'])
            units.append(u | dict(section=i, span=(a, b), soft=soft[a:b], hard=hard[a:b]))
    return Plan(sections, units, rows, labels, fold)


def counts_of(plan):
    """Every count ``freeze`` compares with the row's and MV-31's."""
    agreed = [(r, x) for r, x in zip(plan.rows, plan.labels) if x is not None]
    first = [(r, x) for r, x in zip(plan.rows, plan.labels) if r['source'] == 'MV-20']
    by_fold = Counter(plan.fold[r['doc']] for r, _ in agreed)
    return dict(
        sentences=len(plan.rows), documents=len({r['doc'] for r in plan.rows}), sections=len(plan.sections),
        frame_sentences=sum(s['sentences'] for s in plan.sections),
        both_answered=sum(None not in (r['M'], r['D']) for r in plan.rows),
        both_a_move=sum(r['M'] in MOVES and r['D'] in MOVES for r in plan.rows), agreed=len(agreed),
        agreed_by_source=dict(Counter(r['source'] for r, _ in agreed)),
        mv20=dict(sections=sum(s['source'] == 'MV-20' for s in plan.sections), sentences=len(first),
                  answered_by_L=sum(r['L'] is not None for r, _ in first),
                  agreed_and_answered_by_L=sum(x is not None and r['L'] is not None for r, x in first)),
        folds=[dict(fold=k, documents=sum(f == k for f in plan.fold.values()), agreed=by_fold[k])
               for k in range(FOLDS)])


def check_mv31(inputs_sha256):
    """Stop unless MV-31's one read stands as recorded and rests on these inputs and this code."""
    names.check_digests(probe.OUT, MV31_SHA256)
    stored = json.loads((probe.OUT/'results.json').read_bytes())
    if stored['inputs_sha256'] != inputs_sha256 or stored['module_sha256'] != mz.ec.sha256(probe.__file__) \
            or stored['minimiser_sha256'] != mz.ec.sha256(public_roles_fit.__file__):
        raise SystemExit("refused: an input or the code differs from MV-31's")


def _load():
    """MV-31's rows with both readers' labels, the sections' frame sentences by paragraph, L's labels on MV-20's
    sections, and the inputs' digests."""
    freezes = probe.load_freezes()
    rows, sizes, paths = probe.population(freezes)
    digests = probe.HASHES | {name: mz.ec.sha256(paths[name]) for name in ('membership', 'frame.jsonl', 'vectors')}
    check_mv31(digests)
    probe.label_rows(rows, probe.stored_labels(freezes, sizes))
    chosen = probe.drawn(freezes)
    sections = mz.sections_of(r for r in mz.read_membership(paths['membership'])
                              if (r['doc_id'], r['section_key']) in chosen)
    views = mz.section_views(mt.ROOT, mz.load_record(gate=mz.GATE_2), sections, list(chosen))
    texts = {key: [p['frame'] for p in views[key]['paragraphs'] if p['frame']] for key in chosen}
    first = freezes['MV-20']
    outcomes = {(e['arm'], e['job']): e['labels']
                for e in mt._events(probe.SOURCES['MV-20'], probe.HASHES['MV-20']['freeze.json'])
                if e['event'] == 'outcome'}
    replay = dict(sections=[dict(section=key, sentences=sizes[tuple(key)], order=['O']) for key in first['main']],
                  chunks=dict(L=first['chunks']['minimax']), jobs=first['jobs'])
    L = {(key, at): label for key, of in names.stored(replay, outcomes, 'MV-27', 'L').items()
         for at, label in of.items()}
    return rows, texts, L, digests


def _vectors(plan):
    paths = mz.check_inputs(mz.load_record(gate=mz.GATE_2), mt.ROOT, ['frame.jsonl', 'vectors'])
    return probe.vectors_of(plan.rows, paths)


def environment():
    """Python and every installed package of the training environment, asked of that environment itself."""
    code = ('import importlib.metadata as m, json, platform; print(json.dumps([platform.python_version(), '
            'sorted((d.metadata["Name"].lower(), d.version) for d in m.distributions())]))')
    try:
        got = subprocess.run([str(PYTHON), '-I', '-c', code], check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f'refused: no training environment at {PYTHON}: {e}') from None
    python, packages = json.loads(got)
    return dict(path=str(PYTHON), python=python, packages=dict(packages))


def _digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _build():
    for name, digest in FILES.items():
        if not (MODEL_DIR/name).is_file() or mz.ec.sha256(MODEL_DIR/name) != digest:
            raise SystemExit(f"refused: the model's {name} is absent or another")
    rows, texts, L, digests = _load()
    plan = assemble(rows, texts, L, load_tokenizer(MODEL_DIR))
    counts = counts_of(plan)
    ms._same('population', counts, EXPECTED)
    tokens = [s['tokens'] for s in plan.sections]
    plan.snapshot = dict(
        row='MV-36', module_sha256=mz.ec.sha256(__file__),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in REUSED},
        inputs_sha256=digests, mv31_sha256=dict(MV31_SHA256), counts=counts,
        tokens_per_section=dict(minimum=min(tokens), maximum=max(tokens),
                                quartiles=np.percentile(tokens, [25, 50, 75], method='linear').tolist()),
        sections_cut=sum(n > 1 for n in Counter(u['section'] for u in plan.units).values()),
        token_ids_sha256=_digest([[u['section'], u['ids'], u['marks']] for u in plan.units]),
        labels_sha256=_digest([[r['n'], r['M'], r['D'], r['L']] for r in plan.rows]),
        model=dict(name=MODEL, revision=REVISION, path=str(MODEL_DIR), files_sha256=dict(FILES)),
        environment=environment(), settings=SETTINGS,
        bars=dict(a=A_BAR, Q=Q_BAR, P=P_BAR, trained=TRAINED_BAR), fold_of_document=plan.fold,
        sections=[dict(section=list(s['key']), source=s['source'], fold=s['fold'], sentences=s['sentences'],
                       tokens=s['tokens'], words=s['words']) for s in plan.sections])
    return plan


def public(snapshot):
    """The freeze without document ids or sections: what the tracked record repeats."""
    return {k: v for k, v in snapshot.items() if k not in ('sections', 'fold_of_document')}


def freeze(out=OUT):
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    plan = _build()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    _publish(out/'freeze.json', plan.snapshot)
    return plan.snapshot


def _confirmed(out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if not ms.on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    path = out/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != mz.ec.sha256(__file__):
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build()
    if json.loads(json.dumps(plan.snapshot)) != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


# --- training -----------------------------------------------------------------------------------------------------

def updates(units):
    """Optimiser updates of the whole schedule for that many sections."""
    return math.ceil(units / SETTINGS['sections_per_update']) * SETTINGS['epochs']


def factor(i, total):
    """Share of the learning rate at update ``i``, counted from 0."""
    warm = math.ceil(total * SETTINGS['warm_up'])
    return (i + 1) / warm if i < warm else (total - i) / (total - warm)


def loss_of(logits, target):
    """Mean cross-entropy over the sentences with a target; 0 without any."""
    import torch
    has = target.sum(1) > 0
    if not has.any():
        return logits.sum() * 0
    return -(target * torch.log_softmax(logits, dim=1)).sum(1)[has].mean()


def precision_of(device):
    import torch
    given = str(device).startswith('cuda') and torch.cuda.is_bf16_supported(including_emulation=False)
    return 'bfloat16 autocast' if given else '32-bit'


def published_encoder():
    """The published encoder with every one of its weights read from the pinned files. Nothing is fetched: by default
    this library downloads compiled kernels for a model that goes to a card, which no freeze would pin."""
    os.environ.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO')  # before the library is first imported
    import torch
    from transformers import AutoModel
    encoder, info = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True, dtype=torch.float32,
                                              attn_implementation=SETTINGS['attention'], use_kernels=False,
                                              output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys']:
        raise SystemExit('refused: the published weights do not fill the encoder')
    if encoder.use_kernels:
        raise SystemExit('refused: the library would fetch kernels for the encoder')
    return encoder


class Engine:
    """Everything that needs the training library. ``make`` gives a fresh encoder."""

    def __init__(self, make, device):
        import torch
        self.make, self.device, self.precision = make, device, precision_of(device)
        self.card = torch.cuda.get_device_name() if str(device).startswith('cuda') else None

    def _net(self, seed):
        import torch

        class Tagger(torch.nn.Module):
            def __init__(self, encoder):
                super().__init__()
                self.encoder = encoder
                self.drop = torch.nn.Dropout(SETTINGS['dropout'])
                self.head = torch.nn.Linear(encoder.config.hidden_size, len(CLASSES))

            def forward(self, ids, marks, precision):
                cast = torch.autocast(ids.device.type, dtype=torch.bfloat16) \
                    if precision == 'bfloat16 autocast' else contextlib.nullcontext()
                with cast:
                    states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
                return self.head(self.drop(states[marks].float()))
        encoder = self.make()
        torch.manual_seed(seed)
        return Tagger(encoder)

    def _forward(self, net, unit, device=None, precision=None):
        import torch
        place = lambda x: torch.tensor(x, device=device or self.device)
        return net(place(unit['ids']), place(unit['marks']), precision or self.precision)

    def train(self, units, kind, rate, seed, stop, after=None):
        """``stop`` epochs of the 12-epoch schedule. ``kind``: 'soft' or 'hard' targets. ``after(net)`` runs after
        each epoch with dropout off."""
        import torch
        net = self._net(seed).to(self.device)
        optimiser = torch.optim.AdamW(net.parameters(), lr=rate, betas=tuple(SETTINGS['betas']),
                                      eps=SETTINGS['epsilon'], weight_decay=SETTINGS['weight_decay'])
        order, total, done, losses = np.random.default_rng(seed), updates(len(units)), 0, []
        step = SETTINGS['sections_per_update']
        for _ in range(stop):
            net.train()
            permutation, seen = order.permutation(len(units)), []
            for first in range(0, len(units), step):
                optimiser.zero_grad(set_to_none=True)
                for j in permutation[first:first + step]:
                    target = torch.tensor(units[j][kind], dtype=torch.float32, device=self.device)
                    loss = loss_of(self._forward(net, units[j]), target)
                    seen.append(loss.item())
                    if not math.isfinite(seen[-1]):
                        net.eval()
                        return net, dict(finite=False, losses=losses, updates=done)
                    loss.backward()
                for group in optimiser.param_groups:
                    group['lr'] = rate * factor(done, total)
                torch.nn.utils.clip_grad_norm_(net.parameters(), SETTINGS['clip'])
                optimiser.step()
                done += 1
            losses.append(float(np.mean(seen)))
            net.eval()
            if after:
                after(net)
        return net, dict(finite=True, losses=losses, updates=done)

    def probabilities(self, net, units, device=None, precision=None):
        """Per unit a (sentences, 9) array."""
        import torch
        net.eval()
        with torch.inference_mode():
            return [torch.softmax(self._forward(net, u, device, precision), 1).cpu().numpy().astype(np.float64)
                    for u in units]

    def save(self, net, path):
        from safetensors.torch import save_file
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(path))

    def load(self, path):
        from safetensors.torch import load_file
        net = self._net(0)
        net.load_state_dict(load_file(str(path)))
        return net.to(self.device).eval()

    def clock(self, paths, texts, tokenizer, device):
        """Seconds per section, one at a time: tokenising, the forward passes of all the models, the mean."""
        import torch
        before = torch.get_num_threads()
        torch.set_num_threads(CPU_THREADS)
        try:
            nets = [self.load(p).to(device) for p in paths]

            def once(paragraphs):
                began = time.perf_counter()
                units = inputs(tokenizer, paragraphs)
                np.mean([np.concatenate(self.probabilities(net, units, device, precision_of(device)))
                         for net in nets], axis=0)  # on the CPU, so the card has finished
                return time.perf_counter() - began
            once(max(texts, key=lambda x: sum(map(len, x))))
            return [once(paragraphs) for paragraphs in texts]
        finally:
            torch.set_num_threads(before)

    def memory(self):
        import torch
        return torch.cuda.max_memory_allocated() if str(self.device).startswith('cuda') else None


def _engine():
    if Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
        raise SystemExit(f'refused: this stage runs with {PYTHON}')
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('refused: no card in this lease')
    return Engine(published_encoder, 'cuda')


def set_aside(test):
    return (test + 1) % FOLDS


def split(plan, test):
    """The units of the search's training folds, of its set-aside fold, of all four training folds, of the test fold."""
    of = lambda folds: [u for u in plan.units if plan.sections[u['section']]['fold'] in folds]
    rest = set(range(FOLDS)) - {test}
    return of(rest - {set_aside(test)}), of({set_aside(test)}), of(rest), of({test})


def pick(curves):
    """(rate, epochs) of the highest set-aside kappa; ties to the lower rate, then to fewer epochs."""
    lowest = lambda x: x if mt._finite(x) else -math.inf
    return min((-lowest(x), rate, epoch) for rate, curve in curves.items() for epoch, x in enumerate(curve, 1))[1:]


def classes(probabilities):
    """The most probable class of each row, the first of equals; None for a row that is not a number."""
    return [CLASSES[int(p.argmax())] if np.isfinite(p).all() else None for p in probabilities]


def _against_agreed(engine, net, units):
    """Classes given and agreed moves, on the agreed sentences of the units."""
    given = classes(np.concatenate(engine.probabilities(net, units)))
    agreed = [CLASSES[int(x.argmax())] if x.any() else None for u in units for x in u['hard']]
    kept = [(g, a) for g, a in zip(given, agreed, strict=True) if a is not None]
    return [g for g, _ in kept], [a for _, a in kept]


def _stored(out, name, digest):
    """A result of ``fit`` already there, or None; one of another freeze refuses."""
    path = out/f'{name}.json'
    if not path.is_file():
        return None
    got = json.loads(path.read_bytes())
    if got.get('freeze_sha256') != digest:
        raise SystemExit(f'refused: {name} belongs to another freeze')
    return got


def _keep(out, name, digest, engine, began, **fields):
    _publish(out/f'{name}.json', _plain(fields | dict(
        freeze_sha256=digest, precision=engine.precision, card=engine.card, lease=os.environ.get('GQ_LEASE'),
        seconds=round(time.time() - began, 1))))
    return _stored(out, name, digest)


def _search(plan, out, digest, engine, test, number):
    name, rate = f'search-{test}-{number}', SETTINGS['rates'][number]
    if (got := _stored(out, name, digest)) is None:
        began, curve = time.time(), []
        training, aside, _, _ = split(plan, test)

        def after(net):
            given, agreed = _against_agreed(engine, net, aside)
            curve.append(float('nan') if None in given else mi.kappa(given, agreed))
        _, info = engine.train(training, 'soft', rate, SETTINGS['search_seed'], SETTINGS['epochs'], after)
        curve += [float('nan')] * (SETTINGS['epochs'] - len(curve))
        got = _keep(out, name, digest, engine, began, test_fold=test, set_aside=set_aside(test), rate=rate,
                    kappa=curve, **info)
    return rate, got['kappa']


def _model(plan, out, digest, engine, name, test, kind, seed, rate, epochs):
    """Train on the four other folds and store the weights, then the line that says the model stands."""
    if _stored(out, name, digest) is not None:
        return
    began, units = time.time(), split(plan, test)[2]
    net, info = engine.train(units, kind, rate, seed, epochs)
    given, agreed = _against_agreed(engine, net, units)
    weights, part = out/f'{name}.safetensors', out/f'{name}.part'
    engine.save(net, part)
    os.replace(part, weights)
    _keep(out, name, digest, engine, began, test_fold=test, kind=kind, seed=seed, rate=rate, epochs=epochs,
          agreed_in_training=len(agreed), agreement=float(np.mean([g == a for g, a in zip(given, agreed)])),
          weights_sha256=mz.ec.sha256(weights), **info)


def final_models(out, digest, prefix='final', seeds=None):
    """{(test fold, seed): its line}; refuses unless every one stands with its weights."""
    found = {}
    for test in range(FOLDS):
        for seed in seeds or SETTINGS['final_seeds']:
            name = f'{prefix}-{test}-{seed}'
            line, weights = _stored(out, name, digest), out/f'{name}.safetensors'
            if line is None or not weights.is_file() or mz.ec.sha256(weights) != line['weights_sha256']:
                raise SystemExit(f'refused: the final model {name} is absent or another')
            found[test, seed] = line
    return found


def _predict(plan, out, digest, engine):
    """The held-out probabilities of every frame sentence; the one place where a test fold is read."""
    final_models(out, digest)
    if _stored(out, 'predictions', digest) is not None:
        return
    began, total = time.time(), sum(s['sentences'] for s in plan.sections)
    final = np.full((len(SETTINGS['final_seeds']), total, len(CLASSES)), np.nan)
    agreed_only = np.full((total, len(CLASSES)), np.nan)
    for test in range(FOLDS):
        units = split(plan, test)[3]
        for name, into in [(f'final-{test}-{seed}', final[i]) for i, seed in enumerate(SETTINGS['final_seeds'])] + [
                (f"agreed-{test}-{SETTINGS['agreed_only_seed']}", agreed_only)]:
            net = engine.load(out/f'{name}.safetensors')
            for u, p in zip(units, engine.probabilities(net, units), strict=True):
                into[slice(*u['span'])] = p
    path = out/'predictions.npz'
    with tempfile.NamedTemporaryFile(dir=out, suffix='.npz', delete=False) as fh:
        np.savez(fh, final=final, agreed_only=agreed_only)
    os.replace(fh.name, path)
    _keep(out, 'predictions', digest, engine, began, sentences=total, predictions_sha256=mz.ec.sha256(path))


def _times(plan, out, digest, engine):
    if _stored(out, 'times', digest) is not None:
        return
    began, tokenizer, texts = time.time(), load_tokenizer(MODEL_DIR), [s['texts'] for s in plan.sections]
    paths = [out/f'final-0-{seed}.safetensors' for seed in SETTINGS['final_seeds']]
    _keep(out, 'times', digest, engine, began, cpu_threads=CPU_THREADS, per_section={
        device: {label: engine.clock(some, texts, tokenizer, device)
                 for label, some in (('one model', paths[:1]), ('three together', paths))}
        for device in ('cuda', 'cpu')})


def _fit(plan, out, digest):
    """Resumable: what is stored is not trained again."""
    if not (_stored(out, 'smoke', digest) or {}).get('finite'):
        raise SystemExit('refused: a smoke that passed comes first')
    engine, chosen = _engine(), []
    for test in range(FOLDS):
        chosen.append(pick(dict(_search(plan, out, digest, engine, test, number)
                                for number in range(len(SETTINGS['rates'])))))
    for test, pair in enumerate(chosen):
        for seed in SETTINGS['final_seeds']:
            _model(plan, out, digest, engine, f'final-{test}-{seed}', test, 'soft', seed, *pair)
    for test, pair in enumerate(chosen):
        seed = SETTINGS['agreed_only_seed']
        _model(plan, out, digest, engine, f'agreed-{test}-{seed}', test, 'hard', seed, *pair)
    _predict(plan, out, digest, engine)
    _times(plan, out, digest, engine)
    return dict(complete=True, final_models=len(final_models(out, digest)))


def _smoke(plan, out, digest):
    """One update on two invented sections as long as the longest real one; decides nothing."""
    if (out/'smoke.json').exists():
        raise SystemExit('refused: smoke.json exists')
    engine, began, tokenizer = _engine(), time.time(), load_tokenizer(MODEL_DIR)
    longest, text = plan.snapshot['tokens_per_section']['maximum'], 'The kettle is warm and its lid is closed.'
    one = len(inputs(tokenizer, [[text]])[0]['ids']) - 1
    unit = inputs(tokenizer, [[text]] * math.ceil(longest / one))[0]
    unit['soft'] = np.eye(len(CLASSES))[np.arange(len(unit['marks'])) % len(CLASSES)]
    _, info = engine.train([unit, unit], 'soft', SETTINGS['rates'][0], 0, stop=1)
    if not info['finite']:
        raise SystemExit('stopped: the smoke gave a loss that is not a number')
    return _keep(out, 'smoke', digest, engine, began, tokens=len(unit['ids']), peak_memory_bytes=engine.memory(),
                 **info)


# --- figures ------------------------------------------------------------------------------------------------------

def resampled(docs, seed, of):
    """Each named figure of ``of(weights)`` with its interval, whole documents resampled by one matrix for all."""
    ids = {doc: i for i, doc in enumerate(sorted(set(docs)))}
    column = [ids[doc] for doc in docs]
    point = of(np.ones(len(docs)))
    samples = [of(w) for w in mz.resample_counts(len(ids), DRAWS, seed)[:, column]]
    return {name: dict(figure=value if mt._finite(value) else None, sentences=len(docs), documents=len(ids),
                       **probe._interval(np.array([s[name] for s in samples]))) for name, value in point.items()}


def figures(T, C, L, agreed, docs, mv20):
    """(a), P and Q, all lists over the agreed sentences. ``mv20``: whether the sentence is of MV-20's sections."""
    def first(w):
        a = mi.kappa(T, agreed, w)
        return dict(a=a, P=a - mi.kappa(C, agreed, w))
    at = [i for i, here in enumerate(mv20) if here and L[i] is not None]
    t, l, g = ([x[i] for i in at] for x in (T, L, agreed))
    return resampled(docs, SETTINGS['interval_seed'], first) | resampled(
        [docs[i] for i in at], SETTINGS['interval_seed_mv20'],
        lambda w: dict(Q=mi.kappa(t, g, w) - mi.kappa(l, g, w)))


def decide(models, figs):
    """The row's readings in its order, on unrounded figures; a figure that is not a number meets no bar."""
    low, high = ({k: v['interval'][end] for k, v in figs.items()} for end in (0, 1))
    over = lambda x, bar: x is not None and x > bar
    under = lambda x, bar: x is not None and x < bar
    if not all(m['finite'] and m['agreement'] is not None and m['agreement'] >= TRAINED_BAR for m in models):
        number = 1
    elif low['a'] is not None and low['a'] >= A_BAR and over(low['Q'], Q_BAR):
        number = 2
    elif under(high['P'], P_BAR):
        number = 3
    else:
        number = 4 if over(low['P'], P_BAR) else 5
    text, leads_to = READINGS[number]
    return dict(number=number, text=text, qualifier=QUALIFIER, leads_to=leads_to,
                order='unaudited; the D-023 audit comes before this reading is reported') | (
        dict(Q_interval=figs['Q']['interval'], Q_upper_end_under_0=under(high['Q'], 0)) if number == 4 else {})


def per_move(given, truth):
    """``confusion[agreed move][class given]``, recall, precision and F1; ``other`` or no class is a miss."""
    seen, asked, said = Counter(zip(truth, given, strict=True)), Counter(truth), Counter(given)
    share = lambda hits, total: hits / total if total else None
    f1 = {m: 2 * seen[m, m] / (asked[m] + said[m]) if asked[m] + said[m] else 0. for m in MOVES}
    return dict(
        confusion={m: {str(c): seen[m, c] for c in (*CLASSES, None) if seen[m, c]} for m in MOVES},
        recall={m: share(seen[m, m], asked[m]) for m in MOVES},
        precision={m: share(seen[m, m], said[m]) for m in MOVES}, f1=f1, macro_f1=sum(f1.values()) / len(MOVES))


def bands(top, hits_m, hits_d):
    """Eight bands of equal count by the highest probability, lowest first."""
    order = np.argsort(np.asarray(top), kind='stable')
    mean = lambda x, at: float(np.mean(np.asarray(x, float)[at]))
    return [dict(sentences=len(at), lowest=float(np.asarray(top)[at[0]]), highest=float(np.asarray(top)[at[-1]]),
                 mean_probability=mean(top, at), matches_M=mean(hits_m, at), matches_D=mean(hits_d, at))
            for at in np.array_split(order, BANDS) if len(at)]


def spread(seconds, words):
    of = lambda x: dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)))
    return dict(seconds_per_section=of(seconds),
                seconds_per_1000_words=of([1000 * s / w for s, w in zip(seconds, words, strict=True)]))


def arm_c(plan, vectors):
    """MV-31's arm C refitted by ``move_probe``'s own code: one predicted move per row."""
    X = np.hstack([np.array([r['place'] for r in plan.rows]), vectors])
    kept = [m for m in MOVES if m in plan.labels]
    guesses, fits = probe.held_out(X, plan.labels, plan.rows, plan.fold, kept)
    if not all(f['converged'] for f in fits):
        raise SystemExit('stopped: a refit of arm C did not converge')
    return guesses


def evaluate(plan, models, final, agreed_only, C):
    """The reading and everything beside it but the times. ``final``: (seeds, frame sentences, 9)."""
    rows, at = plan.rows, [r['n'] for r in plan.rows]
    mean = final[:, at].mean(0)
    T = classes(mean)
    kept = [i for i, x in enumerate(plan.labels) if x is not None]
    of = lambda x, where=kept: [x[i] for i in where]
    M, D, L, source = ([r[k] for r in rows] for k in ('M', 'D', 'L', 'source'))
    truth, given = of(plan.labels), of(T)
    figs = figures(given, of(C), of(L), truth, of([r['doc'] for r in rows]), of([s == 'MV-20' for s in source]))
    both = [i for i in range(len(rows)) if None not in (M[i], D[i])]
    three = [i for i in both if L[i] is not None]
    moves = [i for i in both if M[i] in MOVES and D[i] in MOVES and T[i] is not None]
    pair = lambda a, b, where: mi.kappa(of(a, where), of(b, where))
    one = lambda x: ['report' if v == 'describe' else v for v in x]
    beside = dict(
        each_seed={str(seed): mi.kappa(of(classes(final[i][at])), truth)
                   for i, seed in enumerate(SETTINGS['final_seeds'])},
        both_readers={'sentences': len(both), 'T with M': pair(T, M, both), 'T with D': pair(T, D, both),
                      'M with D': pair(M, D, both)},
        both_readers_mv20={'sentences': len(three)} | {
            f'{a} with {b}': pair(x, y, three)
            for a, b, x, y in (('T', 'M', T, M), ('T', 'D', T, D), ('L', 'M', L, M), ('L', 'D', L, D),
                               ('M', 'D', M, D))},
        per_move=per_move(given, truth),
        report_and_describe_as_one={'T with agreed': mi.kappa(one(given), one(truth)),
                                    'M with D': pair(one(M), one(D), both)},
        agreed_only_arm=mi.kappa(of(classes(agreed_only[at])), truth),
        by_highest_probability=bands([mean[i].max() for i in moves], [T[i] == M[i] for i in moves],
                                     [T[i] == D[i] for i in moves]),
        by_source={s: dict(sentences=len(w), kappa=pair(T, plan.labels, w)) for s in probe.SOURCES
                   for w in [[i for i in kept if source[i] == s]]},
        arm_C=mi.kappa(of(C), truth))
    return dict(reading=decide(list(models.values()), figs), figures=figs, beside_deciding_nothing=beside)


def _read(plan, out, digest):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    models = final_models(out, digest)
    final_models(out, digest, 'agreed', [SETTINGS['agreed_only_seed']])
    line, times = _stored(out, 'predictions', digest), _stored(out, 'times', digest)
    if line is None or times is None or mz.ec.sha256(out/'predictions.npz') != line['predictions_sha256']:
        raise SystemExit('refused: the fit is not complete')
    C = arm_c(plan, _vectors(plan))
    agreed = [(c, x) for c, x in zip(C, plan.labels) if x is not None]
    if (got := round(mi.kappa(*zip(*agreed)), 4)) != ARM_C:
        raise SystemExit(f'stopped: arm C gives {got}, not {ARM_C}')
    with np.load(out/'predictions.npz') as stored:
        found = evaluate(plan, models, stored['final'], stored['agreed_only'], C)
    curves = [{str(rate): _stored(out, f'search-{test}-{i}', digest)['kappa']
               for i, rate in enumerate(SETTINGS['rates'])} for test in range(FOLDS)]
    words = [s['words'] for s in plan.sections]
    found['beside_deciding_nothing'] |= dict(
        chosen=[dict(test_fold=test, set_aside=set_aside(test), rate=models[test, SETTINGS['final_seeds'][0]]['rate'],
                     epochs=models[test, SETTINGS['final_seeds'][0]]['epochs'], curves=curves[test])
                for test in range(FOLDS)],
        seconds={device: {label: spread(x, words) for label, x in by.items()} | dict(
            on=times['card'] if device == 'cuda' else f"CPU, {times['cpu_threads']} threads")
            for device, by in times['per_section'].items()})
    result = dict(row='MV-36', freeze_sha256=digest, **found, counts=plan.snapshot['counts'],
                  final_models=list(models.values()), predictions_sha256=line['predictions_sha256'],
                  thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                              'MKL_NUM_THREADS')},
                  lease=os.environ.get('GQ_LEASE'), numpy=np.__version__)
    _publish(out/'results.json', _plain(result))
    return dict(reading=found['reading'], figures=found['figures'], results_sha256=mz.ec.sha256(out/'results.json'))


# --- commands -----------------------------------------------------------------------------------------------------

def run(stage, out=OUT, record_root=preregistration.DEFAULT_ROOT):
    plan, digest = _confirmed(out, record_root)
    if not os.environ.get('GQ_LEASE', '').strip():
        raise SystemExit('refused: this stage requires a gq lease')
    with mv18._exclusive(out):
        return dict(smoke=_smoke, fit=_fit, read=_read)[stage](plan, out, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=' '.join(__doc__.split('\n\n')[0].split()))
    parser.add_argument('stage', choices=['freeze', 'smoke', 'fit', 'read'])
    stage = parser.parse_args(argv).stage
    result = public(freeze()) | dict(freeze_sha256=mz.ec.sha256(OUT/'freeze.json')) if stage == 'freeze' \
        else run(stage)
    print(json.dumps(_plain(result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
