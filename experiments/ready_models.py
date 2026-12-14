"""MV-48: how far does a ready public model already do what two language models' stored labels say (D-093 B2, D-101)?

The rule is frozen in row MV-48 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design::

    python -m experiments.ready_models {freeze,predict,read}

``freeze`` and ``read`` run in the gate's Python, ``predict`` in MV-36's training environment (``move_tagger.PYTHON``)
under a lease for a card. ``predict`` and ``read`` refuse until the confirmed record stands on ``origin/main`` as it
stands here. No request to any language model; no corpus text leaves this machine or the private folder, and the private
output holds none. No code of the model's publisher is run.

Memory: 600 sentences and one model are held; at most 64 sentences go to the card at once.

Points the row leaves open, settled here before any prediction:

- Models: one hedge detector. No tagger of sentence roles is in: the study finds no licence stated for any of them
  (``LEFT_OUT``), so the 4,153 sentences of MV-36 are not read here.
- Labels: the question *hedged* of EP-45, whose freeze names both readers, M (MiniMax) and D (deepseek), each shown the
  sentence alone. EP-48 and EP-52 asked the same question only of sentences without a word of the project's hedge word
  list, where a detector of hedge words has least to find; EP-45 alone holds sentences with and without one.
- *Answered* is yes or no; "unsure" and a missing answer are not. All three kappas and their intervals stand on the same
  sentences, those that both readers answered. A sentence the model gives no class is a miss.
- The model labels words. A sentence is *hedged* if any word has a class that stands for it, as the study reads it.
- Input as the publisher's library (Simple Transformers 0.61.6, read and not run) builds it: words split at white space,
  each cut into pieces by itself, the class of a word that of its first piece (the highest of five, no threshold), 128
  pieces with the start and separator token, the rest of a longer sentence not read. Here in 32-bit, where the library
  uses mixed precision on a card, and a special token written in the text is read as text.
- Interval: MV-36's (whole documents, 2,000 draws, 95 % percentile), with a seed of its own.
- EP-45 drew half its sentences for holding a word of the word list. The figures that decide are unweighted, as MV-36's;
  beside them, deciding nothing, the same figures weighted back to the corpus.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_probe_vs_direction as pv
from experiments import epistemic_stats
from experiments import move_probe
from experiments import move_segments as ms
from experiments import move_tagger as tagger
from experiments import moves_inventory as mi
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments.move_windows import _plain

GATE = 'ready_models'
OUT = mt.OUT.with_name('mv48-r313')
SOURCE = mt.ROOT/'epistemic-dims/probe-r313'
# as the confirmed record ``probe_epistemic.json`` pins them
SOURCE_SHA256 = {
    'freeze.json': '6ef1d9c207dc64b8af967c0d108d39fa234eb881e8ad5a835ace1fa00248ba96',
    'labels.jsonl': '19639a35c65b305a655bf629b6e9df6e377485ed845c08dbcba32f23171d3980',
    'sample.jsonl': '4e6767b17c09760f734f4c7a800e1d3bcc1544bcaec8157f6fd36176bf5452b3'}
EXPECTED = dict(sentences=600, documents=60, with_a_listed_word=300, without=300)
READERS = dict(M='minimax', D='deepseek')

MODEL, REVISION = 'jeniakim/hedgehog', 'd3a64a1c24dce72e4a52c63570f7faa744678f55'
LICENCE = 'MIT, as the model card states it; trained on the Szeged Uncertainty Corpus (CC BY-SA)'
MODEL_DIR = tagger.TRAIN_ROOT/'ready/hedgehog'/REVISION
FILES = {
    'README.md': '3e643c0e5aee1ef988785b7bac2d32892e894e4bda82b2c646c3cb712420747c',
    'config.json': '8dce0c630f7ce1cd1f281f8869a5e686116cff6d2d84d1f137836a3065b3fa6e',
    'model_args.json': '31ae5fd070606bae93f17538ccaa305a606e287a0e04012560aaac0f9e0a802e',
    'pytorch_model.bin': 'df0a11db02a0be2fe4699cf9944088f411a269f046bc3f6e615293803d57bb8e',
    'special_tokens_map.json': '303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3',
    'tokenizer_config.json': '3491eae8d679217046dff60dd97425e5645b32a8f104e7d2330c37ad259cef68',
    'vocab.txt': 'eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02'}
CLASSES = ('C', 'D', 'E', 'I', 'N')  # in the order of the model's outputs, as its card gives it
EXAMPLE = dict(  # the card's own; the model must give this before it reads a sentence of ours
    text="As much as I definitely enjoy solitude, I wouldn't mind perhaps spending little time with you (Björk)",
    classes=['E' if w == 'perhaps' else 'C' for w in
             "As much as I definitely enjoy solitude, I wouldn't mind perhaps spending little time with you (Björk)"
             .split()])
LEFT_OUT = {
    'gubartz/cls_scibert_pubmed_rct': 'tagger of roles; the study finds no licence stated',
    'typeof/distilbert_base_uncased_csabstruct': 'tagger of roles; the study finds no licence stated',
    'titipata/detecting-scientific-claim': 'has a tagger of roles; the study finds no licence stated',
    'ChrisLiewJY/BERTweet-Hedge': 'MIT, but the row takes one hedge detector and this one was made for social media'}

LABELS = {'hedged': dict(
    question=pv.DEFINE[pv.HEDGED][0], definition=pv.DEFINE[pv.HEDGED][1], source='EP-45, dimension hedged_asserted')}
CROSSWALK = {
    'C': dict(label=None, published='certain: not a cue of uncertainty',
              why='the card gives it to every word that is no cue'),
    'D': dict(label='hedged', published='doxastic: the proposition expresses beliefs and hypotheses',
              why="a statement given as a belief or a hypothesis limits the writer's commitment, which our definition "
                  'counts as hedged'),
    'E': dict(label='hedged', published='epistemic: possible, but its truth cannot be decided at the moment',
              why='the writer signals uncertainty; the published example word is one of our definition\'s own'),
    'I': dict(label=None, published='investigation: its truth is in the process of being determined',
              why='"examined" asserts plainly that something was looked into; the writer signals no uncertainty'),
    'N': dict(label=None, published='condition: true or false depending on another proposition',
              why='a conditional is asserted plainly; it says on what something depends, not that the writer is unsure')}
SETTINGS = dict(batch=64, pieces=128, weights='32-bit', attention='sdpa', hub_kernels=False, threshold=None,
                interval_seed=48000, draws=tagger.DRAWS)
BAR, MARGIN = .60, .05
QUALIFIER = 'against labels of two language models under the old scheme; no expert or operator judgment'
BASIS = 'half of the sentences were drawn for holding a word of the project\'s hedge word list, so not a corpus rate'
READINGS = {1: 'already does well on the old label', 2: 'does not stand in for a head on the old label',
            3: 'cannot tell at this size'}
NO_CLASS = 'no class stands for this label: no reading'
PAIRS = (('T', 'M'), ('T', 'D'), ('M', 'D'))
REUSED = (ec, epistemic_stats, move_probe, ms, tagger, mi, mv18, mt, mz, preregistration, pv)


# --- input --------------------------------------------------------------------------------------------------------

def load_tokenizer(folder):
    """BERT's cased word pieces from the published vocabulary. No special token is registered, so one is text."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    vocab = {w: i for i, w in enumerate((folder/'vocab.txt').read_text(encoding='utf-8').split('\n')[:-1])}
    made = Tokenizer(models.WordPiece(vocab, unk_token='[UNK]', max_input_chars_per_word=100))
    made.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=False,
                                                 lowercase=False)
    made.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return made


def encode(tokenizer, text):
    """The ids of one sentence, the place of each word's first piece, its words, and how many of them were cut off."""
    pieces = [ids for word in text.split() if (ids := tokenizer.encode(word, add_special_tokens=False).ids)]
    if not pieces:
        raise SystemExit('refused: a sentence holds no word')
    room, ids, marks = SETTINGS['pieces'] - 2, [], []
    for word in pieces:
        marks.append(len(ids) + 1)
        ids += word
    marks = [m for m in marks if m <= room]
    start, end = (tokenizer.token_to_id(x) for x in ('[CLS]', '[SEP]'))
    return dict(ids=[start, *ids[:room], end], marks=marks, words=len(pieces), cut=len(pieces) - len(marks))


def batches(units):
    return [units[i:i + SETTINGS['batch']] for i in range(0, len(units), SETTINGS['batch'])]


def _checked(folder, digests, what):
    for name, digest in digests.items():
        if not (folder/name).is_file() or mz.ec.sha256(folder/name) != digest:
            raise SystemExit(f'refused: {what} {name} is absent or another')


def load_items():
    """EP-45's sentences of the question *hedged* in its sample's order, with both readers' stored answers."""
    _checked(SOURCE, SOURCE_SHA256, "EP-45's")
    frozen = json.loads((SOURCE/'freeze.json').read_bytes())
    if frozen['models'] != list(READERS.values()) or frozen['prompts_sha256'] != pv.PROMPTS_SHA256:
        raise SystemExit("refused: EP-45's freeze names other readers or another prompt")
    given = pv.read_labels(SOURCE)
    items = [{k: x[k] for k in ('item', 'doc', 'hit', 'weight', 'sentence')}
             | {reader: given.get((x['item'], provider)) for reader, provider in READERS.items()}
             for x in ec.read_jsonl(SOURCE/'sample.jsonl') if x['dimension'] == pv.HEDGED]
    ms._same('label', dict(sentences=len(items), documents=len({x['doc'] for x in items}),
                           with_a_listed_word=sum(x['hit'] for x in items),
                           without=sum(not x['hit'] for x in items)), EXPECTED)
    return items


# --- freeze -------------------------------------------------------------------------------------------------------

def answered(item):
    return all(item[reader] in ('yes', 'no') for reader in READERS)


def _build():
    _checked(MODEL_DIR, FILES, "the model's")
    items, tokenizer = load_items(), load_tokenizer(MODEL_DIR)
    units = [encode(tokenizer, x['sentence']) for x in items]
    both, lengths = [x for x in items if answered(x)], [len(u['ids']) for u in units]
    snapshot = dict(
        row='MV-48', module_sha256=mz.ec.sha256(__file__),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in REUSED},
        model=dict(name=MODEL, revision=REVISION, licence=LICENCE, path=str(MODEL_DIR), files_sha256=dict(FILES),
                   classes=list(CLASSES), threshold='none: a word has the class with the highest output'),
        left_out=LEFT_OUT, crosswalk=CROSSWALK,
        labels=dict(LABELS, source='EP-45', readers=dict(READERS), files_sha256=dict(SOURCE_SHA256),
                    prompts_sha256=pv.PROMPTS_SHA256),
        counts=EXPECTED | dict(both_answered_yes_or_no=len(both), documents_of_these=len({x['doc'] for x in both}),
                               these_with_a_listed_word=sum(x['hit'] for x in both)),
        pieces=dict(longest=max(lengths), sentences_cut=sum(u['cut'] > 0 for u in units),
                    words=sum(u['words'] for u in units), words_cut=sum(u['cut'] for u in units)),
        token_ids_sha256=tagger._digest([[u['ids'], u['marks']] for u in units]),
        labels_sha256=tagger._digest([[x['item'], x['M'], x['D']] for x in items]),
        environment=tagger.environment(), settings=SETTINGS, bars=dict(kappa=BAR, under_the_readers=MARGIN),
        readings={str(k): v for k, v in READINGS.items()}, qualifier=QUALIFIER, basis=BASIS,
        items=[x['item'] for x in items])
    return items, units, snapshot


def public(snapshot):
    """The freeze without the sentences' ids: what the tracked record repeats."""
    return {k: v for k, v in snapshot.items() if k != 'items'}


def freeze(out=None):
    out = out or OUT
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    snapshot = _build()[2]
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(out/'freeze.json', snapshot)
    return snapshot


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
    items, units, snapshot = _build()
    if json.loads(json.dumps(snapshot)) != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return items, units, record['freeze_sha256']


# --- the model ----------------------------------------------------------------------------------------------------

def detector(device):
    """``units -> one list of classes per unit`` (None where an output is not a number), from the pinned files alone."""
    os.environ.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO')  # before the library is first imported
    import torch
    from transformers import BertForTokenClassification
    net, info = BertForTokenClassification.from_pretrained(
        str(MODEL_DIR), local_files_only=True, use_safetensors=False, weights_only=True, dtype=torch.float32,
        attn_implementation=SETTINGS['attention'], use_kernels=False, output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys'] or net.config.num_labels != len(CLASSES):
        raise SystemExit('refused: the published weights do not fill the model')
    net = net.to(device).eval()

    def classes(units):
        longest = max(len(u['ids']) for u in units)
        ids = torch.tensor([u['ids'] + [0] * (longest - len(u['ids'])) for u in units], device=device)
        mask = torch.tensor([[1] * len(u['ids']) + [0] * (longest - len(u['ids'])) for u in units], device=device)
        with torch.inference_mode():
            logits = net(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()
        rows = [x[u['marks']] for x, u in zip(logits, units, strict=True)]
        return [[CLASSES[int(i)] for i in x.argmax(1)] if np.isfinite(x).all() else None for x in rows]
    if classes([encode(load_tokenizer(MODEL_DIR), EXAMPLE['text'])]) != [EXAMPLE['classes']]:
        raise SystemExit("stopped: the model does not give the published example's classes")
    return classes


def _engine():
    if Path(sys.prefix).resolve() != tagger.PYTHON.parent.parent.resolve():
        raise SystemExit(f'refused: this stage runs with {tagger.PYTHON}')
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('refused: no card in this lease')
    return detector('cuda')


def _predict(items, units, out, digest):
    """Counts only: no answer, no share and no agreement is printed."""
    if (out/'predictions.json').exists():
        raise SystemExit('refused: predictions.json exists')
    began, classes = time.time(), _engine()
    given = [x for batch in batches(units) for x in classes(batch)]
    mt._publish(out/'predictions.json', dict(freeze_sha256=digest, classes=given, lease=os.environ['GQ_LEASE'],
                                             seconds=round(time.time() - began, 1)))
    return dict(sentences=len(given), words_read=sum(len(u['marks']) for u in units),
                without_a_class=sum(x is None for x in given),
                predictions_sha256=mz.ec.sha256(out/'predictions.json'))


# --- figures ------------------------------------------------------------------------------------------------------

def answer(classes, label):
    """Whether any word of the sentence has a class that stands for the label; None without an output."""
    return None if classes is None else \
        'yes' if any(CROSSWALK[c]['label'] == label for c in classes) else 'no'


def decide(figs):
    """The row's readings in its order, on unrounded figures."""
    value = {k: v['figure'] for k, v in figs.items()}
    bad = [k for k, v in value.items() if not mt._finite(v)]
    model = ('T with M', 'T with D')
    under = lambda x: x is not None and x < BAR
    if bad:
        number = 3
    elif all(value[k] >= BAR and value[k] >= value['M with D'] - MARGIN for k in model):
        number = 1
    else:
        number = 2 if any(under(figs[k]['interval'][1]) for k in model) else 3
    return dict(number=number, text=READINGS[number], qualifier=QUALIFIER, basis=BASIS, not_a_number=bad,
                order='unaudited; the D-023 audit comes before this reading is reported')


def evaluate(items, classes):
    """Per label its figures and reading. ``classes``: per sentence its words' classes, or None."""
    found = {}
    for label in LABELS:
        if not any(x['label'] == label for x in CROSSWALK.values()):
            found[label] = dict(reading=NO_CLASS)
            continue
        kept = [x | dict(T=answer(c, label)) for x, c in zip(items, classes, strict=True) if answered(x)]
        column = {k: [x[k] for x in kept] for k in ('T', 'M', 'D', 'doc')}
        to_corpus = np.array([x['weight'] for x in kept], float)
        of = lambda weights: tagger.resampled(column['doc'], SETTINGS['interval_seed'], lambda w: {
            f'{a} with {b}': mi.kappa(column[a], column[b], w * weights) for a, b in PAIRS})
        figs = of(np.ones(len(kept)))
        found[label] = dict(reading=decide(figs), figures=figs, beside_deciding_nothing=dict(
            weighted_to_the_corpus=of(to_corpus),
            counts_model_then_reader={b: {f'{t} {x}': n for (t, x), n in sorted(
                Counter(zip(map(str, column['T']), column[b])).items())} for b in READERS}))
    return found


def _read(items, units, out, digest):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    path = out/'predictions.json'
    line = json.loads(path.read_bytes()) if path.is_file() else {}
    if line.get('freeze_sha256') != digest or [None if x is None else len(x) for x in line['classes']] != [
            None if x is None else len(u['marks']) for x, u in zip(line['classes'], units)] \
            or len(line['classes']) != len(units):
        raise SystemExit('refused: the predictions are absent or of another freeze')
    labels = evaluate(items, line['classes'])
    mt._publish(out/'results.json', _plain(dict(
        row='MV-48', freeze_sha256=digest, predictions_sha256=mz.ec.sha256(path), labels=labels,
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        lease=os.environ['GQ_LEASE'], numpy=np.__version__)))
    return dict(labels=labels, results_sha256=mz.ec.sha256(out/'results.json'))


# --- commands -----------------------------------------------------------------------------------------------------

def run(stage, out=None, record_root=None):
    out = out or OUT
    items, units, digest = _confirmed(out, record_root or preregistration.DEFAULT_ROOT)
    if not os.environ.get('GQ_LEASE', '').strip():
        raise SystemExit('refused: this stage requires a gq lease')
    with mv18._exclusive(out):
        return dict(predict=_predict, read=_read)[stage](items, units, out, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=' '.join(__doc__.split('\n\n')[0].split()))
    parser.add_argument('stage', choices=['freeze', 'predict', 'read'])
    stage = parser.parse_args(argv).stage
    result = public(freeze()) | dict(freeze_sha256=mz.ec.sha256(OUT/'freeze.json')) if stage == 'freeze' \
        else run(stage)
    print(json.dumps(_plain(result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
