"""OOD-08 (D-164): does asking a local model near the cut-off beat the fast repetition score alone?
LLM-built and provisional; public pairs and local models only; not a G-04 pass.

RD-02's code asks a local model when the fast score's probability lies between 0.25 and 0.75. Arm F is the fast score
alone at 5.5625. Arm B is the same, but for the model's verdict inside that band. Both run through the product's own
``classify_pair_two_layer``, B with the stored answer as its client.

Step 1: ``freeze`` and ``verify-freeze``; no model is asked and no class is read. Step 2, only once the run record stands
on origin/main (D-034): ``ready`` (sends nothing), ``read`` (an ``llm=`` lease), ``score`` (CPU), and, only where ``score``
says that the reading is not valid, ``repair`` and ``score`` once more.

Blindness: the key of a stored pair tells who wrote its second text, and so its class. Step 1 uses it to find the text
only. ``score`` alone reads the classes.

Connections: unwired by design; the only caller is this command line (row OOD-08). D-164 names what follows each end.
Scale: 720 stored pairs of 40 documents, at most 775 requests a reading, a bootstrap matrix of 2,000 x 40.
"""
from __future__ import annotations

import argparse
import fcntl
from fractions import Fraction
import functools
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, NamedTuple
import urllib.request

import numpy as np

from analysis import redundancy_recap as recap
from analysis.redundancy import RedundantPair
from experiments import d112_rd02_redundancy_vs_recap_discovery as mv117
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d118_ood04_redundancy_generalization as ood04
from experiments import d118_ood06_cutoff_transfer as ood06
from experiments import d118_ood07_new_paraphraser as ood07
from generation import llm_client
from service import network_guard

ROW, GATE = 'OOD-08', 'd164_uncertain_band'
REPO = Path(__file__).resolve().parent.parent

# Every repository file with a function that runs in some command (a test traces them).
CODE_FILES = (
    'analysis/redundancy_recap.py',
    'experiments/d112_rd02_redundancy_vs_recap_discovery.py',
    'experiments/d112_two_layer_slow_verifier.py',
    'experiments/d116_public_ood_eval.py',
    'experiments/d118_ood04_redundancy_generalization.py',
    'experiments/d118_ood06_cutoff_transfer.py',
    'experiments/d118_ood07_new_paraphraser.py',
    'experiments/d164_uncertain_band.py',
    'experiments/move_tagger_multi.py',
    'generation/llm_client.py',
    'generation/run_record.py',
    'service/network_guard.py',
)


class Paths(NamedTuple):
    out: Path
    ood04: Path
    mv117: Path
    public: Path
    record: Path


PRODUCTION = Paths(out=Path('/work/embed-write/output/public-ood/ood08-r313'), ood04=ood06.OOD04_DIR,
                   mv117=ood06.MV117_DIR, public=Path('/work/embed-write/output/public-ood-eval'),
                   record=REPO / f'experiments/preregistration/{GATE}.json')
PINS = {
    'ood04': {
        'fast_scores.npz': 'bea4585fcd40e1a0f7d4147f03992aa445b4e8a0e1a04bb6e04e9a123158a8ef',
        'generated_qwen38_27b.jsonl': '0bb9750ffb9c6ec9d591f72abb0615f92ae2ad48f2a7845fe8cafe86aa78c1fa',
        'generated_qwen4_35b.jsonl': 'aa1e5461fe02be01fe58b65c0f4b8745bce0852472bbe090240a62c9d7274796',
        'pairs_manifest.json': '4bb081cee2dc739a74bc507229ea9b0bd4971f6b04e25f6dd3923a8142f5ed51',
    },
    'mv117': {'fast_scores.npz': '5431a5e2f533b67204c7f8d6879a52d1db28cbbd339ee096a2aeab9614436e79'},
    'public': {
        'manifest.json': '8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61',
        'sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    },
}
OOD04_FREEZE = ood06.OOD04_FREEZE_SHA256
WRITERS = ood06.GENERATOR_ARMS

# D-164, item by item.
CUTOFF, LOW, HIGH = 5.5625, 0.25, 0.75
READERS = {'gemma': 'c2.gemma-26b', 'qwen': 'c0.qwen3.8-27b-hq'}
DECIDES = 'gemma'
WROTE = {'qwen': 'qwen38_27b'}  # the paraphrases a reader wrote itself and does not read
ANSWERED, KEPT, ALONE, LOSS = Fraction(95, 100), Fraction(90, 100), Fraction(80, 100), Fraction(3, 100)
UNMEASURED, HARMS = 'not measured', 'the band harms'
EARNS, NO_GAIN = 'the band earns its place', 'no gain shown'
KNOWN = {'planted_repetition': (459, 480), 'topical_overlap': (233, 240)}  # F, as OOD-06 reported it
POPULATION = {'scored_pairs': 828, 'settled_by_the_section_rule': 108, 'pairs': 720, 'documents': 40, 'band_pairs': 55,
              'band_documents': 28}
DRAWS, SEED = ood06.BOOTSTRAP_DRAWS, ood06.BOOT_SEED

MAX_ATTEMPTS, TIMEOUT = 3, 600.0  # the first request waits for the model to load, 462 s at worst so far
FIT_STEPS, FIT_SETTLED = 50, 1e-10
PLACEMENTS, PLACEMENT_SEED, SEEN, WRONG_TURNS = 400, 164001, 0.80, (0, 2, 4, 8)
NUMPY = '2.5.5'  # score only
JOURNAL = {'gemma': 'answers_gemma.jsonl', 'qwen': 'answers_qwen.jsonl', 'repair': 'answers_gemma_repair.jsonl'}
STEP2_FILES = (*JOURNAL.values(), 'results.json')

_refuse = ood07._refuse


def rule_spec() -> dict[str, Any]:
    """Everything step 2 needs to know, by value."""
    return {
        'mapping': f'probability = 1 / (1 + exp(-slope * (score - {CUTOFF}))); the slope is that of the two-parameter '
                   "logistic fit, without a penalty, of 'paraphrase' on the score over MV-117's 523 stored private pairs",
        'score': "deberta_nli_bidir_min as stored: the lower of the two directions of (entailment - contradiction)",
        'band': f'the pairs whose probability lies strictly between {LOW} and {HIGH}',
        'pairs': "OOD-04's stored pairs whose normalized section types the product's section rule does not settle",
        'arms': {'F': 'the fast score alone', 'B': "the same, but the model's verdict inside the band; a band pair without "
                                                   "an answer keeps F's",
                 'path': 'both through classify_pair_two_layer, F without a client, B with the stored answer as its client'},
        'flagged': f'verdict "{recap.VERDICT_REPETITION}"',
        'ends_in_order': [
            f'"{UNMEASURED}": of the band pairs fewer than {float(ANSWERED)} are answered, or fewer than {float(ANSWERED)} '
            f'are answered both times (D-143), or fewer than {float(KEPT)} keep their verdict the second time; after the '
            'one repair',
            f'"{HARMS}": the upper end of the interval of the difference is under 0, or B leaves alone less than '
            f'{float(ALONE)} of the topical pairs, or more than {float(LOSS)} less than F',
            f'"{EARNS}": the lower end of that interval is above 0',
            f'"{NO_GAIN}": otherwise',
        ],
        'shares': 'all band pairs are the denominator of the three shares of the first end; the bars are compared in whole '
                  'numbers; a figure that is missing or no finite number refuses',
        'difference': 'balanced accuracy of B minus that of F on the 720 pairs; balanced accuracy is the mean of the recall '
                      'on paraphrases and the share of topical pairs left alone',
        'bootstrap': {'draws': DRAWS, 'seed': SEED, 'unit': 'whole documents, all 40, with replacement',
                      'interval': '2.5th to 97.5th percentile (linear)',
                      'shared': 'one set of draws for both arms and their difference; arXiv and books are each drawn '
                                'among their own documents'},
        'readers': dict(READERS), 'decides': DECIDES,
        'not_read_because_written_by_the_reader': dict(WROTE),
        'request': {'client': "the product's LLMClient, one user message", 'prompt': 'render_recap_prompt',
                    'parser': 'parse_recap_response', 'sampling': recap.DEFAULT_SAMPLING.to_dict(), 'timeout_s': TIMEOUT,
                    'level': 'sentence', 'section_types': "OOD-04's normalized ones", 'similarity': "OOD-04's BGE-M3 cosine"},
        'order': 'the band pairs, the band pairs a second time, the other pairs; each in the stored order',
        'malformed_reply': "final, as in the product: the pair has no answer and is not asked again",
        'no_reply': f'{MAX_ATTEMPTS} attempts; then the run stops without a line for that request',
        'interrupted_run': 'the same command goes on; a half-written last line is dropped and its request asked again',
        'repair': f'only for {DECIDES}, only if its reading fails the first end, once: every request once more into a new '
                  'file; only the new reading counts and the old one is kept; until then score shows the shares alone',
        'answer_used': 'that of the first pass; the second pass only checks it',
        'numbers': 'JSON, shortest form that gives back the same 64-bit number; nothing is rounded',
    }


# --- The mapping ----------------------------------------------------------------------------------

def fit_slope(scores: Any, y: Any) -> dict[str, Any]:
    """Two-parameter logistic fit by Newton's steps, in exactly rounded sums, so that it comes out the same anywhere."""
    s, lab = (x.tolist() for x in ood06._checked_scores(scores, y))

    def gradient(a: float, b: float) -> tuple[list[float], float, float]:
        p = [1 / (1 + math.exp(-(a + b * x))) for x in s]
        return p, math.fsum(t - q for t, q in zip(lab, p)), math.fsum((t - q) * x for t, q, x in zip(lab, p, s))

    a = b = 0.0
    try:
        for step in range(1, FIT_STEPS + 1):
            p, g0, g1 = gradient(a, b)
            h00, h01, h11 = (math.fsum(q * (1 - q) * x ** k for q, x in zip(p, s)) for k in (0, 1, 2))
            det = h00 * h11 - h01 * h01
            da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
            a, b = a + da, b + db
            if max(abs(da), abs(db)) <= FIT_SETTLED:
                return {'slope': b, 'intercept': a, 'steps': step, 'largest_gradient': max(map(abs, gradient(a, b)[1:]))}
    except (OverflowError, ZeroDivisionError):
        pass
    raise _refuse('the logistic fit does not settle')


def probability(score: float, slope: float) -> float:
    return 1 / (1 + math.exp(-slope * (score - CUTOFF)))


def in_band(score: float, slope: float) -> bool:
    return LOW < probability(score, slope) < HIGH


def mapping(at: Paths) -> dict[str, Any]:
    """The fit on MV-117's stored scores and the class letters of their keys; no text is opened."""
    with np.load(Path(at.mv117) / 'fast_scores.npz', allow_pickle=False) as table:
        y, _ = ood06.labels_from_mv117_pair_keys(table['pair_keys'])
        fit = fit_slope(table[ood06.PRIMARY_ARM], y)
    reach = math.log(HIGH / LOW) / fit['slope']
    return {**fit, 'private_pairs': len(y), 'private_paraphrases': int(y.sum()), 'middle': CUTOFF,
            'band_from': CUTOFF - reach, 'band_to': CUTOFF + reach}


# --- The pairs, each proved public before a prompt is built ---------------------------------------

class Pair(NamedTuple):
    row: int         # its place in OOD-04's score table
    key: str
    doc: str
    writer: str      # who wrote the second text; only for the text and for what a reader leaves out
    score: float
    candidate: RedundantPair
    first: recap.UnitContext
    second: recap.UnitContext
    prompt: str


def _sections(at: Paths) -> dict[tuple[str, str], list[str]]:
    """The public text by document and section, after OOD-04's own guard on licences, hashes and private folders."""
    documents = {d['doc_id'] for d in ood04._assert_public_ood_inputs(Path(at.public))['documents']}
    out = {}
    with open(Path(at.public) / 'sections.jsonl', encoding='utf-8') as lines:
        for line in lines:
            row = json.loads(line)
            if row['doc'] in documents:
                out[row['doc'], row['section']] = [p['text'] for p in row['paragraphs']]
    return out


def load_pairs(at: Paths) -> list[Pair]:
    """The pairs outside the section rule, in their stored order, without their class."""
    manifest = ood06._load_json(Path(at.ood04) / 'pairs_manifest.json')
    items = {it['item_id']: it for it in manifest['items']}
    written = {w: mv117._load_latest_journal(Path(at.ood04) / f'generated_{w}.jsonl') for w in WRITERS}
    with np.load(Path(at.ood04) / 'fast_scores.npz', allow_pickle=False) as table:
        if not str(table['freeze_sha256']) == manifest['freeze_sha256'] == OOD04_FREEZE:
            raise _refuse("OOD-04's scores and pairs are not of its freeze")
        keys, docs = ([str(x) for x in table[c]] for c in ('pair_keys', 'doc_ids'))
        scores, cosines = (table[c].tolist() for c in (ood06.PRIMARY_ARM, 'bge_cosine'))
    sections, proved = _sections(at), []
    for row, (key, doc) in enumerate(zip(keys, docs, strict=True)):
        item_id, writer = key.split('::')
        item = items[item_id]
        if recap.is_recap_section_pair(item['first_section_type_norm'], item['second_section_type_norm']):
            continue
        places = [sections.get((doc, item[f'{side}_section'])) for side in ('first', 'second')]
        first, second = item['first_text'], item['second_text']
        public = item['doc'] == doc and None not in places and _stands_in(first, places[0])
        if writer in WRITERS:  # written by a local model from the public first sentence, in OOD-04's pinned journal
            made = written[writer].get(item_id, {})
            second = made.get('paraphrase')
            public = public and bool(second) and (made['status'], made['valid'], made['model_arm']) == ('ok', True, writer)
        else:
            public = public and _stands_in(second, places[1])
        if not public:
            raise _refuse(f'row {row} of the score table is not public by the manifest')
        if not math.isfinite(scores[row]):
            raise _refuse(f'row {row} of the score table has no finite score')
        proved.append((row, key, doc, writer, item, first, second))
    pairs = []
    for row, key, doc, writer, item, *texts in proved:
        units = [recap.UnitContext(node_id=f'{key}/{side}', section_id=item[f'{side}_section'],
                                   section_type=item[f'{side}_section_type_norm'], text=text)
                 for side, text in zip(('first', 'second'), texts)]
        candidate = RedundantPair(units[0].node_id, units[1].node_id, units[0].section_id, units[1].section_id, cosines[row])
        pairs.append(Pair(row, key, doc, writer, scores[row], candidate, *units,
                          recap.render_recap_prompt(candidate, *units)))
    return pairs


def _stands_in(text: Any, paragraphs: list[str]) -> bool:
    return isinstance(text, str) and bool(text.strip()) and any(text in p for p in paragraphs)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- The ends -------------------------------------------------------------------------------------

def measured(band: Any, answered: Any, twice: Any, kept: Any) -> bool:
    """D-164 (a) with D-143: whether the reading is valid. ``twice``: answered both times; ``kept``: the same verdict."""
    if not all(type(x) is int for x in (band, answered, twice, kept)) or not 0 <= kept <= twice <= answered <= band or not band:
        raise _refuse(f'{(band, answered, twice, kept)} are no counts of band pairs')
    return answered >= ANSWERED * band and twice >= ANSWERED * band and kept >= KEPT * band


def reading(*, band: Any, answered: Any, twice: Any, kept: Any, low: Any, high: Any, topical: Any, alone_f: Any,
            alone_b: Any) -> str:
    """D-164's four ends in their order. ``low`` and ``high`` bound B minus F; ``alone_*``: topical pairs left alone."""
    if not measured(band, answered, twice, kept):
        return UNMEASURED
    if not all(type(x) is float and math.isfinite(x) for x in (low, high)) or low > high:
        raise _refuse(f'{(low, high)} is no interval')
    if not all(type(x) is int for x in (topical, alone_f, alone_b)) or not 0 <= min(alone_f, alone_b) or not (
            max(alone_f, alone_b) <= topical) or not topical:
        raise _refuse(f'{(topical, alone_f, alone_b)} are no counts of topical pairs')
    if high < 0 or alone_b < ALONE * topical or alone_f - alone_b > LOSS * topical:
        return HARMS
    return EARNS if low > 0 else NO_GAIN


@functools.lru_cache(maxsize=None)
def _design(layout: tuple[int, ...]) -> str:
    """What can be seen with ``layout`` (the band pairs of each document), as JSON; no class and no answer enters.

    A right turn is a band pair where F is wrong and the model right. Turns of equal weight are laid on the band pairs at
    random; the interval sees them if its lower end is above 0."""
    rng = np.random.default_rng(PLACEMENT_SEED)
    place = np.repeat(np.arange(len(layout)), layout)
    order = np.array([place[rng.permutation(len(place))] for _ in range(PLACEMENTS)])
    draws = ood06._doc_bootstrap_counts(len(layout), DRAWS, SEED)

    def seen(right: int, wrong: int) -> float:
        net = np.zeros((PLACEMENTS, len(layout)), dtype=np.int64)
        rows = np.arange(PLACEMENTS)[:, None]
        np.add.at(net, (rows, order[:, :right]), 1)
        np.add.at(net, (rows, order[:, right:right + wrong]), -1)
        return float(np.mean(np.percentile(draws @ net.T, 2.5, axis=0) > 0))

    need = {w: next((r for r in range(w + 1, len(place) - w + 1) if seen(r, w) >= SEEN), None) for w in WRONG_TURNS}
    (_, paraphrases), (alone, topical) = KNOWN['planted_repetition'], KNOWN['topical_overlap']
    whole = dict(band=len(place), answered=len(place), twice=len(place), kept=len(place), low=0.0, high=0.0)
    return json.dumps({
        'band_pairs_by_document': {str(n): layout.count(n) for n in sorted(set(layout) - {0})},
        'placements': PLACEMENTS, 'seed': PLACEMENT_SEED, 'seen_in_share_of_placements': SEEN,
        'right_turns_needed': {str(w): r for w, r in need.items()},
        'balanced_accuracy_gained_by_them': {
            str(w): None if r is None else {'all_paraphrases': (r - w) / (2 * paraphrases), 'all_topical': (r - w) / (2 * topical)}
            for w, r in need.items()},
        'largest_possible_gain': sum((of - n) / (2 * of) for n, of in KNOWN.values()),
        'topical_pairs_turned_wrong_that_read_harms': next(
            k for k in range(topical) if reading(**whole, topical=topical, alone_f=alone, alone_b=alone - k) == HARMS),
    })


# --- Step 1: freeze -------------------------------------------------------------------------------

def code_hashes() -> dict[str, str]:
    return {rel: ood06._sha256_file(REPO / rel) for rel in CODE_FILES}


def _upstream(at: Paths) -> dict[str, dict[str, str]]:
    for group, files in PINS.items():
        for name, want in files.items():
            path = Path(getattr(at, group)) / name
            if not path.is_file() or ood06._sha256_file(path) != want:
                raise _refuse(f'{path} is missing or not the pinned file')
    return PINS


def _frozen(at: Paths) -> dict[str, Any]:
    """The freeze as the files stand now. No time, machine or version in it, so that it comes out the same again."""
    upstream, fit, pairs = _upstream(at), mapping(at), load_pairs(at)
    band = [p for p in pairs if in_band(p.score, fit['slope'])]
    docs = sorted({p.doc for p in pairs})
    with np.load(Path(at.ood04) / 'fast_scores.npz', allow_pickle=False) as table:
        scored = len(table['pair_keys'])
    population = {'scored_pairs': scored, 'settled_by_the_section_rule': scored - len(pairs), 'pairs': len(pairs),
                  'documents': len(docs), 'band_pairs': len(band), 'band_documents': len({p.doc for p in band})}
    if population != POPULATION:
        raise _refuse(f'the pairs and the band are not those of D-164: {population}')
    lines = ''.join(f'{p.key} {_sha(p.prompt)} {in_band(p.score, fit["slope"])}\n' for p in pairs)
    return {
        'status': 'frozen', 'row': ROW, 'gate': GATE, 'decisions': ['D-164'],
        'provisional': True, 'llm_built': True, 'not_a_gate_pass': True,
        'requests_sent': 0, 'gpu_runs': 0, 'cloud_spend_usd': 0.0, 'classes_read': False, 'step2_run': False,
        'rule': rule_spec(), 'mapping': fit, 'population': population, 'pairs_and_prompts_sha256': _sha(lines),
        'design': json.loads(_design(tuple(sum(p.doc == d for p in band) for d in docs))),
        'code_sha256': code_hashes(), 'upstream_sha256': upstream,
    }


def freeze(at: Paths = PRODUCTION) -> dict[str, Any]:
    if ood07._present(at) & set(STEP2_FILES):
        raise _refuse('a step 2 output exists')
    frozen = _frozen(at)
    ood06._atomic_json(Path(at.out) / 'freeze.json', frozen)
    ood06._atomic_json(Path(at.record), {**frozen, 'freeze_sha256': ood06._sha256_file(Path(at.out) / 'freeze.json')})
    return frozen


def verify_freeze(at: Paths = PRODUCTION, allow_step2: bool = False) -> dict[str, Any]:
    """Refuse unless the freeze, its record, the code, the rule and every input are as they were."""
    path, record = Path(at.out) / 'freeze.json', Path(at.record)
    if not path.is_file():
        raise _refuse(f'{path} is missing')
    digest, frozen, now = ood06._sha256_file(path), ood06._load_json(path), _frozen(at)
    if frozen != now:
        raise _refuse(f'{sorted(k for k in {*now, *frozen} if now.get(k) != frozen.get(k))} differ from the freeze')
    if not record.is_file() or record.read_bytes() != ood07._json_bytes({**now, 'freeze_sha256': digest}):
        raise _refuse('the run record does not match freeze.json')
    present = ood07._present(at)
    if unknown := sorted(present - {'freeze.json', *STEP2_FILES}):
        raise _refuse(f'unknown files {unknown}')
    if present & set(STEP2_FILES) and not allow_step2:
        raise _refuse('a step 2 output exists')
    return {'ok': True, 'row': ROW, 'freeze_sha256': digest, 'record_sha256': ood06._sha256_file(record),
            'files': sorted(present)}


# --- Step 2: guards -------------------------------------------------------------------------------

def start(at: Paths, merged: Any = None) -> str:
    """The checks before any step 2 command; gives the sha256 of the freeze."""
    digest = verify_freeze(at, allow_step2=True)['freeze_sha256']
    if not (merged or ood07.merged_on_main)(at.record):
        raise _refuse('the run record is not on origin/main as it stands here (fetch first, if it was just merged)')
    return digest


def ready(at: Paths = PRODUCTION, merged: Any = None) -> dict[str, bool]:
    """Whether a reading could start now. It sends nothing."""
    verify_freeze(at, allow_step2=True)
    try:
        found = bool(slow._resolve_gateway_config(None))
    except SystemExit:
        found = False
    return {'freeze_verifies': True, 'record_on_origin_main': (merged or ood07.merged_on_main)(at.record),
            'gateway_and_key_found': found, 'not_scored_yet': not (Path(at.out) / 'results.json').exists()}


# --- Step 2: read and repair ----------------------------------------------------------------------

def plan(reader: str, pairs: list[Pair], slope: float) -> list[tuple[str, Pair]]:
    """The requests of one reading: the band first, then the band again, then the rest."""
    mine = [p for p in pairs if p.writer != WROTE.get(reader)]
    band = [p for p in mine if in_band(p.score, slope)]
    return [*(('first', p) for p in band), *(('again', p) for p in band),
            *(('first', p) for p in mine if not in_band(p.score, slope))]


class Wire:
    """The transport of the product's client: the gateway's key, a longer wait, and what the reply says about itself."""

    def __init__(self, key: str | None) -> None:
        self.key, self.raw = key, None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), slow._NoRedirect())

    def __call__(self, request: urllib.request.Request) -> io.BytesIO:
        self.raw = None
        if self.key:
            request.add_header('Authorization', f'Bearer {self.key}')
        with self.opener.open(request, timeout=TIMEOUT) as response:
            self.raw = response.read(llm_client._RESPONSE_LIMIT + 1)
        return io.BytesIO(self.raw)

    def said(self) -> dict[str, Any]:
        try:
            body = json.loads(self.raw)
            got = {'reply_model': body['model'], 'finish_reason': body['choices'][0]['finish_reason']}
        except (ValueError, KeyError, IndexError, TypeError, RecursionError):
            return {'reply_model': None, 'finish_reason': None}
        return {k: v if isinstance(v, str) else None for k, v in got.items()}


def ask(client: llm_client.LLMClient, wire: Wire, prompt: str) -> dict[str, Any]:
    """One request. A reply settles it, whatever it holds; no reply in any attempt stops the run and leaves no line."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        began = time.monotonic()
        try:
            content = client.complete(prompt, recap.DEFAULT_SAMPLING)
        except (OSError, http.client.HTTPException) as exc:
            error = type(exc).__name__
            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** (attempt - 1))
            continue
        except ValueError:  # a reply came, but no text in it
            content = None
        return {'content': content, 'attempts': attempt, 'seconds': float(time.monotonic() - began), **wire.said()}
    raise SystemExit(f'stopped: no reply from the gateway in {MAX_ATTEMPTS} attempts ({error}); the same command goes on '
                     'from here')


def verdict(content: str | None) -> str | None:
    """The verdict by the product's parser; None where the product would raise."""
    try:
        return recap.parse_recap_response(content)[0]
    except ValueError:
        return None


def _identity(job: tuple[str, Pair], reader: str, digest: str) -> dict[str, str]:
    which, pair = job
    return {'pass': which, 'key': pair.key, 'prompt_sha256': _sha(pair.prompt), 'model': READERS[reader],
            'freeze_sha256': digest}


def read_journal(at: Paths, name: str, reader: str, jobs: list[tuple[str, Pair]], digest: str) -> list[dict[str, Any]]:
    """The settled requests: the first lines of the plan, in its order. A half-written last line is not one of them."""
    path = Path(at.out) / JOURNAL[name]
    lines = path.read_text(encoding='utf-8').split('\n')[:-1] if path.is_file() else []
    rows = []
    for line, job in zip(lines, jobs):
        try:
            row = json.loads(line)
            content, seconds = row['content'], row['seconds']
            fits = {**row, **_identity(job, reader, digest)} == row
        except (ValueError, KeyError, TypeError):
            raise _refuse(f'{path.name} holds a line that is no answer') from None
        if not fits or not isinstance(content, str | None) or type(seconds) is not float or not 0 <= seconds < math.inf:
            raise _refuse(f'{path.name} holds a line that is not the next request of this freeze')
        rows.append(row)
    if len(lines) > len(jobs):
        raise _refuse(f'{path.name} holds more lines than requests')
    return rows


def _finished(at: Paths, name: str, reader: str, jobs: list[tuple[str, Pair]], digest: str) -> list[dict[str, Any]]:
    rows = read_journal(at, name, reader, jobs, digest)
    if len(rows) < len(jobs):
        raise _refuse(f'{JOURNAL[name]} holds {len(rows)} of {len(jobs)} requests')
    return rows


def shares(rows: list[dict[str, Any]], band: set[str]) -> dict[str, int]:
    """How many band pairs were answered, answered both times, and answered the same both times."""
    said = {which: {r['key']: verdict(r['content']) for r in rows if r['pass'] == which and r['key'] in band}
            for which in ('first', 'again')}
    both = [(said['first'][k], said['again'][k]) for k in band]
    return {'band': len(band), 'answered': sum(a is not None for a, _ in both),
            'twice': sum(None not in x for x in both), 'kept': sum(a is not None and a == b for a, b in both)}


def _read(name: str, reader: str, at: Paths, digest: str, pairs: list[Pair], slope: float) -> dict[str, Any]:
    lease, model = ood07._lease(), READERS[reader]
    if os.environ.get('GQ_MODEL') != model:
        raise _refuse('GQ_MODEL of the lease is another model')
    url, key, _ = slow._resolve_gateway_config(None)
    wire = Wire(key)
    client = llm_client.LLMClient(f'{url}/v1', model, allow_remote=True, transport=wire)
    jobs, path, sent = plan(reader, pairs, slope), Path(at.out) / JOURNAL[name], 0
    with path.open('ab') as journal:
        try:
            fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise _refuse(f'another run writes {path.name}') from None
        done = len(read_journal(at, name, reader, jobs, digest))
        journal.truncate(path.read_bytes().rfind(b'\n') + 1)
        for job in jobs[done:]:
            got = ask(client, wire, job[1].prompt)
            sent += got['attempts']
            journal.write((json.dumps({**_identity(job, reader, digest), **got, 'lease_id': lease}, allow_nan=False)
                           + '\n').encode())
            journal.flush()
    asked = len(read_journal(at, name, reader, jobs, digest))
    return {'ok': True, 'reader': reader, 'requests_sent': sent, 'asked': asked, 'of': len(jobs)}


def _reader(model: str) -> str:
    for reader, its in READERS.items():
        if its == model:
            return reader
    raise _refuse(f'model {model!r} is none of {sorted(READERS.values())}')


def _not_scored(at: Paths) -> None:
    if (Path(at.out) / 'results.json').exists():
        raise _refuse('already scored')


def read(model: str, at: Paths = PRODUCTION, merged: Any = None) -> dict[str, Any]:
    """Ask one reader; the same command goes on after an interruption."""
    digest, reader = start(at, merged), _reader(model)
    _not_scored(at)
    return _read(reader, reader, at, digest, load_pairs(at), mapping(at)['slope'])


def _band_shares(at: Paths, name: str, digest: str, pairs: list[Pair], slope: float) -> tuple[list[dict], dict[str, int]]:
    rows = _finished(at, name, DECIDES, plan(DECIDES, pairs, slope), digest)
    return rows, shares(rows, {p.key for p in pairs if in_band(p.score, slope)})


def repair(model: str, at: Paths = PRODUCTION, merged: Any = None) -> dict[str, Any]:
    """The one repair (D-140 item 3): the whole reading once more into a new file, only if the first is not valid."""
    digest, reader = start(at, merged), _reader(model)
    if reader != DECIDES:
        raise _refuse(f'{reader} decides nothing and is not repaired')
    pairs, slope = load_pairs(at), mapping(at)['slope']
    jobs = plan(reader, pairs, slope)
    if len(read_journal(at, 'repair', reader, jobs, digest)) == len(jobs):
        raise _refuse('there is no second repair')
    _not_scored(at)
    if measured(**_band_shares(at, reader, digest, pairs, slope)[1]):
        raise _refuse('the reading is valid and is not repaired')
    return _read('repair', reader, at, digest, pairs, slope)


# --- Step 2: score --------------------------------------------------------------------------------

def classified(pair: Pair, slope: float, content: str | None, model: str) -> tuple[bool, str]:
    """(flagged, who decided) by the product's path; ``content`` is the stored answer, None where there is none."""
    def stored(request: urllib.request.Request) -> io.BytesIO:
        if json.loads(request.data)['messages'] != [{'role': 'user', 'content': pair.prompt}]:
            raise _refuse('the product asks another question than the one that was answered')
        return io.BytesIO(json.dumps({'choices': [{'message': {'content': content}}]}).encode())

    fast = recap.FastRecapScore(probability(pair.score, slope), 'fast score')
    client = None if content is None else llm_client.LLMClient('http://127.0.0.1:9/v1', model, transport=stored)
    got = recap.classify_pair_two_layer(pair.candidate, pair.first, pair.second, fast_scorer=lambda *_: fast, client=client,
                                        low_threshold=LOW, high_threshold=HIGH)
    return got.verdict == recap.VERDICT_REPETITION, got.source


def _balanced(hits: np.ndarray, alone: np.ndarray, p: np.ndarray, n: np.ndarray, draws: np.ndarray) -> dict[str, Any]:
    """Mean of hits / p and alone / n with its interval, in whole numbers until the one division. With the arms'
    differences in ``hits`` and ``alone`` it gives the difference of their balanced accuracies."""
    def rate(counts: np.ndarray) -> np.ndarray:
        h, a, of_p, of_n = (counts @ x for x in (hits, alone, p, n))
        valid = (of_p > 0) & (of_n > 0)
        return (h * of_n + a * of_p)[valid] / (2 * of_p * of_n)[valid]

    values = rate(draws)
    return {'point': float(rate(np.ones((1, len(p)), dtype=np.int64))[0]), 'ci_lo': float(np.percentile(values, 2.5)),
            'ci_hi': float(np.percentile(values, 97.5)), 'n_valid_draws': len(values)}


def figures(docs: list[str], doc_of: list[str], planted: np.ndarray, flags: dict[str, np.ndarray]) -> dict[str, Any]:
    """Recall, topical pairs left alone and balanced accuracy of each arm, and B minus F, with one set of draws."""
    place = {d: i for i, d in enumerate(docs)}
    at = np.array([place.get(d, -1) for d in doc_of])
    draws = ood06._doc_bootstrap_counts(len(docs), DRAWS, SEED)

    def by_doc(mask: np.ndarray) -> np.ndarray:
        return np.bincount(at[mask & (at >= 0)], minlength=len(docs)).astype(np.int64)

    p, n, out, right = by_doc(planted), by_doc(~planted), {}, {}
    for arm, flagged in flags.items():
        right[arm] = by_doc(planted & flagged), by_doc(~planted & ~flagged)
        out[arm] = {'balanced_accuracy': _balanced(*right[arm], p, n, draws)}
        for name, over, under in (('recall', right[arm][0], p), ('topical_specificity', right[arm][1], n)):
            cell = ood06._cell(over, under, draws, '')
            out[arm][name] = {'point': cell['point'], 'ci_lo': cell['ci_lo'], 'ci_hi': cell['ci_hi'],
                              'numerator': cell['n_correct'], 'denominator': cell['n_pairs']}
    change = [b - f for b, f in zip(right['B'], right['F'])]
    out['difference'] = {'balanced_accuracy': _balanced(*change, p, n, draws)}
    return out


def score(at: Paths = PRODUCTION, merged: Any = None) -> dict[str, Any]:
    """The shares of the reading first. If a repair is due, they are shown and nothing is written. Otherwise the end, once."""
    digest = start(at, merged)
    _not_scored(at)
    if np.__version__ != NUMPY:
        raise _refuse(f'score needs numpy {NUMPY}, got {np.__version__}')
    pairs, slope = load_pairs(at), mapping(at)['slope']
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        rows, band = _band_shares(at, DECIDES, digest, pairs, slope)
        head = {'row': ROW, 'gate': GATE, 'freeze_sha256': digest, 'provisional': True, 'llm_built': True,
                'not_a_gate_pass': True, 'repaired': (Path(at.out) / JOURNAL['repair']).exists()}
        if head['repaired']:
            if measured(**band):
                raise _refuse('a repair of a valid reading does not count')
            head['band_before_the_repair'] = band
            rows, band = _band_shares(at, 'repair', digest, pairs, slope)
        elif not measured(**band):
            return {'status': 'repair needed', 'band': band}
        head['band'] = band
        results = {**head, **_outcome(at, digest, pairs, slope, rows, band)} if measured(**band) else {
            **head, 'reading': UNMEASURED}
    ood06._atomic_json(Path(at.out) / 'results.json', results)
    return results


def _outcome(at: Paths, digest: str, pairs: list[Pair], slope: float, rows: list[dict[str, Any]],
             band: dict[str, int]) -> dict[str, Any]:
    """Both arms, their figures, the end, and what stands beside it. Here the classes are read, for the first time."""
    classes, _, all_docs, stratum = ood06._load_public_rows(Path(at.ood04), OOD04_FREEZE)
    class_of = [classes[p.row]['true_class'] for p in pairs]
    planted = np.array([c == 'planted_repetition' for c in class_of])
    answers = {r['key']: r['content'] for r in rows if r['pass'] == 'first' and verdict(r['content'])}
    arms = {'F': [classified(p, slope, None, READERS[DECIDES]) for p in pairs],
            'B': [classified(p, slope, answers.get(p.key), READERS[DECIDES]) for p in pairs]}
    inside = np.array([in_band(p.score, slope) for p in pairs])
    want = {'F': ['fast_scorer'] * len(pairs),
            'B': ['llm' if i and p.key in answers else 'fast_scorer' for i, p in zip(inside, pairs)]}
    if {arm: [source for _, source in its] for arm, its in arms.items()} != want:
        raise _refuse("the product's path took an answer outside the band, or none inside it")
    flags = {arm: np.array([flagged for flagged, _ in its]) for arm, its in arms.items()}

    scopes = {scope: [d for d in all_docs if scope in ('all', stratum[d])] for scope in ood06.SCOPES}
    doc_of = [p.doc for p in pairs]
    cells = {scope: figures(docs, doc_of, planted, flags) for scope, docs in scopes.items()}
    recall, alone_f, alone_b = (cells['all'][arm][m] for arm, m in (('F', 'recall'), ('F', 'topical_specificity'),
                                                                   ('B', 'topical_specificity')))
    if {c: (x['numerator'], x['denominator']) for c, x in zip(KNOWN, (recall, alone_f))} != KNOWN:
        raise _refuse('the fast score alone does not give what OOD-06 reported')
    difference = cells['all']['difference']['balanced_accuracy']

    turned: dict[str, Any] = {}
    for scope, docs in scopes.items():
        here = inside & np.isin(doc_of, docs)
        turned[scope] = {}
        for name, mask in (('planted_repetition', planted), ('topical_overlap', ~planted)):
            changed = here & mask & (flags['B'] != flags['F'])
            turned[scope][name] = {'band': int((here & mask).sum()), 'right': int((changed & (flags['B'] == planted)).sum()),
                                   'wrong': int((changed & (flags['B'] != planted)).sum())}

    lines = {DECIDES: rows, **{r: _if_finished(at, r, pairs, slope, digest) for r in READERS if r != DECIDES}}
    said = {r: its and {x['key']: verdict(x['content']) for x in its if x['pass'] == 'first'} for r, its in lines.items()}
    by_class = {c: [p.key for p, its in zip(pairs, class_of) if its == c] for c in KNOWN}
    return {
        'reading': reading(**band, low=difference['ci_lo'], high=difference['ci_hi'], topical=alone_f['denominator'],
                           alone_f=alone_f['numerator'], alone_b=alone_b['numerator']),
        'figures': cells, 'turned': turned,
        'verdicts': {r: its and {c: _tally([its[k] for k in keys if k in its]) for c, keys in by_class.items()}
                     for r, its in said.items()},
        'side_by_side': said['qwen'] and {c: _side_by_side(said['gemma'], said['qwen'], keys) for c, keys in by_class.items()},
        'requests': {r: its and _requests(its) for r, its in lines.items()},
    }


def _if_finished(at: Paths, reader: str, pairs: list[Pair], slope: float, digest: str) -> list[dict[str, Any]] | None:
    jobs = plan(reader, pairs, slope)
    rows = read_journal(at, reader, reader, jobs, digest)
    return rows if len(rows) == len(jobs) else None


def _tally(verdicts: list[str | None]) -> dict[str, int]:
    return {'pairs': len(verdicts), **{v: verdicts.count(v) for v in (recap.VERDICT_REPETITION, recap.VERDICT_INTENTIONAL_RECAP)},
            'unanswered': verdicts.count(None)}


def _side_by_side(gemma: dict[str, Any], qwen: dict[str, Any], keys: list[str]) -> dict[str, int]:
    both = [(gemma[k], qwen[k]) for k in keys if gemma.get(k) and qwen.get(k)]
    return {'pairs': len(both), 'same': sum(a == b for a, b in both),
            **{f'{r}_repetition': sum(x[i] == recap.VERDICT_REPETITION for x in both) for i, r in enumerate(('gemma', 'qwen'))}}


def _requests(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {'answers': len(rows), 'cut_at_the_token_budget': sum(r['finish_reason'] == 'length' for r in rows),
            'seconds': ood07._quantiles([r['seconds'] for r in rows]),
            'models_named_in_the_replies': sorted({str(r['reply_model']) for r in rows})}


# --- Command line ---------------------------------------------------------------------------------

# The unload command of AGENTS.md (D-089), word for word.
_UNLOAD = r"""/work/gpuqueue/bin/gq run -c llm=<model id> -e 1m -n "<row/lane> unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ <model id>"""


def step2_commands() -> dict[str, str]:
    """The commands of step 2, in their order."""
    def module(cap: int, words: str) -> str:
        return (f'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS={cap} OMP_NUM_THREADS={cap} '
                f'MKL_NUM_THREADS={cap} /work/embed-write/.venv/bin/python -m experiments.{GATE} {words}')

    def cpu(words: str, note: str) -> str:
        return f'/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write OOD-08 step 2 {note}" -- {module(2, words)}'

    def model(words: str, reader: str, estimate: str) -> str:  # GQ_MODEL exists only inside the lease
        return (f'/work/gpuqueue/bin/gq run -c llm={READERS[reader]} -e {estimate} -n "embed-write OOD-08 step 2 {words} '
                f'{reader}" -- bash -c \'{module(1, words)} --model "$GQ_MODEL"\'')

    def unload(reader: str) -> str:
        return _UNLOAD.replace('<row/lane>', 'embed-write OOD-08').replace('<model id>', READERS[reader])

    return {
        'ready': f'git fetch -q origin main && {module(1, "ready")}',
        'verify-freeze': cpu('verify-freeze', 'verify-freeze'),
        'read gemma': model('read', 'gemma', '25m'),
        'read qwen': model('read', 'qwen', '35m'),
        'unload qwen': unload('qwen'),
        'score': cpu('score', 'score'),
        'repair gemma': model('repair', 'gemma', '25m'),
        'score after the repair': cpu('score', 'score after the repair'),
        'unload gemma': unload('gemma'),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='OOD-08: does the uncertain band beat the fast score alone')
    sub = parser.add_subparsers(dest='cmd', required=True)
    for cmd in ('freeze', 'verify-freeze', 'ready', 'read', 'repair', 'score'):
        p = sub.add_parser(cmd)
        for name, path in PRODUCTION._asdict().items():
            p.add_argument(f'--{name}', type=Path, default=path)
        if cmd in ('read', 'repair'):
            p.add_argument('--model', required=True)
        if cmd == 'verify-freeze':
            p.add_argument('--allow-step2-outputs', action='store_true')
    args = parser.parse_args(argv)
    at = Paths(**{name: getattr(args, name) for name in Paths._fields})
    good = True
    if args.cmd == 'freeze':
        freeze(at)
        shown: Any = {'ok': True, 'freeze_sha256': ood06._sha256_file(at.out / 'freeze.json')}
    elif args.cmd == 'verify-freeze':
        shown = verify_freeze(at, allow_step2=args.allow_step2_outputs)
    elif args.cmd == 'ready':
        shown = ready(at)
        good = all(shown.values())
    elif args.cmd == 'score':
        shown = score(at)
        good = 'status' not in shown
    else:
        shown = {'read': read, 'repair': repair}[args.cmd](args.model, at)
    print(json.dumps(shown, indent=2, sort_keys=True))
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
