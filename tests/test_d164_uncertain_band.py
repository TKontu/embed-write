"""OOD-08 (R313/A636, D-164): does asking a local model near the cut-off beat the fast repetition score alone? Invented
text and a fake gateway only. Sockets are blocked for the whole file, the gateway address and the keys are dead."""
import contextlib
import copy
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

import numpy as np

from analysis import redundancy_recap as recap
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d118_ood06_cutoff_transfer as ood06
from experiments import d164_uncertain_band as mod
from tests.test_public_checkers import repository_files
from tests.test_llm_unload import D089_UNLOAD_BEFORE_D196

REPO = Path(__file__).resolve().parent.parent
GEMMA, QWEN = 'c2.gemma-26b', 'c0.qwen3.8-27b-hq'
UNMEASURED, HARMS, EARNS, NO_GAIN = 'not measured', 'the band harms', 'the band earns its place', 'no gain shown'
CUT = 5.5625
REPEATS, RECAP = 'repetition', 'intentional_recap'
DEAD = {'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'dead', 'LOCAL_LLM_API_KEY': 'dead',
        'GQ_LEASE_ID': 'invented', 'GQ_MODEL': GEMMA}
REAL_OPENER = urllib.request.build_opener
REAL_PINS = mod.PINS
REACHED = []  # every address a test tried to connect to
OPENED = []   # every file opened while WATCH is on
WATCH = [False]
sys.addaudithook(lambda event, args: OPENED.append(str(args[0])) if WATCH[0] and event == 'open' else None)


def _blocked(*args, **kw):
    REACHED.append(args[-1] if args else kw)
    raise PermissionError('sockets are blocked in this test file')


def setUpModule():
    for target, name in ((socket.socket, 'connect'), (socket.socket, 'connect_ex'), (socket, 'create_connection'),
                         (socket, 'getaddrinfo')):
        patcher = mock.patch.object(target, name, _blocked)
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)
    for patcher in (mock.patch.dict(os.environ, DEAD), mock.patch.object(slow, 'DEFAULT_GQ_ENV', Path('/nonexistent')),
                    mock.patch.object(slow, 'DEFAULT_REPO_ENV', Path('/nonexistent')),
                    mock.patch.object(mod.time, 'sleep', lambda s: None)):
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows))


# --- an invented OOD-04, its public pool and an invented MV-117, of the real size ----------------------------------

WORDS = ('lantern harbour copper willow orchard compass quartz velvet meadow anchor timber saddle ribbon candle marble '
         'thistle barrel kettle garden shutter').split()
BAND_DOCS = [3] * 10 + [2] * 7 + [1] * 11  # 55 pairs in 28 documents


def phrase(rng, n=12):
    return ' '.join(rng.choice(WORDS) for _ in range(n)).capitalize()


def make_world(root):
    """480 paraphrases, 240 topical and 108 recap pairs. In the band 30 paraphrases (10 under the cut-off) and 25 topical
    pairs (4 above it); outside it 11 misses and 3 false flags. Every second text ends in 'Mark <row>.'"""
    rng = random.Random(11)
    docs = [f'doc{d:02d}' for d in range(40)]
    stratum = {d: 'stem_arxiv' if i % 4 else 'gutenberg_prose' for i, d in enumerate(docs)}
    band_left = dict(zip(rng.sample(docs, 28), BAND_DOCS))
    recap_of = {d: 3 if i < 28 else 2 for i, d in enumerate(docs)}  # 28 * 3 + 12 * 2 = 108
    items, rows, sections, made = [], [], {}, {'qwen4_35b': [], 'qwen38_27b': []}
    for d in docs:
        for letter, n in (('A', 6), ('B', recap_of[d]), ('C', 6)):
            for _ in range(n):
                seq = len(items) + 1
                first = f'{phrase(rng)}, number {seq}.'
                its = [f'ood04_{letter}_{seq:04d}::{s}' for s in (made if letter == 'A' else ['natural'])]
                second = None
                for key in its:
                    text = f'{phrase(rng)}. Mark {len(rows)}.'
                    rows.append({'key': key, 'doc': d, 'letter': letter, 'first': first, 'second': text,
                                 'cosine': round(rng.uniform(0.6, 1), 6)})
                    if letter == 'A':
                        made[key.split('::')[1]].append({'item_id': key.split('::')[0], 'status': 'ok', 'valid': True,
                                                         'paraphrase': text, 'model_arm': key.split('::')[1]})
                    else:
                        second = text
                kinds = ('body', rng.choice(('conclusion', 'abstract', 'conclusions')) if letter == 'B' else 'body')
                item = {'item_id': f'ood04_{letter}_{seq:04d}', 'doc': d, 'super_domain': stratum[d],
                        'true_class': ood06.CLASS_OF_LETTER[letter], 'label': int(letter == 'A'),
                        'first_text': first, 'second_text': second,
                        'bge_cosine': None if letter == 'A' else rows[-1]['cosine']}
                for side, kind, text in zip(('first', 'second'), kinds, (first, second)):
                    place = f's{seq}-{side}'
                    item |= {f'{side}_section': place, f'{side}_heading': f'Heading {place}',
                             f'{side}_section_type_norm': kind, f'{side}_section_type_raw': f'Raw {kind}'}
                    sections[d, place] = f'{phrase(rng)}. {text or phrase(rng)} {phrase(rng)}.'
                items.append(item)
    # scores: the band first, with the classes mixed over its documents
    chosen = []
    for d, n in band_left.items():
        chosen += rng.sample([r for r in rows if r['doc'] == d and r['letter'] != 'B'], n)
    want = {'A': [False] * 10 + [True] * 20, 'C': [True] * 4 + [False] * 21}
    while sum(r['letter'] == 'A' for r in chosen) != 30:  # swap a pair for one of the other class in its document
        more = 'A' if sum(r['letter'] == 'A' for r in chosen) > 30 else 'C'
        old = rng.choice([r for r in chosen if r['letter'] == more])
        chosen[chosen.index(old)] = rng.choice([r for r in rows if r['doc'] == old['doc'] and r not in chosen
                                                and r['letter'] == ('C' if more == 'A' else 'A')])
    for letter, flags in want.items():
        rng.shuffle(flags)
        for r, over in zip([r for r in chosen if r['letter'] == letter], flags):
            r['score'] = CUT + (1 if over else -1) * round(rng.uniform(0.05, 1.0), 4)
    next(r for r in chosen if r['letter'] == 'A' and r['score'] > CUT)['score'] = CUT  # on the cut-off is flagged
    for letter, odd, usual in (('A', 11, 1), ('C', 3, -1)):
        rest = [r for r in rows if r['letter'] == letter and 'score' not in r]
        turned = {id(r) for r in rng.sample(rest, odd)}
        for r in rest:
            r['score'] = CUT + usual * (-1 if id(r) in turned else 1) * round(rng.uniform(2.5, 8), 4)
    for r in rows:
        r.setdefault('score', CUT + round(rng.uniform(-1, 1), 4))  # recap pairs stand in the band and are never read
    freeze = 'f' * 64
    folder = root / 'ood04'
    folder.mkdir()
    order = [it['item_id'] for it in items]
    rng.shuffle(order)
    (folder / 'pairs_manifest.json').write_text(json.dumps({
        'freeze_sha256': freeze, 'all_docs': docs, 'super_domain_of_doc': stratum, 'query_order': order, 'items': items}))
    for arm, its in made.items():
        jsonl(folder / f'generated_{arm}.jsonl', its)
    columns = {a: np.zeros(len(rows)) for a in ood06.ARMS}
    columns['deberta_nli_bidir_min'] = np.array([r['score'] for r in rows])
    columns['bge_cosine'] = np.array([r['cosine'] for r in rows])
    np.savez(folder / 'fast_scores.npz', freeze_sha256=np.asarray(freeze), pair_keys=np.asarray([r['key'] for r in rows]),
             pair_ids=np.asarray([r['key'].split('::')[0] for r in rows]), doc_ids=np.asarray([r['doc'] for r in rows]),
             section_rule=np.array([float(r['letter'] == 'B') for r in rows]), **columns)
    public = root / 'public'
    public.mkdir()
    jsonl(public / 'sections.jsonl', [{'doc': d, 'section': s, 'heading': f'Heading {s}',
                                       'paragraphs': [{'paragraph': 0, 'text': t}]} for (d, s), t in sections.items()])
    (public / 'manifest.json').write_text(json.dumps({
        'sections_sha256': sha(public / 'sections.jsonl'),
        'documents': [{'doc_id': d, 'license': sorted(mod.ood04.ALLOWED_LICENSES)[0], 'super_domain': stratum[d],
                       'domain': 'invented'} for d in docs]}))
    mv117 = root / 'mv117'
    mv117.mkdir()
    keys, low = [], []
    for k in range(523):
        planted = k < 318
        low.append(rng.gauss(7 if planted else 1.5, 2.6))
        keys.append(f"mv117_{'A' if planted else rng.choice('BC')}_{k:04d}::{'qwen4_35b' if planted else 'natural'}")
    np.savez(mv117 / 'fast_scores.npz', pair_keys=np.asarray(keys), deberta_nli_bidir_min=np.asarray(low))
    return {'docs': docs, 'stratum': stratum, 'rows': rows, 'items': {it['item_id']: it for it in items},
            'private': (low, [int('_A_' in k) for k in keys])}


# --- a fake gateway under the product's own client -----------------------------------------------------------------

def reply(verdict, confidence=0.9, rationale='Same point.'):
    return json.dumps({'verdict': verdict, 'confidence': confidence, 'rationale': rationale})


class Gateway:
    """Stands where urllib's opener stands. ``answer(row, time asked)`` gives the content, an exception or whole bytes."""

    def __init__(self, answer):
        self.answer, self.asked, self.sent = answer, [], []

    def __call__(self, *handlers):
        return self

    def open(self, req, timeout=None):
        body = json.loads(req.data)
        self.sent.append((req.full_url, body, timeout, dict(req.header_items())))
        row = int(re.search(r'Mark (\d+)\.', body['messages'][0]['content'])[1])
        self.asked.append(row)
        got = self.answer(row, self.asked.count(row))
        if isinstance(got, Exception):
            raise got
        if not isinstance(got, bytes):
            got = json.dumps({'model': body['model'], 'choices': [
                {'message': {'content': got}, 'finish_reason': 'stop'}]}).encode()
        return io.BytesIO(got)


_STORED = {}


class World(unittest.TestCase):
    """The invented folders, the pins changed to them, and an empty output folder."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        if not _STORED:
            keep = Path(tempfile.mkdtemp())
            unittest.addModuleCleanup(shutil.rmtree, keep)
            _STORED.update(root=keep, data=make_world(keep))
        for name in ('ood04', 'public', 'mv117'):
            shutil.copytree(_STORED['root'] / name, self.root / name)
        self.data = _STORED['data']
        self.rows = self.data['rows']
        self.at = mod.Paths(out=self.root / 'out', ood04=self.root / 'ood04', mv117=self.root / 'mv117',
                            public=self.root / 'public', record=self.root / 'record.json')
        self.pin()
        self.patch(mod, 'OOD04_FREEZE', 'f' * 64)
        self.outside = [k for k, r in enumerate(self.rows) if r['letter'] != 'B']
        self.band = [k for k in self.outside if abs(self.rows[k]['score'] - CUT) < 1.2]
        self.right = {k: REPEATS if self.rows[k]['letter'] == 'A' else RECAP for k in self.outside}
        self.fast = {k: REPEATS if self.rows[k]['score'] >= CUT else RECAP for k in self.outside}
        self.says = {}  # row -> content, or a function of the time asked; the right verdict where nothing is set
        self.gateway = Gateway(self.answer)
        self.patch(urllib.request, 'build_opener', self.gateway)

    def answer(self, row, time):
        got = self.says.get(row, reply(self.right[row]))
        return got(time) if callable(got) else got

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def pin(self):
        self.patch(mod, 'PINS', {g: {f: sha(getattr(self.at, g) / f) for f in files} for g, files in mod.PINS.items()})

    def refuses(self, words, call, *args, **kw):
        with self.assertRaises(SystemExit) as caught:
            call(*args, **kw)
        self.assertIn(words, str(caught.exception))

    def run_it(self, call, model=GEMMA, merged=lambda record: True):
        with mock.patch.dict(os.environ, {'GQ_MODEL': model}):
            return call(model, self.at, merged=merged)

    def read(self, model=GEMMA, **kw):
        return self.run_it(mod.read, model, **kw)

    def repair(self, model=GEMMA, **kw):
        return self.run_it(mod.repair, model, **kw)

    def score(self):
        return mod.score(self.at, merged=lambda record: True)

    def all_of_it(self, says=None):
        self.says = says or {}
        mod.freeze(self.at)
        self.read()
        return self.score()

    def journal(self, name='gemma'):
        return self.at.out / f'answers_{name}.jsonl'

    def lines(self, name='gemma'):
        return [json.loads(x) for x in self.journal(name).read_text().splitlines()]

    def change(self, group, name, how):
        """Change one JSON file of the invented world and pin it as changed."""
        path = getattr(self.at, group) / name
        data = json.loads(path.read_text())
        how(data)
        path.write_text(json.dumps(data))
        self.pin()


# --- the mapping ---------------------------------------------------------------------------------------------------

class MappingTests(World):
    def test_the_slope_solves_the_two_equations_of_the_fit(self):
        scores, y = self.data['private']
        got = mod.fit_slope(scores, y)
        p = [1 / (1 + math.exp(-(got['intercept'] + got['slope'] * s))) for s in scores]
        self.assertAlmostEqual(math.fsum(a - b for a, b in zip(y, p)), 0, delta=1e-9)
        self.assertAlmostEqual(math.fsum((a - b) * s for a, b, s in zip(y, p, scores)), 0, delta=1e-9)
        self.assertLess(got['largest_gradient'], 1e-9)
        mod.freeze(self.at)
        frozen = json.loads(self.at.record.read_text())['mapping']
        self.assertEqual(frozen['slope'], got['slope'])
        for edge, q in (('band_from', 0.25), ('band_to', 0.75)):
            self.assertAlmostEqual(1 / (1 + math.exp(-got['slope'] * (frozen[edge] - CUT))), q, delta=1e-12)

    def test_a_fit_that_does_not_settle_or_holds_no_number_refuses(self):
        for scores, y in (([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1]), ([1.0, math.nan, 2.0, 3.0], [0, 1, 0, 1]),
                          ([1.0, 2.0], [1, 1])):
            with self.subTest(scores=scores):
                self.refuses('refused', mod.fit_slope, scores, y)

    def test_half_at_the_cut_off_whatever_the_slope(self):
        for slope in (0.5, 0.8215712095010561, 2.0):
            self.assertEqual(mod.probability(CUT, slope), 0.5)
            self.assertLess(mod.probability(math.nextafter(CUT, 0) - 1e-9, slope), 0.5)
            self.assertAlmostEqual(mod.probability(CUT + math.log(3) / slope, slope), 0.75, delta=1e-12)

    def test_the_products_path_takes_an_answer_only_strictly_between_its_two_thresholds(self):
        up, down = (lambda x: math.nextafter(x, 1)), (lambda x: math.nextafter(x, 0))
        mod.freeze(self.at)
        pair = mod.load_pairs(self.at)[0]
        for p, asked in ((0.25, False), (up(0.25), True), (down(0.25), False), (0.5, True), (down(0.75), True),
                         (0.75, False), (up(0.75), False), (0.0, False), (1.0, False)):
            for said in (REPEATS, RECAP):
                with self.subTest(p=p, said=said), mock.patch.object(mod, 'probability', lambda *a: p):
                    flagged, source = mod.classified(pair, 0.8, reply(said), GEMMA)
                    self.assertEqual(source, 'llm' if asked else 'fast_scorer')
                    self.assertEqual(flagged, (said == REPEATS) if asked else p >= 0.5)
                    self.assertEqual(mod.in_band(pair.score, 0.8), asked)
                    self.assertEqual(mod.classified(pair, 0.8, None, GEMMA), (p >= 0.5, 'fast_scorer'))

    def test_an_answer_to_another_prompt_is_not_taken(self):
        mod.freeze(self.at)
        one, two = [p for p in mod.load_pairs(self.at) if mod.in_band(p.score, 0.8)][:2]
        self.assertNotEqual(one.prompt, two.prompt)
        with self.assertRaises(SystemExit):
            mod.classified(one._replace(prompt=two.prompt), 0.8, reply(REPEATS), GEMMA)


# --- the ends ------------------------------------------------------------------------------------------------------

class ReadingTests(unittest.TestCase):
    GOOD = dict(band=55, answered=55, twice=55, kept=55, low=0.001, high=0.02, topical=240, alone_f=233, alone_b=233)

    def says(self, **changed):
        return mod.reading(**{**self.GOOD, **changed})

    def test_every_end_at_and_around_its_bars_in_the_order_of_the_ruling(self):
        up, down = math.nextafter(0, 1), math.nextafter(0, -1)
        bad = dict(low=-0.2, high=-0.1, alone_b=100)
        for changed, want in (
                ({}, EARNS),
                # (a): 95 % of 55 is 52.25, 90 % is 49.5
                (dict(answered=53, twice=53, kept=53), EARNS), (dict(answered=52, twice=52, kept=52), UNMEASURED),
                (dict(twice=53, kept=53), EARNS), (dict(twice=52, kept=52), UNMEASURED),
                (dict(kept=50), EARNS), (dict(kept=49), UNMEASURED), (dict(twice=53, kept=49), UNMEASURED),
                (dict(band=100, answered=95, twice=95, kept=90), EARNS), (dict(band=100, answered=94, twice=94, kept=90), UNMEASURED),
                (dict(band=100, answered=100, twice=94, kept=94), UNMEASURED), (dict(band=100, answered=95, twice=95, kept=89), UNMEASURED),
                (dict(kept=49, **bad), UNMEASURED), (dict(kept=49, low=None, high=None, alone_f=None, alone_b=None), UNMEASURED),
                # (b)
                (dict(low=-0.1, high=down), HARMS), (dict(low=-0.1, high=0.0), NO_GAIN), (dict(low=-0.1, high=up), NO_GAIN),
                (dict(alone_f=192, alone_b=192), EARNS), (dict(alone_f=191, alone_b=191), HARMS),
                (dict(alone_b=226), EARNS), (dict(alone_b=225), HARMS),
                (dict(topical=100, alone_f=95, alone_b=92), EARNS), (dict(topical=100, alone_f=95, alone_b=91), HARMS),
                (dict(topical=100, alone_f=83, alone_b=80), EARNS), (dict(topical=100, alone_f=82, alone_b=79), HARMS),
                (dict(alone_b=240), EARNS), (dict(topical=100, alone_f=85, alone_b=99), EARNS),  # leaving more alone is no harm
                # (c) and (d)
                (dict(low=up), EARNS), (dict(low=0.0), NO_GAIN), (dict(low=down), NO_GAIN), (dict(low=0.0, high=0.0), NO_GAIN)):
            with self.subTest(**changed):
                self.assertEqual(self.says(**changed), want)

    def test_a_figure_that_is_missing_or_no_number_refuses(self):
        for name in self.GOOD:
            for wrong in (None, math.nan, math.inf, True, '1', -1 if name not in ('low', 'high') else 5):
                with self.subTest(name=name, wrong=wrong), self.assertRaises(SystemExit):
                    self.says(**{name: wrong})
        for changed in (dict(answered=56), dict(answered=54), dict(twice=54, kept=55), dict(alone_f=241), dict(alone_b=241),
                        dict(low=0.5, high=0.4), dict(topical=0, alone_f=0, alone_b=0), dict(band=0, answered=0, twice=0, kept=0)):
            with self.subTest(**changed), self.assertRaises(SystemExit):
                self.says(**changed)

    def test_the_numbers_of_the_ruling(self):
        self.assertEqual((mod.CUTOFF, mod.LOW, mod.HIGH), (CUT, 0.25, 0.75))
        self.assertEqual((mod.READERS, mod.DECIDES), ({'gemma': GEMMA, 'qwen': QWEN}, 'gemma'))
        self.assertEqual((mod.DRAWS, mod.SEED), (2000, 606100))
        self.assertEqual((mod.UNMEASURED, mod.HARMS, mod.EARNS, mod.NO_GAIN), (UNMEASURED, HARMS, EARNS, NO_GAIN))


# --- step 1 --------------------------------------------------------------------------------------------------------

class FreezeTests(World):
    def test_a_second_freeze_is_byte_identical_and_verifies(self):
        mod.freeze(self.at)
        first = (self.at.out / 'freeze.json').read_bytes(), self.at.record.read_bytes()
        mod.freeze(self.at)
        self.assertEqual(first, ((self.at.out / 'freeze.json').read_bytes(), self.at.record.read_bytes()))
        self.assertTrue(mod.verify_freeze(self.at)['ok'])
        frozen = json.loads(first[0])
        self.assertEqual(frozen['population'], {'scored_pairs': 828, 'settled_by_the_section_rule': 108, 'pairs': 720,
                                                'documents': 40, 'band_pairs': 55, 'band_documents': 28})
        self.assertEqual((frozen['requests_sent'], self.gateway.asked), (0, []))

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        mod.freeze(self.at)
        files = [getattr(self.at, g) / f for g, its in mod.PINS.items() for f in its]
        self.assertEqual(len(files), 7)
        for path in [*files, self.at.out / 'freeze.json', self.at.record]:
            whole = path.read_bytes()
            for changed in (whole + b' ', bytes([whole[0] ^ 1]) + whole[1:], None):
                path.unlink() if changed is None else path.write_bytes(changed)
                with self.subTest(path=path.name, gone=changed is None):
                    self.refuses('refused', mod.verify_freeze, self.at)
                path.write_bytes(whole)
        self.assertTrue(mod.verify_freeze(self.at)['ok'])
        for rel in mod.CODE_FILES:
            with self.subTest(code=rel), mock.patch.object(mod, 'code_hashes', lambda: {**REAL_HASHES(), rel: '0'}):
                self.refuses('code_sha256', mod.verify_freeze, self.at)

    def test_every_code_file_is_hashed_as_it_stands(self):
        self.assertEqual(mod.code_hashes(), {rel: sha(REPO / rel) for rel in mod.CODE_FILES})

    def test_a_changed_rule_refuses(self):
        mod.freeze(self.at)
        for name, value in (('SEED', 1), ('MAX_ATTEMPTS', 9), ('TIMEOUT', 5.0), ('DECIDES', 'qwen')):
            with self.subTest(name=name), mock.patch.object(mod, name, value):
                self.refuses('rule', mod.verify_freeze, self.at)
        with mock.patch.object(recap, 'DEFAULT_SAMPLING', recap.SamplingParams(1, 0.0, 1.0, 256)):
            self.refuses('rule', mod.verify_freeze, self.at)

    def test_a_step_2_output_or_an_unknown_file_refuses(self):
        mod.freeze(self.at)
        for name in ('answers_gemma.jsonl', 'answers_gemma_repair.jsonl', 'answers_qwen.jsonl', 'results.json'):
            (self.at.out / name).write_text('')
            self.refuses('step 2', mod.freeze, self.at)
            self.refuses('step 2', mod.verify_freeze, self.at)
            self.assertTrue(mod.verify_freeze(self.at, allow_step2=True)['ok'])
            (self.at.out / name).unlink()
        (self.at.out / 'other.json').write_text('')
        self.refuses('unknown', mod.verify_freeze, self.at)

    def test_another_number_of_pairs_refuses(self):
        path = self.at.ood04 / 'fast_scores.npz'
        with np.load(path) as t:
            table = {k: t[k] for k in t.files}
        whole = table['deberta_nli_bidir_min'].copy()
        inside, outside = self.band[0], next(k for k in self.outside if k not in self.band)
        for k, value in ((inside, 20.0), (outside, CUT)):
            table['deberta_nli_bidir_min'] = whole.copy()
            table['deberta_nli_bidir_min'][k] = value
            np.savez(path, **table)
            self.pin()
            self.refuses('band', mod.freeze, self.at)
        for k in (inside, outside):
            table['deberta_nli_bidir_min'] = np.where(np.arange(828) == k, np.nan, whole)
            np.savez(path, **table)
            self.pin()
            self.refuses('no finite score', mod.freeze, self.at)

    def test_step_1_reads_no_class_and_no_stored_judgment(self):
        """The same freeze with every class and label of the manifest turned into nonsense, and only named files opened."""
        mod.freeze(self.at)
        plain = json.loads(self.at.record.read_text())

        def blind(manifest):
            for it in manifest['items']:
                it['true_class'], it['label'] = 'unread', 'unread'
        self.change('ood04', 'pairs_manifest.json', blind)
        for name in ('verify_qwen4_35b.jsonl', 'results.json'):
            (self.at.ood04 / name).write_text('unread')
        with mock.patch.object(ood06, '_load_public_rows', side_effect=AssertionError('classes were read')):
            OPENED.clear()
            WATCH[0] = True
            try:
                mod.freeze(self.at)
                mod.verify_freeze(self.at)
                mod.ready(self.at, merged=lambda record: True)
            finally:
                WATCH[0] = False
        frozen = json.loads(self.at.record.read_text())
        self.assertEqual({k for k in plain if plain[k] != frozen[k]}, {'upstream_sha256', 'freeze_sha256'})
        inside = {Path(p).name for p in OPENED if p.startswith(os.path.realpath(self.at.ood04))}
        self.assertEqual(inside, {'fast_scores.npz', 'pairs_manifest.json', 'generated_qwen4_35b.jsonl',
                                  'generated_qwen38_27b.jsonl'})

    def test_the_design_says_what_can_be_seen(self):
        mod.freeze(self.at)
        design = json.loads(self.at.record.read_text())['design']
        self.assertEqual(design['band_pairs_by_document'], {'1': 11, '2': 7, '3': 10})
        self.assertEqual(design['topical_pairs_turned_wrong_that_read_harms'], 8)
        need = {int(w): r for w, r in design['right_turns_needed'].items()}
        # three documents with a gain are missing from 4.4 % of the draws, four from 1.5 %
        self.assertEqual(sorted(need), [0, 2, 4, 8])
        self.assertGreaterEqual(need[0], 4)
        self.assertEqual(sorted(need.values()), [need[w] for w in (0, 2, 4, 8)])
        for wrong, right in need.items():
            self.assertGreaterEqual(self.seen(right, wrong), 0.72)
            self.assertLessEqual(self.seen(right - 1, wrong), 0.88)

    def seen(self, right, wrong, tries=300):
        """Share of random placements with the lower end above 0, with other random numbers and plain percentiles."""
        rng = np.random.default_rng(5)
        place = [d for d, n in enumerate(BAND_DOCS) for _ in range(n)]
        draws = ood06._doc_bootstrap_counts(40, 2000, 606100)
        hits = 0
        for _ in range(tries):
            net = np.zeros(40, dtype=int)
            for i, k in enumerate(rng.permutation(55)[:right + wrong]):
                net[place[k]] += 1 if i < right else -1
            hits += percentile((draws @ net).tolist(), 2.5) > 0
        return hits / tries


REAL_HASHES = mod.code_hashes


# --- only public text ----------------------------------------------------------------------------------------------

class PublicTests(World):
    def nothing_leaves(self, words):
        """Refused with no prompt built, by the freeze and, with the freeze's check switched off, by the reading itself."""
        with mock.patch.object(recap, 'render_recap_prompt', side_effect=AssertionError('a prompt was built')), \
                mock.patch.object(mod.recap, 'render_recap_prompt', side_effect=AssertionError('a prompt was built')):
            self.refuses(words, mod.freeze, self.at)
            with mock.patch.object(mod, 'start', lambda *a, **k: '0' * 64):
                self.refuses(words, self.read)
        self.assertEqual(self.gateway.asked, [])
        self.assertFalse(self.journal().exists() and self.journal().read_bytes())

    def test_a_planted_private_pair_never_reaches_a_prompt(self):
        topical = next(it['item_id'] for it in self.data['items'].values() if it['true_class'] == 'topical_overlap')
        planted = next(it['item_id'] for it in self.data['items'].values() if it['true_class'] == 'planted_repetition')
        whole = (self.at.ood04 / 'pairs_manifest.json').read_text()
        for item, changed in ((topical, {'first_text': 'A private sentence.'}), (topical, {'second_text': 'A private one.'}),
                              (planted, {'first_text': 'A private sentence.'}), (topical, {'first_section': 'elsewhere'}),
                              (planted, {'second_section': 'elsewhere'}), (topical, {'doc': 'private-report'}),
                              (topical, {'first_text': ''}), (planted, {'first_text': None})):
            def plant(manifest):
                next(it for it in manifest['items'] if it['item_id'] == item).update(changed)
            self.change('ood04', 'pairs_manifest.json', plant)
            with self.subTest(**changed):
                self.nothing_leaves('not public')
            (self.at.ood04 / 'pairs_manifest.json').write_text(whole)

    def test_a_pair_of_a_document_outside_the_public_manifest_refuses(self):
        def plant(manifest):
            manifest['documents'][3]['doc_id'] = 'another'
        self.change('public', 'manifest.json', plant)
        self.nothing_leaves('not public')

    def test_the_public_manifest_is_checked_by_ood04s_own_guard(self):
        self.change('public', 'manifest.json', lambda m: m['documents'][3].update(license='all rights reserved'))
        self.nothing_leaves('license')

    def test_a_paraphrase_that_was_not_accepted_refuses(self):
        path = self.at.ood04 / 'generated_qwen4_35b.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        for change in ({'valid': False}, {'status': 'error'}, {'paraphrase': ''}, {'model_arm': 'other'}):
            jsonl(path, [{**rows[0], **change}, *rows[1:]])
            self.pin()
            with self.subTest(**change):
                self.nothing_leaves('not public')


# --- the reading ---------------------------------------------------------------------------------------------------

def spelled_out(row, kinds=('body', 'body')):
    """The product's prompt, written from its code as it stands at the freeze."""
    return ('Decide whether the second passage is unintentional repetition of the first passage across sections, or an '
            'intentional recap (such as summarizing, synthesizing, or explicitly calling back an earlier point).\n\n'
            f"Level: sentence\nCosine similarity: {row['cosine']:.4f}\n\n"
            f"First passage (section type: {kinds[0]}):\n{row['first']}\n\n"
            f"Second passage (section type: {kinds[1]}):\n{row['second']}\n\n"
            'Respond with strict JSON only, using this exact schema:\n{"verdict": "repetition" | "intentional_recap", '
            '"confidence": <number between 0.0 and 1.0>, "rationale": "<brief reason>"}')


class ReadTests(World):
    def setUp(self):
        super().setUp()
        mod.freeze(self.at)

    def test_the_band_first_then_again_then_the_rest(self):
        got = self.read()
        rest = [k for k in self.outside if k not in self.band]
        self.assertEqual(self.gateway.asked, [*self.band, *self.band, *rest])
        self.assertEqual((got['requests_sent'], got['asked'], got['of']), (775, 775, 775))
        self.assertEqual([r['pass'] for r in self.lines()], ['first'] * 55 + ['again'] * 55 + ['first'] * 665)

    def test_the_request_is_the_products_own(self):
        self.read()
        for row, (url, body, timeout, headers) in zip(self.gateway.asked, self.gateway.sent):
            self.assertEqual(body, {'model': GEMMA, 'messages': [{'role': 'user', 'content': spelled_out(self.rows[row])}],
                                    'stream': False, 'seed': 0, 'temperature': 0.0, 'top_p': 1.0, 'max_tokens': 256})
        self.assertEqual((url, timeout), ('http://127.0.0.1:9/v1/chat/completions', 600.0))
        self.assertNotIn('Authorization', headers)  # the key goes to the gateway only

    def test_the_gateway_gets_its_key_and_no_other_host_is_asked(self):
        with mock.patch.dict(os.environ, {'LLAMASWAP_URL': 'http://192.168.0.94:9292'}):
            self.says = {self.band[0]: urllib.error.URLError('down')}
            self.refuses('no reply', self.read)
            self.assertEqual(self.gateway.sent[0][3]['Authorization'], 'Bearer dead')
            self.assertNotIn('dead', self.journal().read_text())
        for url in ('http://192.168.0.95:9292', 'https://example.com', 'http://192.168.0.94:80'):
            with mock.patch.dict(os.environ, {'LLAMASWAP_URL': url}):
                self.refuses('refused', self.read)

    def test_qwen_reads_no_pair_it_wrote(self):
        self.assertEqual(self.read(QWEN)['of'], len(self.gateway.asked))
        own = [k for k in self.outside if self.rows[k]['key'].endswith('::qwen38_27b')]
        band = [k for k in self.band if k not in own]
        self.assertEqual(len(own), 240)
        self.assertEqual(self.gateway.asked, [*band, *band, *(k for k in self.outside if k not in {*own, *self.band})])
        self.assertEqual({b['model'] for _, b, _, _ in self.gateway.sent}, {QWEN})

    def test_each_malformed_reply_is_final_and_counts_as_no_answer(self):
        good = {'verdict': REPEATS, 'confidence': 0.5, 'rationale': 'x'}
        wrong = ['', 'repetition', '[]', '{"verdict": "repetition"', reply('no_issue'), reply(REPEATS, 1.5),
                 reply(REPEATS, True), reply(REPEATS, '0.5'), reply(REPEATS, 0.5, ' '),
                 *(json.dumps({k: v for k, v in good.items() if k != gone}) for gone in good),
                 '<think>x</think>' + reply(REPEATS), 'Here it is: ' + reply(REPEATS), None, 5,
                 b'not json', b'{}', b'{"choices": []}', b'\xff\xfe', b'x' * (4 * 1024 * 1024 + 1)]
        self.says = dict(zip(self.outside, wrong))
        self.read()
        self.assertEqual(len(self.gateway.asked), 775)  # nothing is asked again because of its answer
        first = {r['key']: r for r in self.lines() if r['pass'] == 'first'}
        for k, content in zip(self.outside, wrong):
            with self.subTest(content=str(content)[:60]):
                self.assertIsNone(mod.verdict(first[self.rows[k]['key']]['content']))
        fenced = f'```json\n{reply(RECAP)}\n```'
        self.assertEqual((mod.verdict(reply(REPEATS)), mod.verdict(fenced)), (REPEATS, RECAP))

    def test_no_reply_is_asked_three_times_and_then_stops_without_a_line(self):
        k = self.band[4]
        for error in (urllib.error.URLError('down'), TimeoutError('slow'), ConnectionResetError(),
                      urllib.error.HTTPError('u', 502, 'bad', {}, None), mod.http.client.IncompleteRead(b'')):
            self.journal().unlink(missing_ok=True)
            self.gateway.asked.clear()
            self.says = {k: error}
            with self.subTest(error=repr(error)):
                self.refuses('no reply', self.read)
                self.assertEqual(self.gateway.asked, [*self.band[:4], k, k, k])
                self.assertEqual(len(self.lines()), 4)
        self.says = {k: lambda n: urllib.error.URLError('down') if n < 6 else reply(REPEATS)}
        got = self.read()  # two more refusals, then a reply
        self.assertEqual((got['asked'], got['requests_sent']), (775, 771 + 2))
        self.assertEqual(self.lines()[4]['attempts'], 3)

    def test_an_interrupted_run_goes_on_where_it_stopped(self):
        self.read()
        whole = self.journal().read_bytes()
        lines = whole.splitlines(keepends=True)
        strip = lambda data: [{k: v for k, v in json.loads(x).items() if k != 'seconds'} for x in data.splitlines()]
        for cut in (b''.join(lines[:100]) + lines[100][:25], b''.join(lines[:100]) + lines[100][:-1], b''):
            self.journal().write_bytes(cut)
            self.gateway.asked.clear()
            self.read()
            self.assertEqual(len(self.gateway.asked), 675 if cut else 775)
            self.assertEqual(strip(self.journal().read_bytes()), strip(whole))
        self.assertEqual(self.read()['requests_sent'], 0)

    def test_a_journal_that_was_changed_refuses(self):
        self.read()
        rows = self.lines()

        def swap(r):
            r[5], r[6] = r[6], r[5]
        for change in (swap, lambda r: r.pop(5), lambda r: r.append(r[5]), lambda r: r[5].update(freeze_sha256='0'),
                       lambda r: r[5].update(model=QWEN), lambda r: r[5].update(prompt_sha256='0'),
                       lambda r: r[5].update(content=5), lambda r: r[5].pop('content'), lambda r: r[5].update({'pass': 'again'}),
                       lambda r: r[5].update(seconds=None), lambda r: r[5].update(seconds=math.inf)):
            changed = copy.deepcopy(rows)
            change(changed)
            jsonl(self.journal(), changed)
            with self.subTest():
                self.refuses('answers_gemma.jsonl', self.read)
                self.refuses('answers_gemma.jsonl', self.score)
        for line in ('{"key": ', '[]', '{}'):
            self.journal().write_text(line + '\n')
            with self.subTest(line=line):
                self.refuses('answers_gemma.jsonl', self.read)

    def test_refusals_before_any_request(self):
        self.refuses('origin/main', self.read, merged=lambda record: False)
        for model in ('gemma-26b', 'c0.gemma-26b', 'c2.qwen3.8-27b-hq', 'c2.gemma-26b-gguf', ''):
            self.refuses('model', self.read, model)
        with mock.patch.dict(os.environ, {'GQ_MODEL': QWEN}):
            self.refuses('GQ_MODEL', mod.read, GEMMA, self.at, merged=lambda record: True)
        with mock.patch.dict(os.environ):
            del os.environ['GQ_LEASE_ID']
            os.environ.pop('GQ_LEASE', None)
            self.refuses('lease', self.read)
        with open(self.at.ood04 / 'pairs_manifest.json', 'a') as f:
            f.write(' ')
        self.refuses('refused', self.read)
        self.assertEqual(self.gateway.asked, [])

    def test_two_runs_at_once_refuse(self):
        inner = []

        def again(time):
            if not inner:
                inner.append(1)
                self.refuses('another run', self.read)
            return reply(REPEATS)
        self.says = {self.band[0]: again}
        self.assertEqual(self.read()['asked'], 775)
        self.assertEqual(inner, [1])

    def test_a_broken_refusal_still_reaches_nobody(self):
        """The real opener, the live gateway's address, every refusal switched off: each request dies at the socket."""
        live = f'http://{slow.ALLOWED_REMOTE_HOST}:{slow.ALLOWED_GATEWAY_PORT}'
        REACHED.clear()
        digest = sha(self.at.out / 'freeze.json')
        with mock.patch.dict(os.environ, {'LLAMASWAP_URL': live}), \
                mock.patch.object(urllib.request, 'build_opener', REAL_OPENER), \
                mock.patch.object(mod, 'start', lambda *a, **k: digest), \
                mock.patch.object(mod.network_guard, 'check_url', lambda *a, **k: None):
            self.refuses('no reply', self.read)
        self.assertEqual(len(REACHED), 3)
        self.assertEqual(self.gateway.asked, [])
        self.assertEqual(self.journal().read_bytes(), b'')


# --- the one repair ------------------------------------------------------------------------------------------------

class RepairTests(World):
    def setUp(self):
        super().setUp()
        mod.freeze(self.at)

    def unstable(self, n, last=2):
        """The first ``n`` band pairs change their verdict from the first to the second time asked, up to ``last``."""
        other = {REPEATS: RECAP, RECAP: REPEATS}
        return {k: (lambda t, v=self.right[k]: reply(other[v] if t % 2 == 0 and t <= last else v)) for k in self.band[:n]}

    def test_a_valid_reading_is_not_repaired(self):
        for n in (0, 5):  # 50 of 55 keep their verdict
            self.says = self.unstable(n)
            self.journal().unlink(missing_ok=True)
            self.gateway.asked.clear()
            self.read()
            self.refuses('valid', self.repair)
            self.assertFalse(self.journal('gemma_repair').exists())
        self.assertIn(self.score()['reading'], (HARMS, EARNS, NO_GAIN))

    def test_an_invalid_reading_is_read_once_more_into_a_new_file_and_only_that_counts(self):
        for says in (self.unstable(6),                                                   # 49 of 55 keep it
                     {k: (lambda t, v=self.right[k]: 'no' if t <= 2 else reply(v)) for k in self.band[:3]},  # 52 answered
                     {k: (lambda t, v=self.right[k]: 'no' if t == 2 else reply(v)) for k in self.band[:3]}):  # 52 twice
            for name in ('gemma', 'gemma_repair'):
                self.journal(name).unlink(missing_ok=True)
            (self.at.out / 'results.json').unlink(missing_ok=True)
            self.gateway.asked.clear()
            self.says = says
            self.read()
            old = self.journal().read_bytes()
            due = self.score()
            self.assertEqual(due['status'], 'repair needed')
            self.assertEqual(set(due), {'status', 'band'})
            self.assertEqual(set(due['band']), {'band', 'answered', 'twice', 'kept'})
            self.assertFalse((self.at.out / 'results.json').exists())
            self.assertEqual(self.repair()['requests_sent'], 775)
            self.assertEqual(self.journal().read_bytes(), old)
            result = self.score()
            self.assertEqual(result['reading'], EARNS)  # in the new reading every band pair is right
            self.assertEqual(result['band']['kept'], 55)
            self.assertEqual(result['repaired'], True)
            self.refuses('second', self.repair)

    def test_the_answers_of_the_repair_make_the_arm(self):
        self.says = {k: (lambda t, v=self.right[k]: reply({REPEATS: RECAP, RECAP: REPEATS}[v] if t == 1 else v))
                     for k in self.band[:6]}
        self.read()
        self.assertEqual(self.score()['band']['kept'], 49)
        self.repair()
        turned = self.score()['turned']['all']
        self.assertEqual([(x['right'], x['wrong']) for x in turned.values()], [(10, 0), (4, 0)])

    def test_the_shares_count_pairs_answered_both_times_and_the_same(self):
        said = {'a': (REPEATS, REPEATS), 'b': (REPEATS, RECAP), 'c': (REPEATS, None), 'd': (None, RECAP), 'e': (None, None),
                'f': (RECAP, RECAP), 'elsewhere': (REPEATS, REPEATS)}
        rows = [{'pass': which, 'key': k, 'content': v and reply(v)}
                for i, which in enumerate(('first', 'again')) for k, v in ((k, x[i]) for k, x in said.items())]
        self.assertEqual(mod.shares(rows, set('abcdef')), {'band': 6, 'answered': 4, 'twice': 3, 'kept': 2})

    def test_still_invalid_after_the_repair_is_not_measured_and_shows_only_the_shares(self):
        self.says = self.unstable(6, last=99)
        self.read()
        self.repair()
        result = self.score()
        self.assertEqual(result['reading'], UNMEASURED)
        self.assertEqual(set(result), {'row', 'gate', 'freeze_sha256', 'provisional', 'llm_built', 'not_a_gate_pass',
                                       'reading', 'repaired', 'band', 'band_before_the_repair'})
        self.refuses('second', self.repair)
        self.refuses('already', self.score)

    def test_an_interrupted_repair_goes_on_and_blocks_the_score(self):
        self.says = self.unstable(6)
        self.read()
        self.says[self.band[9]] = lambda t: urllib.error.URLError('down') if t > 2 else reply(REPEATS)
        self.refuses('no reply', self.repair)
        self.refuses('9 of 775', self.score)
        del self.says[self.band[9]]
        self.repair()
        self.assertEqual(len(self.lines('gemma_repair')), 775)
        self.assertEqual(self.score()['repaired'], True)

    def test_refusals(self):
        self.refuses('of 775', self.repair)
        self.says = self.unstable(6)
        self.read()
        self.refuses('decides nothing', self.repair, QWEN)
        self.refuses('origin/main', self.repair, merged=lambda record: False)
        self.journal().write_bytes(b''.join(self.journal().read_bytes().splitlines(keepends=True)[:774]))
        self.refuses('774 of 775', self.repair)
        self.refuses('774 of 775', self.score)

    def test_a_repair_of_a_valid_reading_does_not_count(self):
        self.read()
        shutil.copy(self.journal(), self.journal('gemma_repair'))
        self.refuses('valid', self.score)


# --- the score -----------------------------------------------------------------------------------------------------

def percentile(values, q):
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo = math.floor(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)


def reference(rows, stratum, docs):
    """From D-164 with plain loops and exact fractions. ``rows``: (document, is it a paraphrase, flagged by F, by B)."""
    out = {}
    for scope in ('all', 'stem_arxiv', 'gutenberg_prose'):
        inside = [d for d in docs if scope in ('all', stratum[d])]
        of = {d: [r for r in rows if r[0] == d] for d in inside}

        def figures(chosen):
            its = [r for d in chosen for r in of[d]]
            got = {}
            for arm, i in (('F', 2), ('B', 3)):
                recall = Fraction(sum(r[i] for r in its if r[1]), sum(r[1] for r in its))
                alone = Fraction(sum(not r[i] for r in its if not r[1]), sum(not r[1] for r in its))
                got[arm] = {'recall': recall, 'topical_specificity': alone, 'balanced_accuracy': (recall + alone) / 2}
            got['difference'] = {'balanced_accuracy': got['B']['balanced_accuracy'] - got['F']['balanced_accuracy']}
            return got
        point = figures(inside)
        drawn = [figures([inside[k] for k in row])
                 for row in np.random.default_rng(606100).integers(0, len(inside), size=(2000, len(inside)))]
        out[scope] = {arm: {m: (float(p), *(float(percentile([d[arm][m] for d in drawn], q)) for q in (2.5, 97.5)))
                            for m, p in its.items()} for arm, its in point.items()}
    return out


def ruling(figures):
    (_, low, high), b, f = (figures['all']['difference']['balanced_accuracy'],
                            figures['all']['B']['topical_specificity'][0], figures['all']['F']['topical_specificity'][0])
    if high < 0 or b < 0.8 or f - b > 0.03:
        return HARMS
    return EARNS if low > 0 else NO_GAIN


class ScoreTests(World):
    def against_the_reference(self, says, want):
        """A whole pass, from the freeze to the score, against the reference; ``says``: row -> verdict or None."""
        result = self.all_of_it({k: 'no answer' if v is None else reply(v) for k, v in says.items()})
        verdicts = {**self.right, **says}
        arms = {k: (self.fast[k], verdicts[k] if k in self.band and verdicts[k] else self.fast[k]) for k in self.outside}
        rows = [(self.rows[k]['doc'], self.rows[k]['letter'] == 'A', *(v == REPEATS for v in arms[k])) for k in self.outside]
        ref = reference(rows, self.data['stratum'], self.data['docs'])
        for scope, its in ref.items():
            for arm, cells in its.items():
                for name, values in cells.items():
                    cell = result['figures'][scope][arm][name]
                    for key, value in zip(('point', 'ci_lo', 'ci_hi'), values):
                        self.assertAlmostEqual(cell[key], value, delta=1e-12, msg=f'{scope} {arm} {name} {key}')
        self.assertEqual(result['reading'], ruling(ref))
        self.assertEqual(result['reading'], want)
        self.assertEqual(result, json.loads((self.at.out / 'results.json').read_text()))
        return result, ref

    def rows_of(self, letter, flagged):
        return [k for k in self.band if self.rows[k]['letter'] == letter and (self.fast[k] == REPEATS) == flagged]

    def test_earns_its_place_when_the_model_is_right(self):
        result, ref = self.against_the_reference({}, EARNS)
        self.assertEqual(result['turned']['all'], {
            'planted_repetition': {'band': 30, 'right': 10, 'wrong': 0}, 'topical_overlap': {'band': 25, 'right': 4, 'wrong': 0}})
        self.assertAlmostEqual(result['figures']['all']['difference']['balanced_accuracy']['point'], 10 / 960 + 4 / 480)

    def test_no_gain_when_the_model_agrees_with_the_score(self):
        result, _ = self.against_the_reference({k: self.fast[k] for k in self.band}, NO_GAIN)
        cell = result['figures']['all']['difference']['balanced_accuracy']
        self.assertEqual((cell['point'], cell['ci_lo'], cell['ci_hi']), (0, 0, 0))

    def test_no_gain_when_the_turns_weigh_the_same(self):
        says = {k: self.fast[k] for k in self.band}
        for k in self.rows_of('A', False)[:6]:
            says[k] = REPEATS
        for k in self.rows_of('C', False)[:3]:
            says[k] = REPEATS
        result, _ = self.against_the_reference(says, NO_GAIN)
        self.assertEqual(result['figures']['all']['difference']['balanced_accuracy']['point'], 0)
        self.assertEqual(result['turned']['all']['topical_overlap'], {'band': 25, 'right': 0, 'wrong': 3})

    def test_harms_when_everything_is_called_a_repetition(self):
        result, _ = self.against_the_reference({k: REPEATS for k in self.band}, HARMS)
        self.assertEqual(result['figures']['all']['B']['topical_specificity']['numerator'], 233 - 21)

    def test_harms_by_the_interval_alone(self):
        says = {k: self.fast[k] for k in self.band}
        says |= {k: RECAP for k in self.rows_of('A', True)}
        result, ref = self.against_the_reference(says, HARMS)
        self.assertEqual(result['figures']['all']['B']['topical_specificity']['numerator'], 233)
        self.assertLess(ref['all']['difference']['balanced_accuracy'][2], 0)

    def test_two_wrong_turns_lower_the_point_and_are_no_harm_yet(self):
        says = {k: self.fast[k] for k in self.band}
        result, ref = self.against_the_reference(says | {k: RECAP for k in self.rows_of('A', True)[:2]}, NO_GAIN)
        point, _, high = ref['all']['difference']['balanced_accuracy']
        self.assertLess(point, 0)
        self.assertEqual(high, 0)

    def test_the_end_is_read_over_all_documents_and_not_over_arxiv_alone(self):
        books = {k for k in self.band if self.data['stratum'][self.rows[k]['doc']] == 'gutenberg_prose'}
        wrong = {k: {REPEATS: RECAP, RECAP: REPEATS}[self.right[k]] for k in books if self.fast[k] == self.right[k]}
        right = [k for k in self.band if k not in books and self.fast[k] != self.right[k]]
        says = {k: self.fast[k] for k in self.band} | wrong | {k: self.right[k] for k in right}
        says |= {k: self.fast[k] for k in self.rows_of('C', False) if k in books}  # so that the topical bar is met
        _, ref = self.against_the_reference(says, NO_GAIN)
        self.assertEqual(ruling({**ref, 'all': ref['stem_arxiv']}), EARNS)

    def test_an_answer_taken_where_the_band_is_not_refuses(self):
        mod.freeze(self.at)
        self.read()
        real = mod.classified
        for changed in (lambda *a: (real(*a)[0], 'llm'), lambda *a: (real(*a)[0], 'fast_scorer')):
            with mock.patch.object(mod, 'classified', changed):
                self.refuses('outside the band', self.score)
        self.assertFalse((self.at.out / 'results.json').exists())

    def test_an_unanswered_band_pair_keeps_the_answer_of_the_score(self):
        two = [self.rows_of('A', False)[0], self.rows_of('C', True)[0]]
        result, _ = self.against_the_reference(dict.fromkeys(two), EARNS)
        self.assertEqual(result['band'], {'band': 55, 'answered': 53, 'twice': 53, 'kept': 53})
        self.assertEqual(result['turned']['all']['planted_repetition']['right'], 9)
        self.assertEqual(result['turned']['all']['topical_overlap']['right'], 3)

    def test_the_first_reading_is_the_answer_and_the_second_only_its_check(self):
        says = {k: (lambda t, v=self.right[k]: reply(v if t == 1 else {REPEATS: RECAP, RECAP: REPEATS}[v]))
                for k in self.rows_of('A', False)[:5]}
        result = self.all_of_it(says)
        self.assertEqual(result['band']['kept'], 50)
        self.assertEqual(result['turned']['all']['planted_repetition']['right'], 10)
        self.assertEqual(result['verdicts']['gemma']['planted_repetition'][REPEATS], 480)

    def test_a_verdict_outside_the_band_changes_no_arm(self):
        far = [k for k in self.outside if k not in self.band]
        wrong = {k: {REPEATS: RECAP, RECAP: REPEATS}[self.right[k]] for k in far}
        result, _ = self.against_the_reference(wrong, EARNS)
        self.assertEqual(result['verdicts']['gemma']['planted_repetition'],
                         {'pairs': 480, REPEATS: 30, RECAP: 450, 'unanswered': 0})
        self.assertEqual(result['verdicts']['gemma']['topical_overlap'],
                         {'pairs': 240, REPEATS: 215, RECAP: 25, 'unanswered': 0})

    def test_both_arms_go_through_the_products_own_path(self):
        calls, real = [], recap.classify_pair_two_layer

        def path(*args, **kw):
            got = real(*args, **kw)
            calls.append((kw['client'] is not None, got.source))
            return got
        with mock.patch.object(mod.recap, 'classify_pair_two_layer', path):
            self.all_of_it()
        self.assertEqual(calls.count((False, 'fast_scorer')), 720)
        self.assertEqual((calls.count((True, 'fast_scorer')), calls.count((True, 'llm'))), (665, 55))

    def test_one_set_of_draws_for_both_arms_over_all_documents(self):
        seen, real = [], ood06._doc_bootstrap_counts
        mod.freeze(self.at)
        self.read()
        with mock.patch.object(ood06, '_doc_bootstrap_counts', lambda *a: seen.append(a) or real(*a)):
            self.score()
        seen = [a for a in seen if a[0] != 40] + list(dict.fromkeys(a for a in seen if a[0] == 40))
        self.assertEqual(sorted(seen), [(10, 2000, 606100), (30, 2000, 606100), (40, 2000, 606100)])

    def test_the_second_reader_decides_nothing(self):
        alone = self.all_of_it()
        self.assertEqual(alone['verdicts']['qwen'], None)
        self.assertEqual(alone['side_by_side'], None)
        (self.at.out / 'results.json').unlink()
        own = [k for k in self.outside if self.rows[k]['key'].endswith('::qwen38_27b')]
        topical = [k for k in self.outside if self.rows[k]['letter'] == 'C']
        self.says = {k: reply(REPEATS) for k in topical} | {topical[0]: 'no'}
        self.read(QWEN)
        both = self.score()
        changed = {k for k in both if both[k] != alone[k]}
        self.assertEqual(changed, {'verdicts', 'side_by_side', 'requests'})
        self.assertEqual(both['verdicts']['gemma'], alone['verdicts']['gemma'])
        self.assertEqual(both['verdicts']['qwen']['planted_repetition']['pairs'], 480 - len(own))
        self.assertEqual(both['side_by_side'], {
            'planted_repetition': {'pairs': 240, 'same': 240, 'gemma_repetition': 240, 'qwen_repetition': 240},
            'topical_overlap': {'pairs': 239, 'same': 0, 'gemma_repetition': 0, 'qwen_repetition': 239}})

    def test_an_unfinished_second_reader_is_left_out(self):
        mod.freeze(self.at)
        self.read()
        self.read(QWEN)
        self.journal('qwen').write_bytes(b''.join(self.journal('qwen').read_bytes().splitlines(keepends=True)[:100]))
        result = self.score()
        self.assertEqual((result['verdicts']['qwen'], result['side_by_side'], result['reading']), (None, None, EARNS))

    def test_the_seconds_and_the_cut_replies_are_counted(self):
        clock = iter(range(10 ** 6))

        def cut(time):
            return json.dumps({'model': 'another', 'choices': [{'message': {'content': reply(REPEATS)},
                                                               'finish_reason': 'length'}]}).encode()
        with mock.patch.object(mod.time, 'monotonic', lambda: next(clock)):
            result = self.all_of_it({self.rows_of('A', True)[0]: cut})
        mine = result['requests']['gemma']
        self.assertEqual((mine['answers'], mine['cut_at_the_token_budget']), (775, 2))
        self.assertEqual(mine['seconds']['50'], 1.0)
        self.assertEqual(mine['models_named_in_the_replies'], ['another', GEMMA])

    def test_the_stored_answers_of_the_fast_score_must_be_the_known_ones(self):
        mod.freeze(self.at)
        self.read()
        with mock.patch.object(mod, 'KNOWN', {'planted_repetition': (460, 480), 'topical_overlap': (233, 240)}):
            self.refuses('OOD-06', self.score)

    def test_refusals(self):
        mod.freeze(self.at)
        self.refuses('0 of 775', self.score)
        self.read()
        self.refuses('origin/main', mod.score, self.at, merged=lambda record: False)
        with mock.patch.object(mod, 'NUMPY', '0.0'):
            self.refuses('numpy', self.score)
        self.score()
        self.refuses('already', self.score)
        self.refuses('already', self.read)
        self.refuses('already', self.repair)


# --- pins, commands, the real folder -------------------------------------------------------------------------------

class WholeTests(World):
    def test_every_repository_file_that_runs_is_pinned(self):
        used, functions = set(), set()
        watch, tool = sys.monitoring, 4

        def started(code, offset):
            used.add(code.co_filename)
            functions.add(code.co_qualname)
            return watch.DISABLE
        watch.use_tool_id(tool, 'files that run')
        watch.register_callback(tool, watch.events.PY_START, started)
        watch.restart_events()
        watch.set_events(tool, watch.events.PY_START)
        try:
            mod._design.cache_clear()
            self.says = RepairTests.unstable(self, 6)
            mod.freeze(self.at)
            mod.ready(self.at)
            self.read()
            self.read(QWEN)
            self.repair()
            self.score()
            mod.step2_commands()
        finally:
            watch.set_events(tool, 0)
            watch.free_tool_id(tool)
        ran = {f for f in repository_files(used) if not f.startswith('tests/')}
        self.assertLessEqual({'classify_pair_two_layer', 'render_recap_prompt', 'parse_recap_response', 'LLMClient.complete',
                              '_doc_bootstrap_counts', '_assert_public_ood_inputs', 'check_url', 'guard_sockets',
                              'merged_on_main', 'SamplingParams.to_dict'}, functions)
        self.assertEqual(ran, set(mod.CODE_FILES))

    def test_no_stage_but_the_reading_connects(self):
        def calls(*args, **kw):
            socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        mod.freeze(self.at)
        self.read()
        REACHED.clear()
        with mock.patch.object(ood06, '_doc_bootstrap_counts', calls), self.assertRaises(PermissionError):
            self.score()
        self.assertEqual(REACHED, [])  # the module's own guard refused before the block of this file

    def test_ready_sends_nothing_and_names_what_is_missing(self):
        self.refuses('freeze.json', mod.ready, self.at)
        mod.freeze(self.at)
        good = {'freeze_verifies': True, 'record_on_origin_main': True, 'gateway_and_key_found': True, 'not_scored_yet': True}
        self.assertEqual(mod.ready(self.at, merged=lambda record: True), good)
        self.assertEqual(mod.ready(self.at, merged=lambda record: False), {**good, 'record_on_origin_main': False})
        with mock.patch.dict(os.environ, {'LLAMASWAP_URL': 'http://192.168.0.94:9292'}):
            del os.environ['LLAMASWAP_API_KEY'], os.environ['LOCAL_LLM_API_KEY']
            self.assertEqual(mod.ready(self.at, merged=lambda record: True), {**good, 'gateway_and_key_found': False})
        (self.at.out / 'results.json').write_text('{}')
        self.assertEqual(mod.ready(self.at, merged=lambda record: True), {**good, 'not_scored_yet': False})
        self.assertEqual(self.gateway.asked, [])

    def test_the_command_line(self):
        where = [x for f in mod.Paths._fields for x in (f'--{f}', str(getattr(self.at, f)))]
        shown = io.StringIO()
        self.says = RepairTests.unstable(self, 6)
        with contextlib.redirect_stdout(shown):
            self.assertEqual(mod.main(['freeze', *where]), 0)
            self.assertEqual(mod.main(['verify-freeze', *where]), 0)
            self.assertEqual(mod.main(['ready', *where]), 1)
        for command in (['read', '--model', GEMMA], ['repair', '--model', GEMMA], ['score']):
            self.refuses('origin/main', mod.main, [*command, *where])
        with contextlib.redirect_stdout(shown), mock.patch.object(mod.ood07, 'merged_on_main', lambda record: True):
            self.assertEqual(mod.main(['ready', *where]), 0)
            self.assertEqual(mod.main(['read', '--model', GEMMA, *where]), 0)
            self.assertEqual(mod.main(['score', *where]), 1)  # a repair is due
            self.assertEqual(mod.main(['repair', '--model', GEMMA, *where]), 0)
            self.assertEqual(mod.main(['score', *where]), 0)
            self.assertEqual(mod.main(['verify-freeze', '--allow-step2-outputs', *where]), 0)
        self.refuses('step 2', mod.main, ['verify-freeze', *where])
        self.assertIn(EARNS, shown.getvalue())
        for r in self.rows[:40]:
            for private in (r['first'], r['second'], r['key'], r['key'].split('::')[0]):
                self.assertNotIn(private, shown.getvalue())

    def test_the_commands_of_step_2(self):
        commands = mod.step2_commands()
        self.assertEqual(list(commands), ['ready', 'verify-freeze', 'read gemma', 'read qwen', 'unload qwen', 'score',
                                          'repair gemma', 'score after the repair', 'unload gemma'])
        claim = re.compile(r'^(?:cpu:\d+|llm=c[02]\.[a-z0-9.-]+)$')
        claims = {}
        for name, command in commands.items():
            self.assertEqual(subprocess.run(['bash', '-n', '-c', command]).returncode, 0, name)
            words = shlex.split(command)
            if name != 'ready':
                claims[name] = [words[i + 1] for i, w in enumerate(words[:words.index('--')]) if w == '-c']
                self.assertRegex(words[words.index('-n') + 1], '^embed-write OOD-08')
                for c in claims[name]:
                    self.assertRegex(c, claim)
            if not name.startswith('unload'):
                cap = next((c[4:] for c in claims.get(name, ()) if c.startswith('cpu:')), '1')
                for var in ('OPENBLAS', 'OMP', 'MKL'):
                    self.assertIn(f'{var}_NUM_THREADS={cap} ', command)
                self.assertIn('/work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band', command)
        self.assertEqual(claims['read gemma'], ['llm=c2.gemma-26b'])
        self.assertEqual(claims['repair gemma'], ['llm=c2.gemma-26b'])
        self.assertEqual(claims['read qwen'], ['llm=c0.qwen3.8-27b-hq'])
        for name in ('read gemma', 'read qwen', 'repair gemma'):
            self.assertIn('--model "$GQ_MODEL"', commands[name])
        contract = D089_UNLOAD_BEFORE_D196  # the contract this closed row froze (D-196 changed the live one)
        for who, model in mod.READERS.items():
            self.assertEqual(commands[f'unload {who}'],
                             contract.replace('<row/lane>', 'embed-write OOD-08').replace('<model id>', model))

    def test_the_page_holds_every_command(self):
        text = (REPO / 'docs/discovery/ood08-uncertain-band-r313.md').read_text()
        self.assertRegex(text.splitlines()[0], 'Step 1 freeze')
        for name, command in mod.step2_commands().items():
            self.assertIn(command, text, name)

    def test_the_run_record_is_the_freeze_of_this_code(self):
        frozen = json.loads(mod.PRODUCTION.record.read_text())
        # OOD-08 is finished; OOD-09 changed redundancy_recap defaults and GE-05 (R313/A791)
        # accepted delta.content=None in LLMClient.stream. The record keeps the hashes it was frozen with.
        self.assertEqual(frozen['code_sha256'], {
            **mod.code_hashes(),
            'analysis/redundancy_recap.py':
                '940ade0136feebfb3aca2d7aefc23cb8a7eddbe5627fae7fec1281c907a95d08',
            'generation/llm_client.py':
                'f02f181c9e0a5fb347470abcb2a44c69c0137df6121a0552f28cdfb6ba19a145',
        })
        self.assertEqual(frozen['rule'], json.loads(json.dumps(mod.rule_spec())))
        self.assertEqual(frozen['upstream_sha256'], REAL_PINS)
        self.assertEqual(mod.PRODUCTION.out, Path('/work/embed-write/output/public-ood/ood08-r313'))
        self.assertAlmostEqual(frozen['mapping']['slope'], 0.82157, delta=1e-5)
        self.assertEqual((round(frozen['mapping']['band_from'], 2), round(frozen['mapping']['band_to'], 2)), (4.23, 6.9))


if __name__ == '__main__':
    unittest.main()
