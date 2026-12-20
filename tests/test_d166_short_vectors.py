"""MV-137 (R313/A643): fewer dimensions on our own roles, on invented sentences and vectors only.

No socket connects, and the gateway's address and key are dead, so no test and no deliberate fault can reach a reader.
"""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import d112_g03_embedding_discovery as g03
from experiments import d132_definition_round as d132
from experiments import d159_relabel as rl
from experiments import public_encoders as pe
from experiments import public_roles as pr
from experiments import public_roles_fit as fit
from experiments import public_transforms as pt
from experiments import d166_short_vectors as sv
from tests.test_public_checkers import repository_files

REPO = Path(__file__).resolve().parents[1]
NAMES = ['other', 'propose_or_recommend', 'state_limitation_or_caveat', 'compare_or_contrast', 'define_or_classify',
         'describe_method_or_procedure', 'report_finding_or_observation', 'explain_mechanism_or_cause',
         'provide_background_or_context']
KEEPS, LOSES, UNDECIDED = 'keeps the role', 'loses the role', 'not decided'
UNCONVERGED = 'not decided: the fit did not converge'
MERGED = dict(merged=lambda record: True)
DIMS, KEPT, ARMS = 12, {'D256': 7, 'D128': 2}, ('C', 'D256', 'D128')  # the invented vectors have 12 dimensions
ENVIRONMENT = {'numpy': '2.5.5', 'threads': ['4', '4', '4']}
SEED = 137001
KEPT_SEED = 3
WORD = 'zebrafinch'  # stands in every invented sentence


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def read_lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]


def cell(a, b):
    """The label rule of the row, written out."""
    return {'A': a, 'B': b, 'soft': None if a is None or b is None else {a: 1.0} if a == b else {a: 0.5, b: 0.5}}


def invent(docs=10, seed=3, turned=True):
    """Ten documents in five folds, in an order that mixes the folds. A section holds sentences that are in no table. Where
    the vectors are ``turned``, every column of C holds some of the role, so the penalty of the fit alone favours C."""
    r = np.random.default_rng(seed)
    basis, place = np.linalg.qr(r.normal(size=(DIMS, DIMS)))[0], r.normal(size=(len(NAMES), DIMS))
    place[:, 7:] = 0  # the last five directions hold little and nothing about the role
    width = np.r_[np.full(7, 1.5), np.full(5, 0.15)] * np.linspace(1.3, 0.8, DIMS)
    basis = basis if turned else np.eye(DIMS)
    table, sections, vectors = [], [], []
    for d in range(docs):
        doc, own = f'invented-{d}', r.normal(size=DIMS)
        for s in range(2):
            n = int(r.integers(11, 24))
            texts = [f'{WORD} {doc} {s} {i} ' + 'so ' * int(r.integers(1, 30)) for i in range(n)]
            cut = n // 3
            sections.append({'doc': doc, 'section': f's{s}', 'paragraphs': [{'frame': texts[:cut]}, {'frame': texts[cut:]}]})
            for i in range(s, n):  # the first sentence of the second section is context alone
                role = int(r.integers(0, 9))
                a, b = NAMES[role], NAMES[role]
                u = r.random()
                if u > 0.75:
                    b = NAMES[(role + 1 + int(r.integers(0, 8))) % 9]
                if u > 0.97:
                    b = None
                table.append({'doc': doc, 'section': f's{s}', 'sentence': i, 'fold': (d * 2) % 5, 'role': cell(a, b),
                              'marks': {'hedged': {'A': 'yes', 'B': 'yes', 'soft': 1.0}}, 'use': 'main'})
                vectors.append((own + (place[role] * 1.3 + r.normal(size=DIMS) * 0.6) * width) @ basis)
    return table, sections, np.array(vectors, np.float32)


class World(unittest.TestCase):
    """The folders of MV-92, MV-84, MV-134, MV-40 and MV-33 in small, tied to each other as the real ones are."""

    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        root = Path(held.name)
        self.at = sv.At(out=root / 'moves/mv137-r313', record=root / 'd166_short_vectors.json', moves=root / 'moves',
                        mv92_record=root / 'd112_g03_embedding_discovery.json', labels_record=root / 'mv134-results.md')
        self.target = self.at.out / 'results.json'
        self.table, self.sections, self.vectors = self.invent()
        self.build()
        agreed = sum(r['role']['A'] == r['role']['B'] is not None for r in self.table)
        for where, name, value in ((sv, 'DIMS', DIMS), (sv, 'KEPT', KEPT), (sv, 'SENTENCES', len(self.table)),
                                   (sv, 'DOCUMENTS', 10), (sv, 'AGREED', agreed), (pt, 'environment', lambda: ENVIRONMENT),
                                   (rl, '_main_bytes', lambda p: Path(p).read_bytes() if Path(p).is_file() else None)):
            self.use(patch.object(where, name, value))

        def blocked(*args, **kw):
            raise AssertionError('a test tried to open a connection')
        self.use(patch.object(socket.socket, 'connect', blocked))
        self.use(patch.dict(os.environ, {'LLM_BASE_URL': 'http://127.0.0.1:9', 'LLAMASWAP_URL': 'http://127.0.0.1:9',
                                         'LLM_API_KEY': 'dead', 'LLAMASWAP_API_KEY': 'dead'}))

    invent = staticmethod(invent)

    def use(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def path(self, name):
        return self.at.moves / name

    def build(self, old=None):
        """Write every file and tie it to the next."""
        write_rows(self.path('mv84-r313/table_compat.jsonl'), old or [{**r, 'role': cell('other', None)} for r in self.table])
        write_rows(self.path('mv84-r313/sections_compat.jsonl'), self.sections)
        write_rows(self.path('mv134-r313/table-discovery.jsonl'), self.table)
        for folder in ('mv92-r313', 'mv40-r313', 'mv33-r313'):
            self.path(folder).mkdir(exist_ok=True)
        self.path('mv40-r313/freeze.json').write_text(json.dumps(
            {'test': {'order': [{'section': [f'locked-{k}', 's']} for k in range(29)]}}))
        self.path('mv33-r313/freeze.json').write_text(json.dumps({'sections': [{'key': ['old-0', 's']}]}))
        np.savez(self.path('mv92-r313/vectors.npz'), bge_m3_indep=self.vectors, minilm_indep=self.vectors[:, :3])
        self.tie()

    def tie(self, **wrong):
        """The chain of MV-92: its record pins its freeze, which pins table and code; its timings pin freeze and vectors."""
        mv84 = {n: sha(self.path(f'mv84-r313/{n}')) for n in ('table_compat.jsonl', 'sections_compat.jsonl')}
        freeze = self.path('mv92-r313/freeze.json')
        freeze.write_text(json.dumps({'row': 'MV-92', 'upstream_sha256': {'mv84': {**mv84, **wrong.get('mv84', {})}},
                                      'code_sha256': {**g03._code_hashes(), **wrong.get('code', {})}}))
        self.path('mv92-r313/timings.json').write_text(json.dumps({
            'freeze_sha256': wrong.get('freeze', sha(freeze)),
            'vectors_npz_sha256': wrong.get('vectors', sha(self.path('mv92-r313/vectors.npz')))}))
        self.at.mv92_record.write_text(json.dumps({'freeze_sha256': wrong.get('record', sha(freeze))}))
        table = wrong.get('table', sha(self.path('mv134-r313/table-discovery.jsonl')))
        self.at.labels_record.write_text(f'# record\n\n```text\n{"0" * 64}  results.json\n{table}  table-discovery.jsonl\n```\n')

    def refuses(self, words, call, *args, **kw):
        with self.assertRaises(SystemExit) as caught:
            call(*args, **kw)
        self.assertTrue(str(caught.exception).startswith('refused'), caught.exception)
        self.assertIn(words, str(caught.exception))

    def evaluated(self):
        sv.freeze(self.at)
        return sv.evaluate(self.at, **MERGED)

    def once_more(self):
        self.at.out.mkdir(exist_ok=True)
        return sv._evaluate(self.at, 'x', self.target)


# --- the row's constants ------------------------------------------------------------------------------------------

class PinTests(unittest.TestCase):
    def test_the_rows_population_arms_and_bars(self):
        self.assertEqual((sv.SENTENCES, sv.DOCUMENTS, sv.FOLDS, sv.DIMS, sv.AGREED), (6037, 24, 5, 1024, 4165))
        self.assertEqual((sv.KEPT, sv.ARRAY, sv.BASE), ({'D256': 256, 'D128': 128}, 'bge_m3_indep', 'C'))
        self.assertEqual((pt.LARGEST_LOSS, pe.K, pe.DRAWS, pe.L2, fit.TOL, fit.MAX_ITER), (0.03, 5, 2000, 0.01, 1e-5, 20_000))
        self.assertEqual((sv.SEED, list(d132.NAMES), sv.ENVIRONMENT), (SEED, NAMES, ENVIRONMENT))

    def test_the_defaults_are_the_production_paths(self):
        self.assertEqual(sv.PRODUCTION.out, d132.MOVES / 'mv137-r313')
        self.assertEqual(sv.PRODUCTION.moves, d132.MOVES)
        for path, name in ((sv.PRODUCTION.record, 'experiments/preregistration/d166_short_vectors.json'),
                           (sv.PRODUCTION.mv92_record, 'experiments/preregistration/d112_g03_embedding_discovery.json'),
                           (sv.PRODUCTION.labels_record, 'docs/discovery/mv134-relabel-results-r313.md')):
            self.assertEqual(path, REPO / name)

    def test_the_bytes_of_an_index(self):
        self.assertEqual(sv.index_bytes(6037), {
            'C': {'vector': 4096, 'vectors': 6037 * 4096, 'axes': 0},
            'D256': {'vector': 1024, 'vectors': 6037 * 1024, 'axes': 4096 * 257},
            'D128': {'vector': 512, 'vectors': 6037 * 512, 'axes': 4096 * 129}})

    def test_importing_loads_no_model_library(self):
        code = "import sys, experiments.d166_short_vectors; print('torch' in sys.modules, 'onnxruntime' in sys.modules)"
        got = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.split(), ['False', 'False'])


# --- the axes and the readings ------------------------------------------------------------------------------------

class AxesTests(unittest.TestCase):
    def setUp(self):
        p = patch.object(sv, 'KEPT', {'D256': 4, 'D128': 2})
        p.start()
        self.addCleanup(p.stop)

    def test_the_first_components_hold_the_most_variance(self):
        r = np.random.default_rng(1)
        X = r.normal(size=(200, 6)) * 0.6 ** np.arange(6) @ r.normal(size=(6, 6)) + 4
        mean, M, shares = sv.axes(X)
        _, s, V = np.linalg.svd(X - X.mean(0), full_matrices=False)
        np.testing.assert_allclose(mean, X.mean(0), atol=1e-12)
        for arm, k in (('D256', 4), ('D128', 2)):
            np.testing.assert_allclose(np.abs((X - mean) @ M[arm]), np.abs((X - X.mean(0)) @ V[:k].T), atol=1e-9)
            self.assertAlmostEqual(shares[arm], (s[:k] ** 2).sum() / (s ** 2).sum(), places=12)

    def test_equal_variances_at_a_cut_refuse_and_elsewhere_do_not(self):
        for values, fine in (([6.0, 5, 4, 3, 2, 1], True), ([6.0, 6, 4, 3, 2, 2], True), ([6.0, 5, 5, 3, 2, 1], False),
                             ([6.0, 5, 4, 3, 3, 1], False), ([6.0, 5, 4, 3, 3 - 5e-12, 1], False), ([0.0] * 6, False)):
            with self.subTest(values=values), patch.object(pt, 'principal', lambda X: (
                    np.zeros(6), np.array(values), np.eye(6))):
                if fine:
                    sv.axes(np.zeros((9, 6)))
                else:
                    with self.assertRaises(SystemExit) as caught:
                        sv.axes(np.zeros((9, 6)))
                    self.assertIn('equal variance', str(caught.exception))


class ReadingTests(unittest.TestCase):
    """Every reading with its order, through the function that ``evaluate`` calls."""

    def both(self, diff, low, high, converged=True):
        one = {'difference': diff, 'interval': [low, high]}
        return sv.read({'task1': dict(one), 'task2': dict(one)}, converged)

    def test_every_bar(self):
        above, under = math.nextafter(-0.03, 1), math.nextafter(-0.03, -1)
        for diff, low, high, want in (
                (0.0, above, 0.02, KEEPS), (0.0, -0.03, 0.02, UNDECIDED), (0.0, under, 0.02, UNDECIDED),
                (-0.02, -0.029, -0.01, KEEPS), (0.2, 0.1, 0.3, KEEPS), (-0.03, -0.05, -1e-9, LOSES),
                (-0.03, -0.05, 0.0, UNDECIDED), (above, -0.05, -0.01, UNDECIDED), (under, -0.05, -0.01, LOSES),
                (-0.4, -0.9, 0.1, UNDECIDED), (-0.031, -0.029, -0.01, KEEPS)):  # the last: both hold, the order decides
            with self.subTest(diff=diff, low=low, high=high):
                self.assertEqual(self.both(diff, low, high), (want, want))

    def test_a_fit_that_did_not_converge_comes_first_and_for_task_1_only(self):
        for diff, low, high, want in ((0.0, -0.01, 0.01, KEEPS), (-0.4, -0.5, -0.3, LOSES), (0, -0.1, 0.1, UNDECIDED)):
            self.assertEqual(self.both(diff, low, high, converged=False), (UNCONVERGED, want))

    def test_what_is_no_number_refuses(self):
        for bad in (math.nan, math.inf, None, True):
            for its in ((bad, 0.1, 0.2), (0.1, bad, 0.2), (0.1, 0.1, bad)):
                with self.subTest(its=its), self.assertRaises(SystemExit):
                    self.both(*its)

    def test_what_follows(self):
        yes, half, no, stopped = (KEEPS, KEEPS), (KEEPS, UNDECIDED), (LOSES, LOSES), (UNCONVERGED, KEEPS)
        for a, b, want in ((yes, yes, 'D128'), (yes, no, 'D256'), (no, yes, 'D128'), (yes, half, 'D256'),
                           (half, half[::-1], None), (no, no, None), (stopped, stopped, None), (yes, stopped, 'D256')):
            with self.subTest(a=a, b=b):
                name, text = sv.leads_to({'D256': a, 'D128': b})
                self.assertEqual(name, want)
                self.assertEqual(text, sv.CONSEQUENCES[want is None])
        self.assertIn('candidate size for the exemplar index (EX-01) and is named with G-03.5', sv.CONSEQUENCES[0])
        self.assertIn("BM-08's candidate is dropped for our own text and the index keeps 1,024", sv.CONSEQUENCES[1])
        with self.assertRaises(SystemExit):
            sv.leads_to({'D256': ('good', KEEPS), 'D128': yes})


# --- the input ----------------------------------------------------------------------------------------------------

class InputTests(World):
    def everywhere(self, words):
        self.refuses(words, sv.freeze, self.at)
        self.assertFalse(self.at.record.exists())

    def test_every_link_between_the_vectors_and_the_sentences(self):
        zero = '0' * 64
        for wrong, words in (({'vectors': zero}, 'vectors.npz'), ({'freeze': zero}, "MV-92's freeze"),
                             ({'record': zero}, "MV-92's freeze"), ({'mv84': {'table_compat.jsonl': zero}}, 'table_compat'),
                             ({'mv84': {'sections_compat.jsonl': zero}}, 'sections_compat'),
                             ({'code': {'d112_g03_embedding_discovery.py': zero}}, 'code'),
                             ({'table': zero}, 'table-discovery.jsonl')):
            with self.subTest(wrong=wrong):
                self.tie(**wrong)
                self.everywhere(words)
        self.tie()
        sv.freeze(self.at)

    def test_the_label_table_must_hold_the_sentences_in_their_order(self):
        for change in (lambda t: t[1:] + t[:1], lambda t: t[:-1], lambda t: [{**t[0], 'fold': 4}, *t[1:]],
                       lambda t: [{**t[0], 'sentence': 99}, *t[1:]]):
            write_rows(self.path('mv134-r313/table-discovery.jsonl'), change(self.table))
            self.tie()
            self.everywhere('order')

    def test_a_document_in_two_folds_refuses(self):
        self.table[0] = {**self.table[0], 'fold': 3}
        self.build()
        self.everywhere('two folds')

    def test_a_sentence_twice_refuses(self):
        self.table[1] = {**self.table[1], 'sentence': self.table[0]['sentence']}
        self.build()
        self.everywhere('twice')

    def test_another_number_of_documents_or_folds_refuses(self):
        with patch.object(sv, 'DOCUMENTS', 9):
            self.everywhere('documents')
        with patch.object(sv, 'FOLDS', 6):
            self.everywhere('folds')

    def test_the_shape_is_checked_from_the_header(self):
        for V in (self.vectors[:-1], self.vectors[:, :-1], self.vectors.astype(np.float64), np.asfortranarray(self.vectors)):
            np.savez(self.path('mv92-r313/vectors.npz'), bge_m3_indep=V)
            self.tie()
            self.everywhere('bge_m3_indep')
        np.savez(self.path('mv92-r313/vectors.npz'), other=self.vectors)
        self.tie()
        self.everywhere('bge_m3_indep')
        np.savez(self.path('mv92-r313/vectors.npz'), bge_m3_indep=self.vectors[:-1])
        self.tie()
        with patch.object(sv, 'SENTENCES', len(self.table) - 1):
            self.everywhere('bge_m3_indep')

    def test_test_half_and_mv33_are_refused_before_a_text_or_a_label_is_read(self):
        def touched(*args, **kw):
            raise AssertionError('a text or a label was read')
        for doc, words in (('locked-7', 'test_half'), ('old-0', 'mv33')):
            for group in (self.table, self.sections):
                for r in group:
                    r['doc'] = doc if r['doc'] in ('invented-4', 'locked-7') else r['doc']
            self.build()
            with patch.object(d132, 'load_rows', touched), patch.object(sv, 'load_rows', touched), \
                    patch.object(sv, 'load_vectors', touched):
                self.everywhere(words)
                with patch.object(d132, 'check_isolation', lambda moves, docs: {}):
                    sv.freeze(self.at)
                self.refuses(words, sv.evaluate, self.at, **MERGED)
            self.at.record.unlink()

    def test_another_number_of_locked_documents_refuses(self):
        self.path('mv40-r313/freeze.json').write_text(json.dumps({'test': {'order': [{'section': ['locked-1', 's']}]}}))
        self.everywhere('29')

    def test_the_keys_alone_leave_the_table(self):
        self.assertEqual([tuple(r) for r in sv.keys(self.path('mv134-r313/table-discovery.jsonl'))],
                         [(r['doc'], r['section'], r['sentence'], r['fold']) for r in self.table])
        parsed, real = [], json.loads
        with patch.object(json, 'loads', lambda *a, **kw: parsed.append(real(*a, **kw)) or parsed[-1]):
            sv.keys(self.path('mv134-r313/table-discovery.jsonl'))
        self.assertEqual({tuple(r) for r in parsed}, {('doc', 'section', 'sentence', 'fold')})  # no label is kept even there

    def test_the_rows_hold_place_length_and_the_agreed_role(self):
        texts = {(s['doc'], s['section']): [x for p in s['paragraphs'] for x in p['frame']] for s in self.sections}
        for got, r in zip(sv.load_rows(self.at), self.table, strict=True):
            its, i, c = texts[r['doc'], r['section']], r['sentence'], r['role']
            self.assertEqual(got, {'doc': r['doc'], 'fold': r['fold'], 'i': i, 'n': len(its), 'text': its[i],
                                   'words': len(its[i].split()),
                                   'role': NAMES.index(c['A']) if c['A'] == c['B'] else -1})

    def test_a_bad_label_place_or_count_refuses_in_evaluate(self):
        good = self.table[0]
        for change, words in (({'role': {**good['role'], 'soft': {'other': 1.0}}}, 'label rule'),
                              ({'role': {'A': 'new', 'B': 'new', 'soft': {'new': 1.0}}}, 'label rule'),
                              ({'role': None}, 'label rule'), ({'sentence': 99}, 'outside its section'),
                              ({'sentence': -1}, 'outside its section'), ({'section': 'none'}, 'section that is not there')):
            with self.subTest(change=change):
                self.table[0] = {**good, **change}
                self.build()
                self.refuses(words, self.evaluated)
                self.at.record.unlink()
        self.table[0] = good
        self.build()
        with patch.object(sv, 'AGREED', sv.AGREED + 1):
            self.refuses('agreed role', self.evaluated)
        self.assertFalse(self.target.exists())

    def test_vectors_that_are_no_numbers_refuse(self):
        self.vectors[3, 2] = np.nan
        self.build()
        self.refuses('finite', self.evaluated)


# --- freeze -------------------------------------------------------------------------------------------------------

class FreezeTests(World):
    def test_two_freezes_give_the_same_bytes_and_one_private_file(self):
        first = sv.freeze(self.at)
        held = (self.at.out / 'freeze.json').read_bytes(), self.at.record.read_bytes()
        self.assertEqual(sv.freeze(self.at), first)
        self.assertEqual(((self.at.out / 'freeze.json').read_bytes(), self.at.record.read_bytes()), held)
        self.assertEqual([p.name for p in self.at.out.iterdir()], ['freeze.json'])
        self.assertEqual(self.at.out.stat().st_mode & 0o777, 0o700)
        got = sv.verify_freeze(self.at)
        self.assertTrue(got['ok'])
        self.assertEqual(got['freeze_sha256'], sha(self.at.out / 'freeze.json'))
        record = json.loads(self.at.record.read_text())
        self.assertEqual((record['row'], record['decision'], record['status'], record['seed'], record['kept']),
                         ('MV-137', 'D-166', 'frozen', SEED, KEPT))
        self.assertEqual((record['axes_fitted_on_a_real_vector'], record['role_labels_opened'], record['gpu_runs']), (0, 0, 0))
        self.assertEqual(record['counts']['sentences'], len(self.table))
        self.assertEqual(sum(f['sentences'] for f in record['counts']['folds'].values()), len(self.table))
        self.assertNotIn('invented-', self.at.record.read_text())

    def test_step_1_opens_no_vector_no_label_and_no_text(self):
        def touched(*args, **kw):
            raise AssertionError('a vector, a label or a text was opened')
        with contextlib.ExitStack() as held:
            for where, name in ((np, 'load'), (sv, 'load_vectors'), (sv, 'load_rows'), (sv, 'axes'), (pt, 'principal'),
                                (d132, 'load_rows'), (rl, 'agreed'), (pe, 'unit'), (pr, 'centre'), (fit, 'minimise'),
                                (np.linalg, 'eigh')):
                held.enter_context(patch.object(where, name, touched))
            sv.freeze(self.at)
            sv.verify_freeze(self.at)

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        sv.freeze(self.at)
        pinned = json.loads(self.at.record.read_text())['inputs_sha256']
        self.assertEqual(set(pinned), {'mv92-r313/freeze.json', 'mv92-r313/timings.json', 'mv92-r313/vectors.npz',
                                       'mv84-r313/table_compat.jsonl', 'mv84-r313/sections_compat.jsonl',
                                       'mv134-r313/table-discovery.jsonl', 'mv40-r313/freeze.json', 'mv33-r313/freeze.json'})
        for path in (*map(self.path, pinned), self.at.out / 'freeze.json', self.at.record, self.at.mv92_record):
            held = path.read_bytes()
            for data in (held + b' ', None):
                with self.subTest(path=path.name, gone=data is None):
                    path.unlink() if data is None else path.write_bytes(data)
                    if path == self.at.mv92_record and data:
                        path.write_bytes(held.replace(b'"freeze_sha256": "', b'"freeze_sha256": "0'))
                    for call in (sv.verify_freeze, lambda at: sv.evaluate(at, **MERGED)):
                        with self.assertRaises(SystemExit):
                            call(self.at)
            path.write_bytes(held)
        sv.verify_freeze(self.at)
        self.assertFalse(self.target.exists())

    def test_every_pinned_input_is_compared_with_the_freeze_itself(self):
        """Also when the chain around a changed file is whole again."""
        sv.freeze(self.at)
        for name in ('mv40-r313/freeze.json', 'mv33-r313/freeze.json'):
            held = self.path(name).read_bytes()
            self.path(name).write_bytes(held + b'\n')
            self.refuses('inputs_sha256', sv.verify_freeze, self.at)
            self.path(name).write_bytes(held)
        self.vectors[0, 0] += 1
        self.build()
        self.refuses('inputs_sha256', sv.verify_freeze, self.at)

    def test_the_label_table_is_the_one_on_main(self):
        """Both at the freeze and at ``evaluate``; without the record on main nothing runs."""
        sv.freeze(self.at)
        other = self.at.labels_record.read_text().replace(sha(self.path('mv134-r313/table-discovery.jsonl')), 'f' * 64)
        for data, words in ((other.encode(), 'table-discovery.jsonl'), (None, 'origin/main'), (b'nothing', 'table-discovery')):
            with self.subTest(words=words), patch.object(rl, '_main_bytes', lambda p: data):
                self.refuses(words, sv.evaluate, self.at, **MERGED)
                self.refuses(words, sv.freeze, self.at)

    def test_a_changed_code_file_refuses(self):
        sv.freeze(self.at)
        real = pr.sha256
        for changed in sv.code_hashes():
            with self.subTest(file=changed), patch.object(
                    pr, 'sha256', lambda p, c=changed: '0' * 64 if str(p).endswith(c) else real(p)):
                self.refuses('code file', sv.verify_freeze, self.at)

    def test_a_changed_rule_refuses(self):
        sv.freeze(self.at)
        for where, name, value, key in (
                (sv, 'SEED', 1, 'seed'), (sv, 'KEPT', {'D128': 2}, 'kept'), (sv, 'CHOICES', {}, 'choices'),
                (sv, 'RULES', {}, 'rules'), (sv, 'ARM_RULES', {}, 'arms'), (sv, 'AGREED', 1, 'agreed'),
                (sv, 'ENVIRONMENT', {}, 'environment'), (pt, 'LARGEST_LOSS', 0.05, 'largest_loss'), (pe, 'DRAWS', 9, 'draws'),
                (pe, 'K', 3, "'k'"), (pe, 'L2', 1.0, 'fit'), (fit, 'TOL', 1.0, 'fit'), (fit, 'MAX_ITER', 1, 'fit'),
                (pt, 'TIED', 0.0, 'tied')):
            with self.subTest(name=name), patch.object(where, name, value):
                self.refuses(key, sv.verify_freeze, self.at)

    def test_the_freeze_stands_once_step_2_began(self):
        sv.freeze(self.at)
        self.target.write_text('{}')
        self.refuses('step 2', sv.freeze, self.at)
        self.refuses('step 2', sv.verify_freeze, self.at)
        self.assertTrue(sv.verify_freeze(self.at, allow_step2=True)['ok'])
        self.target.unlink()
        (self.at.out / 'stray.txt').write_text('x')
        self.refuses('unknown', sv.verify_freeze, self.at)

    def test_the_step_2_commands(self):
        sv.freeze(self.at)
        commands = json.loads(self.at.record.read_text())['step2_commands']
        self.assertEqual(list(commands), ['verify_freeze', 'evaluate'])
        for name, claim in (('verify_freeze', 'cpu:2'), ('evaluate', 'cpu:4')):
            words = shlex.split(commands[name])
            self.assertEqual([words[i + 1] for i, w in enumerate(words[:words.index('--')]) if w == '-c'], [claim])
            self.assertTrue(words[words.index('-n') + 1].startswith('embed-write MV-137'))
            for lib in ('OPENBLAS', 'OMP', 'MKL'):
                self.assertIn(f'{lib}_NUM_THREADS={claim[-1]}', words)
            self.assertIn('/work/embed-write/.venv/bin/python', words)
            at = words.index('experiments.d166_short_vectors')
            self.assertEqual(words[at + 1:], [name.replace('_', '-'), *(
                x for f in sv.At._fields for x in (f"--{f.replace('_', '-')}", str(getattr(self.at, f))))])


# --- evaluate, against a reference written from the row -----------------------------------------------------------

def length_one(v):
    size = math.sqrt(math.fsum(float(x) ** 2 for x in v))
    return np.asarray(v, float) / size if size > 1e-5 else np.zeros(len(v))


def place(rows, train, held):
    """BM-04's 45 columns from their description, with the section in the place of the abstract."""
    cuts = np.quantile([len(rows[j][0].split()) for j in train], [0.2, 0.4, 0.6, 0.8])

    def row(j):
        text, i, n = rows[j][:3]
        hot = [min(i, 9), 10 + min(n - 1 - i, 9), 20 + 5 * i // n, 25 + min(n, 15) - 1,
               40 + sum(len(text.split()) >= c for c in cuts)]
        return [float(k in hot) for k in range(45)]
    return np.array([row(j) for j in train]), np.array([row(j) for j in held])


def reference(table, sections, vectors) -> dict:
    """What ``evaluate`` has to give, fold by fold and sentence by sentence. Only BM-05's fit is shared."""
    texts = {(s['doc'], s['section']): [x for p in s['paragraphs'] for x in p['frame']] for s in sections}
    rows = [(texts[r['doc'], r['section']][r['sentence']], r['sentence'], len(texts[r['doc'], r['section']])) for r in table]
    docs = list(dict.fromkeys(r['doc'] for r in table))
    role = [NAMES.index(r['role']['A']) if r['role']['A'] == r['role']['B'] else None for r in table]
    plain = [length_one(v) for v in vectors]
    centred = []
    for v, r in zip(plain, table):
        centred.append(v - np.mean([u for u, q in zip(plain, table) if q['doc'] == r['doc']], axis=0))
    centred = np.array(centred)
    (said, alone, near), shares, twin = ({a: {} for a in ARMS} for _ in range(3)), {}, 0

    def predicted(A, B, y):
        mean, spread = A.mean(0), A.std(0) + 1e-6
        W, b, info = fit.minimise((A - mean) / spread, np.array(y), 9, 0.01)
        assert info['converged']
        return ((B - mean) / spread @ W + b).argmax(1)
    for k in range(5):
        learn = [j for j, r in enumerate(table) if r['fold'] != k]
        train = [j for j in learn if role[j] is not None]
        held = [j for j, r in enumerate(table) if r['fold'] == k and role[j] is not None]
        mean = centred[learn].mean(0)
        _, s, V = np.linalg.svd(centred[learn] - mean, full_matrices=False)
        shares[str(k)] = {a: float((s[:d] ** 2).sum() / (s ** 2).sum()) for a, d in KEPT.items()}
        where = place(rows, train, held)
        twin += sum(rows[j][0] in {rows[i][0] for i in train} for j in held)
        for a in ARMS:
            A, B = ((centred[some] if a == 'C' else (centred[some] - mean) @ V[:KEPT[a]].T) for some in (train, held))
            y = [role[j] for j in train]
            said[a] |= dict(zip(held, predicted(np.hstack([where[0], A]), np.hstack([where[1], B]), y)))
            alone[a] |= dict(zip(held, predicted(A, B, y)))
            P = [length_one(v) for v in A]
            for j, v in zip(held, B):
                q = length_one(v)
                cosines = [round(float(p @ q), 12) for p in P]
                near[a][j] = [train[i] for i in sorted(range(len(P)), key=lambda i: (-cosines[i], i))[:5]]
    read = [j for j in range(len(table)) if role[j] is not None]
    drawn = np.random.default_rng(SEED).integers(0, len(docs), (2000, len(docs)))
    times = np.array([[list(row).count(d) for d in range(len(docs))] for row in drawn])
    weight = times[:, [docs.index(table[j]['doc']) for j in read]]
    y = np.array([role[j] for j in read])

    def f1(w, roles):
        return [2 * (w @ ((roles == k) & (y == k))) / np.maximum(w @ (roles == k) + w @ (y == k), 1) for k in range(9)]
    one, arms, draws = np.ones(len(read)), {}, {}
    folds = np.array([table[j]['fold'] for j in read])
    for a in ARMS:
        roles, bare = (np.array([which[a][j] for j in read]) for which in (said, alone))
        hit = np.array([sum(role[i] == role[j] for i in near[a][j]) for j in read])
        arms[a] = {
            'task1': {'macro_f1': sum(f1(one, roles)) / 9}, 'task2': {'p_at_5': hit.mean() / 5},
            'beside': {
                'vectors_alone': {'macro_f1': sum(f1(one, bare)) / 9},
                'folds': {str(k): {'read_sentences': int((folds == k).sum()), 'p_at_5': hit[folds == k].mean() / 5,
                                   'macro_f1': sum(f1((folds == k) * 1.0, roles)) / 9} for k in range(5)},
                'roles': {NAMES[k]: {'read_sentences': int((y == k).sum()), 'f1': f1(one, roles)[k],
                                     'recall': (roles[y == k] == k).mean(), 'p_at_5': hit[y == k].mean() / 5}
                          for k in range(9)}}}
        draws[a] = sum(f1(weight, roles)) / 9, weight @ hit / (5 * weight.sum(1))
    readings, smallest = {}, None
    for a in ARMS[1:]:
        got = {}
        for n, (task, key) in enumerate((('task1', 'macro_f1'), ('task2', 'p_at_5'))):
            d, its = arms[a][task][key] - arms['C'][task][key], draws[a][n] - draws['C'][n]
            low, high = np.quantile(its, [0.025, 0.975])
            got[task] = {'difference': d, 'interval': [low, high],
                         'reading': KEEPS if low > -0.03 else LOSES if d <= -0.03 and high < 0 else UNDECIDED}
        smallest = a if {got[t]['reading'] for t in got} == {KEEPS} else smallest
        readings[f'{a} minus C'] = got
    return {'arms': arms, 'readings': readings, 'smallest_that_keeps_the_role': smallest, 'share_of_the_variance': shares,
            'read_sentences': len(read), 'read_documents': len({table[j]['doc'] for j in read}),
            'same_text_in_the_pool': twin,
            'predictions': {a: {'roles': [int(said[a][j]) for j in read], 'vectors_alone': [int(alone[a][j]) for j in read],
                                'neighbours': [near[a][j] for j in read]} for a in ARMS}}


class ReferenceTests(World):
    read_as, smallest = [UNDECIDED, KEEPS, LOSES, LOSES], None

    def agrees(self, got, want, where=''):
        if isinstance(want, dict):
            for k in want:
                self.assertIn(k, got, where)
                self.agrees(got[k], want[k], f'{where}/{k}')
        elif isinstance(want, (list, tuple)) and where.split('/')[-1] == 'interval' or isinstance(want, (float, np.floating)):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12, err_msg=where)
        else:
            self.assertEqual(got, want, where)

    def test_every_figure_interval_and_reading(self):
        shapes, real = [], fit.minimise

        def fitted(X, y, classes, l2, max_iter):
            shapes.append((X.shape[1], classes, l2, max_iter))
            return real(X, y, classes, l2, max_iter)
        with patch.object(fit, 'minimise', fitted):
            got = self.evaluated()
        want = reference(self.table, self.sections, self.vectors)
        stored = json.loads(self.target.read_text())
        self.agrees(stored, want)
        self.agrees(got, {k: v for k, v in want.items() if k != 'predictions'})
        self.assertNotIn('predictions', got)
        self.assertEqual(sorted(shapes), sorted((n + d, 9, 0.01, 20_000) for d in (12, 7, 2) for n in (0, 45) for _ in range(5)))
        self.assertTrue(all(got['arms'][a]['converged'] and len(got['arms'][a]['fits']) == 5 for a in ARMS))
        # the two invented worlds are worth something: every reading of converged fits occurs, and both ends
        readings = [got['readings'][f'{a} minus C'][t]['reading'] for a in ARMS[1:] for t in ('task1', 'task2')]
        self.assertEqual(readings, self.read_as)
        self.assertEqual((got['smallest_that_keeps_the_role'], got['leads_to']),
                         (self.smallest, sv.CONSEQUENCES[self.smallest is None]))
        self.assertEqual(got['index_bytes'], sv.index_bytes(len(self.table)))

    def test_the_readings_use_unrounded_values(self):
        low = self.evaluated()['readings']['D256 minus C']['task2']['interval'][0]
        for loss, want in ((-low, False), (math.nextafter(-low, 1), True)):
            with patch.object(pt, 'LARGEST_LOSS', loss):
                got = self.once_more()['readings']['D256 minus C']['task2']['reading']
                self.assertEqual(got == KEEPS, want)

    def test_a_sentence_whose_text_stands_in_the_pool_stays_and_is_counted(self):
        self.sections[0]['paragraphs'][0]['frame'][0] = self.sections[2]['paragraphs'][0]['frame'][0] = f'{WORD} twice'
        for j, r in enumerate(self.table):
            if r['section'] == 's0' and r['sentence'] == 0 and r['doc'] in ('invented-0', 'invented-1'):
                self.table[j] = {**r, 'role': cell('other', 'other')}
        self.build()
        with patch.object(sv, 'AGREED', sum(r['role']['A'] == r['role']['B'] for r in self.table)):
            got = self.evaluated()
        self.assertEqual(got['same_text_in_the_pool'], 2)
        self.agrees(json.loads(self.target.read_text()), reference(self.table, self.sections, self.vectors))

    def test_a_role_that_one_training_part_lacks_changes_no_rule(self):
        """The fit keeps nine labels and converges; nothing refuses."""
        for j, r in enumerate(self.table):
            if r['role']['A'] == r['role']['B'] == 'define_or_classify' and r['fold'] != 2:
                self.table[j] = {**r, 'role': cell('other', 'define_or_classify')}
        self.build()
        with patch.object(sv, 'AGREED', sum(r['role']['A'] == r['role']['B'] for r in self.table)):
            got = self.evaluated()
        self.agrees(json.loads(self.target.read_text()), reference(self.table, self.sections, self.vectors))
        self.assertEqual(got['arms']['C']['beside']['roles']['define_or_classify']['f1'], 0.0)

    def test_a_vector_without_direction_counts_as_zero_in_every_arm(self):
        """A document of one sentence centres to zero."""
        lone = {**self.table[0], 'doc': 'invented-lone', 'fold': 4, 'role': cell('other', 'other'), 'section': 's0',
                'sentence': 0}
        self.table.append(lone)
        self.sections.append({'doc': 'invented-lone', 'section': 's0', 'paragraphs': [{'frame': [f'{WORD} lone']}]})
        self.vectors = np.vstack([self.vectors, np.ones((1, DIMS), np.float32)])
        self.build()
        with patch.multiple(sv, SENTENCES=len(self.table), DOCUMENTS=11, AGREED=sv.AGREED + 1):
            got = self.evaluated()
        for a in ARMS:
            self.assertEqual(got['arms'][a]['zero_vectors'], {'pool': 4, 'read': 1})


class KeptReferenceTests(ReferenceTests):
    """The same where the largest directions are the columns themselves, so that D256 keeps the role on both tasks."""
    read_as, smallest = [KEEPS, KEEPS, LOSES, LOSES], 'D256'

    def invent(self):
        return invent(seed=KEPT_SEED, turned=False)


class FoldTests(World):
    """The axes are the point of the row."""

    def watched(self):
        """What reaches the axes, the fit and the neighbours, and what comes out, in the order of the calls."""
        seen = {'axes': [], 'out': [], 'fit': [], 'near': []}
        real_axes, real_fit, real_near = sv.axes, fit.minimise, pe.neighbours

        def axes(X):
            seen['axes'].append(X.copy())
            seen['out'].append(real_axes(X))
            return seen['out'][-1]

        def minimise(X, *rest):
            seen['fit'].append(X.copy())
            return real_fit(X, *rest)

        def neighbours(Q, P, *rest):
            seen['near'].append((Q.copy(), P.copy()))
            return real_near(Q, P, *rest)
        with patch.object(sv, 'axes', axes), patch.object(fit, 'minimise', minimise), \
                patch.object(pe, 'neighbours', neighbours):
            self.result = self.once_more()
        return seen

    def test_no_held_out_document_reaches_the_axes_the_fit_or_the_pool(self):
        before = self.watched()
        self.assertEqual([len(before[k]) for k in ('axes', 'fit', 'near')], [5, 30, 15])
        fold = np.array([r['fold'] for r in self.table])
        for k in range(5):
            self.assertEqual(len(before['axes'][k]), int((fold != k).sum()))
            held, r = self.vectors.copy(), np.random.default_rng(k)
            held[fold == k] = r.normal(size=(int((fold == k).sum()), DIMS)) * 50
            table, sections = json.loads(json.dumps([self.table, self.sections]))
            own = {r['doc'] for r in table if r['fold'] == k}
            for r in table:  # its roles and texts change too
                if r['doc'] in own and r['role']['A'] == r['role']['B']:
                    r['role'] = cell('other', 'other')
            for s in sections:
                for p in s['paragraphs'] if s['doc'] in own else ():
                    p['frame'] = [x + ' more' * 40 for x in p['frame']]
            kept = self.table, self.sections, self.vectors
            self.table, self.sections, self.vectors = table, sections, held
            self.build()
            after = self.watched()
            self.table, self.sections, self.vectors = kept
            with self.subTest(fold=k):
                np.testing.assert_array_equal(after['axes'][k], before['axes'][k])
                for n in range(6 * k, 6 * k + 6):
                    np.testing.assert_array_equal(after['fit'][n], before['fit'][n])
                for n in range(3 * k, 3 * k + 3):
                    np.testing.assert_array_equal(after['near'][n][1], before['near'][n][1])
                    self.assertFalse(np.array_equal(after['near'][n][0], before['near'][n][0]))

    def test_the_axes_take_every_training_sentence_also_without_an_agreed_role(self):
        seen, fold = self.watched(), np.array([r['fold'] for r in self.table])
        plain = np.array([length_one(v) for v in self.vectors])
        for d in {r['doc'] for r in self.table}:
            own = [j for j, r in enumerate(self.table) if r['doc'] == d]
            plain[own] -= plain[own].mean(0)
        for k in range(5):
            np.testing.assert_allclose(seen['axes'][k], plain[fold != k], rtol=0, atol=1e-12)

    def test_sentences_are_compared_only_in_the_axes_of_one_fold(self):
        """Both sides of every comparison come from the axes of their own fold: a turn of one fold's axes, different for
        each fold, changes no figure. Sentences placed in the axes of two folds would move apart."""
        first, calls, real = self.once_more(), [], sv.axes
        stored = json.loads(self.target.read_text())['predictions']

        def turned(X):
            mean, M, shares = real(X)
            calls.append(1)
            r = np.random.default_rng(len(calls))
            return mean, {a: m * r.choice([-1, 1], m.shape[1]) for a, m in M.items()}, shares
        with patch.object(sv, 'axes', turned):
            again = self.once_more()
        self.assertEqual(json.loads(self.target.read_text())['predictions'], stored)
        for a in ARMS:
            self.assertAlmostEqual(again['arms'][a]['task2']['p_at_5'], first['arms'][a]['task2']['p_at_5'], places=12)
        seen = self.watched()
        for n, (Q, P) in enumerate(seen['near']):
            k, arm = divmod(n, 3)
            mean, M, _ = seen['out'][k]
            learn, role = seen['axes'][k], [r['role'] for r in self.table if r['fold'] != k]
            mine = learn[[c['A'] == c['B'] for c in role]]
            want = pe.unit(mine if arm == 0 else (mine - mean) @ M[ARMS[arm]])[0]
            np.testing.assert_allclose(P, want, rtol=0, atol=1e-12)

    def test_the_neighbours_stand_in_other_folds_than_the_sentence(self):
        self.once_more()
        stored = json.loads(self.target.read_text())
        read = [j for j, r in enumerate(self.table) if r['role']['A'] == r['role']['B']]
        for a in ARMS:
            for j, near in zip(read, stored['predictions'][a]['neighbours'], strict=True):
                self.assertNotIn(self.table[j]['fold'], {self.table[i]['fold'] for i in near})
                self.assertLessEqual(set(near), set(read))


class EvaluateTests(World):
    def test_a_full_pass_runs_once_and_shows_no_text_and_no_document(self):
        got = self.evaluated()
        self.assertEqual((got['row'], got['seed'], got['draws'], got['environment']), ('MV-137', SEED, 2000, ENVIRONMENT))
        self.assertEqual(got['freeze_sha256'], sha(self.at.out / 'freeze.json'))
        text = self.target.read_text()
        self.assertNotIn(WORD, text)
        self.assertNotIn('invented-', text)
        self.assertEqual({p.name for p in self.at.out.iterdir()}, {'freeze.json', 'results.json'})
        self.refuses('already', sv.evaluate, self.at, **MERGED)
        self.assertEqual(self.target.read_text(), text)

    def test_the_other_rows_folders_stay_untouched(self):
        def others():
            return {str(p): p.read_bytes() for p in self.at.moves.rglob('*') if p.is_file() and
                    not p.is_relative_to(self.at.out)}
        before = others()
        self.evaluated()
        self.assertEqual(others(), before)

    def test_results_are_whole_or_absent(self):
        sv.freeze(self.at)

        def half(path, data):
            path.with_name(path.name + '.part').write_bytes(data[:9])
            raise RuntimeError('power cut')
        with patch.object(pe, '_write_bytes', half), self.assertRaises(RuntimeError):
            sv.evaluate(self.at, **MERGED)
        self.assertFalse(self.target.exists())

    def test_refuses_without_the_freeze_the_merged_record_or_the_frozen_environment(self):
        self.refuses('missing', sv.evaluate, self.at, **MERGED)
        sv.freeze(self.at)
        self.refuses('origin/main', sv.evaluate, self.at, merged=lambda record: False)
        for change in ({'numpy': '2.0.0'}, {'threads': ['4', '4', '8']}, {'threads': [None] * 3}):
            with self.subTest(change=change), patch.object(pt, 'environment', lambda: {**ENVIRONMENT, **change}):
                self.refuses('needs', sv.evaluate, self.at, **MERGED)
        self.assertFalse(self.target.exists())

    def test_one_fold_that_does_not_converge_decides_task_1_of_its_arm_only(self):
        real, order = fit.minimise, [(k, a, kind) for k in range(5) for a in ARMS for kind in ('with', 'alone')]
        for stopped in ((3, 'C', 'with'), (0, 'D256', 'with'), (4, 'D128', 'with'), (2, 'D128', 'alone')):
            calls = []

            def stops_early(X, y, classes, l2, max_iter):
                calls.append(1)
                return real(X, y, classes, l2, 1 if order[len(calls) - 1] == stopped else max_iter)
            with self.subTest(stopped=stopped), patch.object(fit, 'minimise', stops_early):
                got = self.once_more()
            undecided = set() if stopped[2] == 'alone' else set(ARMS[1:]) if stopped[1] == 'C' else {stopped[1]}
            self.assertEqual({a for a in ARMS if not got['arms'][a]['converged']},
                             set() if stopped[2] == 'alone' else {stopped[1]})
            for a in ARMS[1:]:
                one, two = (got['readings'][f'{a} minus C'][t]['reading'] for t in ('task1', 'task2'))
                self.assertEqual(one == UNCONVERGED, a in undecided)
                self.assertNotEqual(two, UNCONVERGED)
            if 'D256' in undecided:
                self.assertEqual((got['smallest_that_keeps_the_role'], got['leads_to']), (None, sv.CONSEQUENCES[1]))

    def test_the_same_draws_for_every_arm_and_both_tasks(self):
        idx = np.random.default_rng(SEED).integers(0, 10, (2000, 10))
        self.assertEqual(sv.draw_weights(10).tolist(), [np.bincount(row, minlength=10).tolist() for row in idx])
        calls = []
        with patch.object(sv, 'draw_weights', lambda n, _real=sv.draw_weights: calls.append(n) or _real(n)):
            self.once_more()
        self.assertEqual(calls, [10])

    def test_no_socket_to_another_host(self):
        sv.freeze(self.at)

        def calls(*args, **kw):
            socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        with patch.object(fit, 'minimise', calls), self.assertRaises(PermissionError):
            sv.evaluate(self.at, **MERGED)

    def test_every_repository_file_that_runs_is_pinned(self):
        sv.freeze(self.at)
        used, watch, tool = set(), sys.monitoring, 4

        def started(code, offset):
            used.add(code.co_filename)
            return watch.DISABLE
        watch.use_tool_id(tool, 'files that run')
        watch.register_callback(tool, watch.events.PY_START, started)
        watch.restart_events()
        watch.set_events(tool, watch.events.PY_START)
        try:
            sv.evaluate(self.at, **MERGED)
        finally:
            watch.set_events(tool, 0)
            watch.free_tool_id(tool)
        ran = {f for f in repository_files(used) if not f.startswith('tests/')}
        self.assertIn('experiments/d166_short_vectors.py', ran)
        self.assertEqual(ran - set(sv.code_hashes()), set())


class CommandTests(World):
    def test_the_command_line(self):
        where = [x for f in sv.At._fields for x in (f"--{f.replace('_', '-')}", str(getattr(self.at, f)))]
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            for cmd in ('freeze', 'verify-freeze'):
                self.assertEqual(sv.main([cmd, *where]), 0)
        self.assertNotIn('invented-', shown.getvalue())
        self.refuses('origin/main', sv.main, ['evaluate', *where])
        self.target.write_text('{}')
        self.refuses('step 2', sv.main, ['verify-freeze', *where])
        with contextlib.redirect_stdout(shown):
            self.assertEqual(sv.main(['verify-freeze', '--allow-step2', *where]), 0)


if __name__ == '__main__':
    unittest.main()
