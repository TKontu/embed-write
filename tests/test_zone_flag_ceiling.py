"""ZP-15: experiments/zone_flag_ceiling.py on synthetic data only.

No provider is called, no corpus text is used. Document ids deliberately do not sort in the order they are built or
drawn, so the joint resample must run over the sorted union of documents."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from experiments import zone_flag_ceiling as zfc
except ImportError:  # tests first: the module does not exist at the base
    zfc = None
from experiments import zone_flag_real as zfr


def need():
    if zfc is None:
        raise AssertionError('experiments/zone_flag_ceiling.py does not exist yet')


# flag pairs and positive-control pairs over documents that appear unsorted; 'm9' is only in the flag set and
# 'a5' only in the positive control, so the union matters
FLAG = [('q2', 1, 0), ('m9', 0, 0), ('b7', 1, 1), ('q2', 0, 1), ('m9', 1, 0)]
INST = [('q2', 1, 0), ('b7', 1, 0), ('a5', 0, 0), ('b7', 1, 1), ('a5', 1, 0)]


def by_hand(flag, inst, draws, seed):
    docs = sorted({p[0] for p in flag} | {p[0] for p in inst})
    idx = np.random.default_rng(seed).integers(0, len(docs), size=(draws, len(docs)))
    cs, rs, left = [], [], 0
    for row in idx:
        count = {d: 0 for d in docs}
        for j in row:
            count[docs[j]] += 1
        wf = sum(count[d] for d, _, _ in flag)
        wi = sum(count[d] for d, _, _ in inst)
        if wi:
            c = sum(count[d] * (x - y) for d, x, y in inst) / wi
        if wf == 0 or wi == 0 or c <= 0:
            left += 1
            if wi:
                cs.append(c)
            continue
        cs.append(c)
        d_ = sum(count[d] * (x - y) for d, x, y in flag) / wf
        rs.append(d_ / c)
    return docs, cs, rs, left


class Joint(unittest.TestCase):
    def test_r_and_interval_by_hand(self):
        need()
        got = zfc.joint(FLAG, INST, draws=300, seed=7)
        c = (1 + 1 + 0 + 0 + 1) / 5
        d = (1 + 0 + 0 - 1 + 1) / 5
        self.assertAlmostEqual(got['c'], c)
        self.assertAlmostEqual(got['d'], d)
        self.assertAlmostEqual(got['r'], d / c)
        docs, cs, rs, left = by_hand(FLAG, INST, 300, 7)
        self.assertEqual(got['documents'], len(docs))
        self.assertEqual(got['left_out'], left)
        self.assertEqual(got['kept'], 300 - left)
        lo, hi = np.quantile(rs, [0.025, 0.975])
        self.assertAlmostEqual(got['r_lo'], float(lo))
        self.assertAlmostEqual(got['r_hi'], float(hi))
        clo, chi = np.quantile(cs, [0.025, 0.975])
        self.assertAlmostEqual(got['c_lo'], float(clo))
        self.assertAlmostEqual(got['c_hi'], float(chi))

    def test_left_out_count(self):
        need()
        # every positive pair negative in one document: draws holding only 'z1' from the instrument side give c <= 0
        flag = [('z1', 1, 0), ('k3', 0, 0)]
        inst = [('z1', 0, 1), ('k3', 1, 0)]
        got = zfc.joint(flag, inst, draws=500, seed=11)
        _, _, _, left = by_hand(flag, inst, 500, 11)
        self.assertGreater(left, 0)
        self.assertEqual(got['left_out'], left)

    def test_default_seed_and_draws(self):
        need()
        self.assertEqual((zfc.SEED, zfc.MDE_SEED, zfc.DRAWS), (20261221, 20261222, 2000))
        got = zfc.joint(FLAG, INST)
        _, _, rs, left = by_hand(FLAG, INST, 2000, 20261221)
        self.assertEqual(got['left_out'], left)


def J(c_lo=0.2, r_hi=0.5, left_out=0, draws=2000):
    return {'c_lo': c_lo, 'r_hi': r_hi, 'left_out': left_out, 'draws': draws}


class Readings(unittest.TestCase):
    def test_words(self):
        need()
        self.assertEqual(zfc.READINGS, ('ceiling too low to read', 'ZP-14 rules out a flag worth a third of the ceiling',
                                        'ZP-14 cannot rule that out'))

    def test_ceiling_boundary(self):
        need()
        self.assertEqual(zfc.reading_rule(J(c_lo=0.0999999)), zfc.READINGS[0])
        self.assertEqual(zfc.reading_rule(J(c_lo=0.10)), zfc.READINGS[2])

    def test_left_out_boundary(self):
        need()
        self.assertEqual(zfc.reading_rule(J(left_out=200)), zfc.READINGS[2])  # 10 % exactly is not more than 10 %
        self.assertEqual(zfc.reading_rule(J(left_out=201)), zfc.READINGS[0])

    def test_third_boundary(self):
        need()
        self.assertEqual(zfc.reading_rule(J(r_hi=1 / 3 - 1e-6)), zfc.READINGS[1])
        self.assertEqual(zfc.reading_rule(J(r_hi=1 / 3)), zfc.READINGS[2])

    def test_order(self):
        need()
        self.assertEqual(zfc.reading_rule(J(c_lo=0.05, r_hi=0.1)), zfc.READINGS[0])
        self.assertEqual(zfc.reading_rule(J(r_hi=None)), zfc.READINGS[0])  # nothing kept: too low to read


# --- a built ZP-14 output folder --------------------------------------------------------------------------------------

def built():
    """items as judge_plan.json holds them, and the two judges' raw replies."""
    items, replies = [], {}
    docs = ['t4', 'c1', 'p8', 'a2']
    for i in range(16):
        doc, kind = docs[i % 4], zfr.KINDS[i % 3]
        flag = i % 2 == 0
        for role in (('flagged', 'control') if flag else ('moved', 'unmoved')):
            n = len(items)
            items.append({'doc': doc, 'kind': kind, 'role': role, 'pair': f'{kind}:{"f" if flag else "p"}{i}',
                          'section': [doc, 's'], 'target': 1, 'shown': [0, 1, 2], 'window': [0, 1, 2]})
            first = role in ('moved', 'flagged') and i % 3 != 2
            a = 'Earlier.' if first else ('stays' if i % 5 else 'Cannot tell')
            b = 'later' if (first or i % 7 == 0) else ('?? huh' if i == 5 else 'Stays')
            replies[n] = (a, b)
    return items, replies


def write_zp14(src, items, replies):
    src = Path(src)
    (src / 'judge').mkdir(parents=True)
    plan = {'items': items, 'info': {}}
    (src / 'judge_plan.json').write_text(json.dumps(plan))
    (src / 'freeze.json').write_text(json.dumps({'synthetic': True}))
    lines = []
    for n, (a, b) in replies.items():
        for p, rep in zip(zfr.MODELS, (a, b)):
            key = f'zj:{p}:{n:05d}'
            lines.append({'event': 'sent', 'key': key, 'provider': p, 'attempt': 1})
            lines.append({'event': 'reply', 'key': key, 'provider': p, 'attempt': 1, 'reply': rep,
                          'labels': [zfr.parse_answer(rep)]})
            lines.append({'event': 'outcome', 'key': key, 'provider': p, 'attempts': 1, 'section': [n],
                          'labels': [zfr.parse_answer(rep)], 'task': 'judge', 'chunk': [0, 1]})
    (src / 'judge' / 'first.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in lines))
    answers = {n: tuple(zfr.parse_answer(r) for r in replies[n]) for n in range(len(items))}
    pooled = zfr.figures(items, answers)
    per = {k: dict(zfr.figures(items, answers, (k,)), indicative=True) for k in zfr.KINDS}
    for k in per:
        per[k]['reading'] = zfr.reading_rule(per[k]['instrument'], per[k]['flag'])
    res = {'row': 'ZP-14', 'reading': zfr.reading_rule(pooled['instrument'], pooled['flag']), 'pooled': pooled,
           'per_kind': per}
    (src / 'results.json').write_text(json.dumps(res))
    return res


def hashes(src):
    return {n: zfr.sha256(Path(src) / n) for n in ('results.json', 'freeze.json', 'judge_plan.json')}


class Read(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name) / 'zp14'
        self.out = Path(self.tmp.name) / 'zp15'
        self.items, self.replies = built()
        write_zp14(self.src, self.items, self.replies)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_once_then_refuses(self):
        need()
        res = zfc.read(self.src, self.out, expected=hashes(self.src))
        self.assertIn(res['reading'], zfc.READINGS)
        self.assertEqual(res['inputs_sha256']['judge/first.jsonl'], zfr.sha256(self.src / 'judge' / 'first.jsonl'))
        self.assertTrue((self.out / 'results.json').exists())
        with self.assertRaises(SystemExit) as e:
            zfc.read(self.src, self.out, expected=hashes(self.src))
        self.assertIn('refused', str(e.exception))

    def test_reparsed_answers(self):
        need()
        got = zfc.answers_from_log(self.src / 'judge' / 'first.jsonl', self.items)
        self.assertEqual(got[0], (zfr.parse_answer(self.replies[0][0]), zfr.parse_answer(self.replies[0][1])))
        self.assertEqual(len(got), len(self.items))

    def test_hash_mismatch_stops(self):
        need()
        exp = hashes(self.src)
        exp['freeze.json'] = '0' * 64
        with self.assertRaises(SystemExit) as e:
            zfc.read(self.src, self.out, expected=exp)
        self.assertIn('stopped', str(e.exception))
        self.assertFalse((self.out / 'results.json').exists())

    def test_recomputation_mismatch_stops(self):
        need()
        res = json.loads((self.src / 'results.json').read_text())
        res['pooled']['flag']['hi'] += 1e-6
        (self.src / 'results.json').write_text(json.dumps(res))
        with self.assertRaises(SystemExit) as e:
            zfc.read(self.src, self.out, expected=hashes(self.src))
        self.assertIn('stopped', str(e.exception))
        self.assertFalse((self.out / 'results.json').exists())

    def test_figures_match_pairs(self):
        need()
        res = zfc.read(self.src, self.out, expected=hashes(self.src))
        answers = {n: tuple(zfr.parse_answer(r) for r in self.replies[n]) for n in range(len(self.items))}
        flag, inst = zfc.pairs_of(self.items, answers, zfr.KINDS)
        j = zfc.joint(flag, inst)
        self.assertAlmostEqual(res['pooled']['r'], j['r'])
        self.assertAlmostEqual(res['pooled']['r_hi'], j['r_hi'])
        self.assertEqual(res['reading'], zfc.reading_rule(j))
        for k in zfr.KINDS:
            self.assertTrue(res['per_kind'][k]['indicative'])
            self.assertIn(res['per_kind'][k]['reading'], zfc.READINGS)
        self.assertIn('mde', res['beside'])
        self.assertIn('each_judge', res['beside'])
        self.assertIn('either_judge', res['beside'])


if __name__ == '__main__':
    unittest.main()
