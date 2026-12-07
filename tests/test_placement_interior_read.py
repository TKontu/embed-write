"""PL-12 careful read inside paragraphs: synthetic data, fixed seeds and stub readers only; no provider call."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import placement_band_read as bd
from experiments import placement_beyond_read as br
from experiments import placement_interior_read as ir
from experiments import placement_read as pr
from experiments import placement_reread as rr

CAND, CTRL = br.GROUPS


class Stub:
    def __init__(self, answers):
        self.answers, self.prompts = answers, []
        self.model_id, self.last_failure_meta, self.last_reply_meta = 'stub', None, None

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.prompts.append(prompt)
        if isinstance(self.answers, list):
            return self.answers.pop(0)
        return self.answers


def nat(sid, doc, q, misfit=0.0, silent=True, show=True, cand=False, interior=True, dist=1):
    return {'sid': sid, 'doc': doc, 'q': q, 'misfit': misfit, 'silent': silent, 'show': show, 'cand': cand,
            'pinned': False, 'interior': interior, 'stratum': ir.stratum(dist)}


def item(name, group, doc, own_first=True, **kw):
    it = {'item': name, 'group': group, 'score': 'N', 'sentence_id': f'x.md:{name}', 'doc': doc, 'q': 1,
          'other_key': [0, 2], 'own_key': [0, 1], 'value': 0.1, 'own_first': own_first, 'sentence': 'alpha',
          'own': 'beta', 'other': 'gamma', 'marked': 'beta [...] beta', 'first': False, 'size': 4, 'wm': -0.5,
          'tfidf': -0.1, 'elig': True, 'rule2': True, 'stratum': '1', 'source': 'band'}
    it.update(kw)
    return it


def items_of(n, docs, prefix='p', **kw):
    out, k = [], 0
    for g in br.GROUPS:
        for j in range(n):
            out.append(item(f'{prefix}{k:03d}', g, j % docs, own_first=bool(j % 2), **kw))
            k += 1
    return out


def letter(it, meaning):
    if meaning == 'cannot tell':
        return meaning
    return 'A' if (meaning == 'own') == it['own_first'] else 'B'


class PinTests(unittest.TestCase):
    def test_pl11_hash_stops(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ir.PL11_PINS:
                (d / name).write_text(name)
            pins = {name: ir.ec.sha256(d / name) for name in ir.PL11_PINS}
            bd.check_pl10(d, pins)
            for name in ir.PL11_PINS:
                with self.assertRaises(SystemExit):
                    bd.check_pl10(d, dict(pins, **{name: '0' * 64}))

    def test_pinned_constants(self):
        self.assertEqual(ir.PL11_PINS, {
            'items.jsonl': '986659256cae098ba5afdad86170a3d8e629e1889c7c935ac86f4d7d1fa62220',
            'development.jsonl': 'c99c1df520060e8f8d3021e7c535eb8cff7c6338f13f00fd28c746b1765c7262',
            'labels.jsonl': 'b0d362b6eff931e7eddbd1c28554f52c1036ff223372ca82a9e8a9f346ff5eb2',
            'results.json': 'c0cbb6340ff7f9a59ed6b34509195a8da336aa833574e1f8b9037bd408ad7da3'})
        self.assertEqual(bd.PL10_PINS['items.jsonl'],
                         '8a2345df52ff60cd5966b030decbe4c848cff06353244a32fd4c7de220bb01e1')
        self.assertEqual((ir.DRAW_SEED, ir.BOOT_SEED, ir.EXCLUDED), (20261216, 20261209, 236))
        self.assertEqual(rr.PROMPT_SHA256, br.PL08_PROMPT_SHA256)

    def test_prepare_stops_on_any_pin(self):
        """The pin chain runs before any corpus work: a wrong PL-11 file stops it."""
        def only_pl11(path, sha):
            if 'pl11-r313' in str(path):
                rr.pinned(path, sha)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'moves' / 'pl12-r313'
            (out.parent / 'pl11-r313').mkdir(parents=True)
            for name in ir.PL11_PINS:
                (out.parent / 'pl11-r313' / name).write_text('changed')
            with mock.patch.object(br, 'pinned', side_effect=only_pl11), mock.patch.object(br, 'check_pl08'), \
                    mock.patch.object(br, 'corpus_pass') as cp:
                with self.assertRaisesRegex(SystemExit, 'items.jsonl differs from the pinned'):
                    ir._prepare(Path(d), out)
            cp.assert_not_called()


class InteriorTests(unittest.TestCase):
    PARAS = [(None, None, None, 'First one here. Middle one here. Last one here.'),
             (None, None, None, 'Alone sentence.')]

    def test_edges_opens_and_closes(self):
        p = self.PARAS
        self.assertEqual(ir.edges('First one here.', p[0][3], p), (True, False))
        self.assertEqual(ir.edges('Middle one here.', p[0][3], p), (False, False))
        self.assertEqual(ir.edges('Last one here.', p[0][3], p), (False, True))
        self.assertEqual(ir.edges('Alone sentence.', p[1][3], p), (True, True))

    def test_closes_ignores_trailing_whitespace(self):
        p = [(None, None, None, 'Open here. Close here.   \n')]
        self.assertEqual(ir.edges('Close here.', p[0][3], p), (False, True))

    def test_interior_rule(self):
        self.assertTrue(ir.is_interior(False, False))
        self.assertFalse(ir.is_interior(True, False))
        self.assertFalse(ir.is_interior(False, True))
        self.assertFalse(ir.is_interior(True, True))

    def test_stratum(self):
        self.assertEqual(ir.stratum(1), '1')
        self.assertEqual(ir.stratum(2), 'more')
        self.assertEqual(ir.stratum(7), 'more')


class PoolTests(unittest.TestCase):
    def natives(self):
        out = [nat(f'n{j:03d}', j % 10, j % 7, misfit=j / 100, dist=1 + j % 2) for j in range(100)]
        out += [nat('c000', 0, 0, misfit=0.99, cand=True),                 # PL-03 word-silent: a candidate
                nat('e000', 1, 1, misfit=0.98, interior=False),            # edge: never
                nat('e001', 2, 1, misfit=0.01, interior=False),            # edge control: never
                nat('w000', 3, 1, misfit=0.97, silent=False)]              # not word-silent
        return out

    def test_pools_interior_and_sources(self):
        nats = self.natives()
        t95 = ir.mark_candidates(nats)
        self.assertEqual(t95, float(np.quantile([x['misfit'] for x in nats if x['silent']], 0.95)))
        cand, ctrl, med = ir.pools(nats)
        ids = {x['sid'] for x in cand}
        self.assertIn('c000', ids)
        self.assertNotIn('e000', ids)
        self.assertNotIn('w000', ids)
        self.assertTrue(all(x['misfit'] >= t95 and x['interior'] for x in cand))
        self.assertTrue(all(x['misfit'] < med and x['interior'] and not x['cand'] for x in ctrl))
        self.assertNotIn('e001', {x['sid'] for x in ctrl})
        self.assertEqual({x['source'] for x in cand}, {'pl03', 'band'})

    def test_pools_exclude_prior_items(self):
        nats = self.natives()
        ir.mark_candidates(nats)
        cand, ctrl, _ = ir.pools(nats)
        drop = {cand[0]['sid'], ctrl[0]['sid'], 'e000', 'n099'}
        dev = [x for x in nats if x['show']]
        c2, k2, d2, n = ir.exclude(cand, ctrl, dev, drop, expect=len(drop))
        for pool in (c2, k2, d2):
            self.assertFalse({x['sid'] for x in pool} & drop)
        self.assertEqual(n, 4)
        with self.assertRaisesRegex(SystemExit, r'\b4\b.*236'):
            ir.exclude(cand, ctrl, dev, drop)


class DrawTests(unittest.TestCase):
    def pools(self, n_cand=40, short=None):
        cand = [nat(f'a{j:03d}', j % 20, j, misfit=0.5, dist=1 + (j % 3 == 0)) for j in range(n_cand)]
        ctrl = [nat(f'k{j:03d}', j % 25, 100 + j, misfit=0.0, dist=1 + (j % 2)) for j in range(300)]
        if short:
            ctrl = [x for x in ctrl if x['stratum'] != short][:3] + [x for x in ctrl if x['stratum'] == short][:2]
        return cand, ctrl

    def test_per_stratum_counts_equal(self):
        cand, ctrl = self.pools()
        groups, info = ir.draw(cand, ctrl, np.random.default_rng(1))
        c = Counter(x['stratum'] for x in groups[CAND])
        k = Counter(x['stratum'] for x in groups[CTRL])
        self.assertEqual(c, k)
        self.assertEqual(info['by_stratum'][CAND], info['by_stratum'][CTRL])

    def test_candidate_part_is_beyond_read_rules(self):
        cand, ctrl = self.pools()
        a, _ = ir.draw(cand, ctrl, np.random.default_rng(5))
        b, _ = br.draw(cand, [], np.random.default_rng(5))
        self.assertEqual([x['sid'] for x in a[CAND]], [x['sid'] for x in b[CAND]])

    def test_limits_across_both_groups(self):
        cand, ctrl = self.pools()
        # controls sharing documents and paragraphs with candidates
        ctrl += [dict(x, sid='z' + x['sid'], misfit=0.0) for x in cand]
        groups, _ = ir.draw(cand, ctrl, np.random.default_rng(3))
        paras = [(x['doc'], x['q']) for g in br.GROUPS for x in groups[g]]
        self.assertEqual(len(paras), len(set(paras)))
        sids = [x['sid'] for g in br.GROUPS for x in groups[g]]
        self.assertEqual(len(sids), len(set(sids)))
        for g in br.GROUPS:
            self.assertLessEqual(max(Counter(x['doc'] for x in groups[g]).values()), 3)

    def test_short_stratum_stops_before_freeze(self):
        cand, ctrl = self.pools(short='more')
        groups, info = ir.draw(cand, ctrl, np.random.default_rng(1))
        with self.assertRaisesRegex(SystemExit, r'blocked.*more'):
            ir.check_groups(info)

    def test_n_c_under_30_stops(self):
        ir.check_groups({'drawn': {CAND: 30, CTRL: 30}, 'by_stratum': {CAND: {'1': 30}, CTRL: {'1': 30}}})
        with self.assertRaisesRegex(SystemExit, r'blocked.*29'):
            ir.check_groups({'drawn': {CAND: 29, CTRL: 29}, 'by_stratum': {CAND: {'1': 29}, CTRL: {'1': 29}}})

    def test_check_writes_nothing_when_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'pl12-r313'
            info = {'drawn': {CAND: 2, CTRL: 2}, 'by_stratum': {CAND: {'1': 2}, CTRL: {'1': 2}}}
            with mock.patch.object(ir, '_prepare', return_value=({CAND: [], CTRL: []}, info, {})):
                with self.assertRaises(SystemExit):
                    ir.check('root', out)
            self.assertFalse((out / 'items.jsonl').exists())
            self.assertFalse((out / 'freeze.json').exists())


class FreezeReadTests(unittest.TestCase):
    def _out(self, d, n_c=2):
        out = Path(d)
        (out / 'items.jsonl').write_text(''.join(json.dumps(item(f'p{j:03d}', CAND, j)) + '\n' for j in range(n_c)))
        (out / 'development.jsonl').write_text(''.join(json.dumps(item(f'd{j:03d}', 'development', j)) + '\n'
                                                       for j in range(8)))
        (out / 'check.json').write_text(json.dumps({'n_c': n_c}))
        return out

    def test_freeze_once_fields_and_caps(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d, n_c=40)
            fz = ir.freeze(out)
            self.assertEqual(fz['prompt_sha256'], br.PL08_PROMPT_SHA256)
            self.assertEqual(fz['caps']['main'], 12 * 40)
            self.assertEqual(fz['code_sha256'], ir.ec.sha256(Path(ir.__file__).resolve()))
            self.assertEqual(fz['items_sha256'], ir.ec.sha256(out / 'items.jsonl'))
            for k in ('development_sha256', 'check_json_sha256', 'parse_rule', 'models', 'call', 'prompt'):
                self.assertIn(k, fz)
            with self.assertRaises(SystemExit):
                ir.freeze(out)
            ir.check_frozen(out)
            with mock.patch.object(ir, '_module_sha', return_value='other'):
                with self.assertRaises(SystemExit):
                    ir.check_frozen(out)

    def test_smoke_under_seven_stops_with_no_main_call(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d)
            ir.freeze(out)
            good, bad = Stub('ANSWER: A'), Stub(['ANSWER: A'] * 6 + ['nope'] * 30)
            with mock.patch.object(rr.time, 'sleep'):
                got = ir.label(out, models={'minimax': good, 'deepseek': bad})
            self.assertEqual(got['status'], 'blocked')
            self.assertFalse((out / 'labels.jsonl').exists())
            self.assertLessEqual(got['smoke']['attempts'], 24)
            n = len(good.prompts) + len(bad.prompts)
            got = ir.label(out, models={'minimax': good, 'deepseek': bad})
            self.assertEqual(got['status'], 'blocked')
            self.assertEqual(len(good.prompts) + len(bad.prompts), n)

    def test_label_reads_all(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d)
            ir.freeze(out)
            got = ir.label(out, models={'minimax': Stub('ANSWER: B'), 'deepseek': Stub('ANSWER: A')})
            self.assertEqual(got['status'], 'read')
            self.assertEqual(got['main']['answered'], 4)


class DecideTests(unittest.TestCase):
    def r(self, lo1, c1, lo2, c2):
        return {'minimax': {'lo': lo1, 'cand_rate': c1}, 'deepseek': {'lo': lo2, 'cand_rate': c2}}

    def test_branches_and_boundaries(self):
        ok = {'minimax': 0.0, 'deepseek': 0.0}
        d = lambda rd, n=60, un=ok, dr=0: ir.decide(rd, n, un, dr)['reading']
        self.assertEqual(d(self.r(.1, .25, .1, .3)), ir.STRONG)
        self.assertEqual(d(self.r(.1, .24, .1, .3)), ir.WEAK)
        self.assertEqual(d(self.r(.1, .3, .1, .2)), ir.WEAK)
        self.assertEqual(d(self.r(0.0, .5, .1, .3)), ir.NOT)
        self.assertEqual(d(self.r(.1, .5, -.1, .3)), ir.NOT)
        self.assertEqual(d(self.r(None, .5, .1, .3)), ir.NOT)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=30), ir.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=29), ir.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.15, 'deepseek': 0}), ir.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.1501, 'deepseek': 0}), ir.UNSTEADY_READING)
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=100), ir.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=101), ir.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=29, un={'minimax': 1, 'deepseek': 1}, dr=500), ir.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 1, 'deepseek': 0}, dr=500), ir.UNSTEADY_READING)
        self.assertEqual(ir.decide(self.r(.1, .5, .1, .5), 60, ok, 0)['label'], ir.LABEL)

    def test_label_words(self):
        self.assertEqual(ir.LABEL, 'LLM-built stand-in read of word-silent interior sentences at or above T95 against '
                                   'distance-matched interior controls, one draw; no expert judgment; the operator\'s '
                                   'marks outrank it')
        self.assertEqual(ir.STRONG, "careful readers name the vector's paragraph inside paragraphs")
        self.assertEqual(ir.WEAK, 'careful readers name it inside paragraphs, weakly')
        self.assertEqual(ir.NOT, 'not shown inside paragraphs at this size')
        self.assertEqual(ir.LIMITS[:14], bd.LIMITS)
        self.assertEqual(ir.LIMITS[14:], [
            'interior sentences only, so a sentence at the edge that is misplaced is not read',
            'distance matched, not edge position within the interior or length',
            "candidates mix PL-03's and the band's", 'weighted words (TF-IDF) not matched', 'one draw'])


class SummaryTests(unittest.TestCase):
    def test_strong_reading(self):
        items = items_of(40, 40)
        got = {(it['item'], m): letter(it, 'other' if it['group'] == CAND else 'own')
               for it in items for m in pr.MODELS}
        res = ir.summarise(items, got, n_docs=40)
        self.assertEqual(res['reading'], ir.STRONG)
        self.assertEqual(res['readers']['minimax']['difference']['ci95'], [1.0, 1.0])
        self.assertEqual(res['beside']['means'][CAND]['size'], 4.0)

    def test_kappa_on_own_other_not_letters(self):
        items = items_of(40, 40)
        got = {(it['item'], m): letter(it, 'own') for it in items for m in pr.MODELS}
        for it in items:
            if it['group'] == CTRL and it['doc'] % 2:
                got[(it['item'], 'deepseek')] = letter(it, 'other')
        k = ir.summarise(items, got, n_docs=40)['beside']['kappa']
        self.assertEqual(k[CTRL]['kappa'], 0.0)
        self.assertIsNone(k[CAND]['kappa'])

    def test_beside_strata_sources_tfidf_hits(self):
        items = items_of(40, 20)
        for j, it in enumerate(items):
            it['stratum'] = 'more' if j % 4 == 0 else '1'
            it['source'] = 'pl03' if j % 5 == 0 else 'band'
            it['tfidf'] = 0.2 if j % 2 == 0 else -0.1
        got = {(it['item'], m): letter(it, 'other' if (it['group'] == CAND and it['doc'] < 2) else 'own')
               for it in items for m in pr.MODELS}
        b = ir.summarise(items, got, n_docs=20)['beside']
        self.assertEqual(b['hits'][CAND]['minimax'], {'hits': 4, 'documents': 2, 'largest_share': 0.5})
        self.assertEqual(b['by_stratum'][CAND]['more']['minimax']['items'], 10)
        self.assertEqual(b['by_source']['pl03']['minimax']['items'], 8)
        self.assertEqual(b['by_source']['band']['minimax']['items'], 32)
        self.assertEqual(b['tfidf_positive'][CAND]['count'], 20)
        self.assertEqual(b['tfidf_positive'][CAND]['minimax']['positive']['items'], 20)
        self.assertIn('budget_cut', b['attempts'][CAND]['minimax'])


if __name__ == '__main__':
    unittest.main()
