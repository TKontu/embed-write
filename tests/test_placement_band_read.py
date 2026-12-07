"""PL-11 careful read in the next band: synthetic data, fixed seeds and stub readers only; no provider call."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import placement_band_read as bd
from experiments import placement_beyond_read as br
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


def nat(sid, doc, q, misfit=0.0, silent=True, show=True, cand=False):
    return {'sid': sid, 'doc': doc, 'q': q, 'misfit': misfit, 'silent': silent, 'show': show, 'cand': cand,
            'pinned': False}


def item(name, group, doc, own_first=True, **kw):
    it = {'item': name, 'group': group, 'score': 'N', 'sentence_id': f'x.md:{name}', 'doc': doc, 'q': 1,
          'other_key': [0, 2], 'own_key': [0, 1], 'value': 0.1, 'own_first': own_first, 'sentence': 'alpha',
          'own': 'beta', 'other': 'gamma', 'marked': '[...] beta', 'first': False, 'size': 4, 'wm': -0.5,
          'tfidf': -0.1, 'elig': True, 'rule2': True}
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
    def test_pl10_hash_stops(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in bd.PL10_PINS:
                (d / name).write_text(name)
            pins = {name: bd.ec.sha256(d / name) for name in bd.PL10_PINS}
            bd.check_pl10(d, pins)
            for name in bd.PL10_PINS:
                bad = dict(pins, **{name: '0' * 64})
                with self.assertRaises(SystemExit):
                    bd.check_pl10(d, bad)

    def test_pinned_constants(self):
        self.assertEqual(bd.PL10_PINS['items.jsonl'],
                         '8a2345df52ff60cd5966b030decbe4c848cff06353244a32fd4c7de220bb01e1')
        self.assertEqual(bd.PL10_PINS['development.jsonl'],
                         '6dfe738502be200332f943ff1cb06e44538f58e57babdbf6144a1b6f03173680')
        self.assertEqual(bd.PL10_PINS['results.json'],
                         '254b858e239ab3a9d21438f91a51f2095d9568e6980d8af748dd6025fc87529f')
        self.assertEqual(bd.PL10_PINS['labels.jsonl'],
                         '5f626f52d5ba29b405ce669e0e096ffa550f21743f0bb01f0f968c172164459d')
        self.assertEqual(rr.PROMPT_SHA256, br.PL08_PROMPT_SHA256)


class BandTests(unittest.TestCase):
    def natives(self):
        out = [nat(f'n{j:03d}', j % 10, j % 4, misfit=j / 100) for j in range(100)]
        out += [nat('c000', 0, 0, misfit=0.99, cand=True),        # one of PL-03's 938: never band
                nat('w000', 1, 1, misfit=0.98, silent=False),     # not word-silent
                nat('h000', 2, 2, misfit=0.97, show=False)]       # band, not showable
        return out

    def test_band_excludes_938_and_under_t95(self):
        nats = self.natives()
        t95 = bd.mark_band(nats)
        self.assertEqual(t95, float(np.quantile([x['misfit'] for x in nats if x['silent']], 0.95)))
        band = {x['sid'] for x in nats if x['pinned']}
        self.assertNotIn('c000', band)
        self.assertNotIn('w000', band)
        self.assertIn('h000', band)
        self.assertTrue(all(x['misfit'] >= t95 for x in nats if x['pinned']))
        self.assertTrue(all(x['misfit'] < t95 for x in nats if x['silent'] and not x['cand'] and not x['pinned']))

    def test_band_count_stop_names_count(self):
        nats = self.natives()
        t95 = bd.mark_band(nats)
        n = sum(x['pinned'] for x in nats)
        docs = len({x['doc'] for x in nats if x['pinned']})
        bd.check_band(nats, t95, expect=(n, docs), t95_range=(t95, t95))
        with self.assertRaisesRegex(SystemExit, rf'\b{n} band candidates\b'):
            bd.check_band(nats, t95, expect=(n + 1, docs), t95_range=(t95, t95))
        with self.assertRaisesRegex(SystemExit, rf'\b{docs} documents\b'):
            bd.check_band(nats, t95, expect=(n, docs + 1), t95_range=(t95, t95))
        with self.assertRaisesRegex(SystemExit, 'T95'):
            bd.check_band(nats, t95, expect=(n, docs), t95_range=(t95 + 0.001, t95 + 0.002))

    def test_row_constants(self):
        self.assertEqual((bd.BAND, bd.BAND_DOCUMENTS, bd.T95_RANGE), (724, 58, (0.129, 0.130)))
        self.assertEqual((bd.DRAW_SEED, bd.BOOT_SEED), (20261215, 20261209))

    def test_pools_exclude_pl10_sentences(self):
        nats = self.natives()
        bd.mark_band(nats)
        cand, ctrl, med = br.pools(nats)
        drop = {cand[0]['sid'], ctrl[0]['sid'], ctrl[1]['sid']}
        dev_src = [x for x in nats if x['show']]
        c2, k2, d2 = bd.remove_pl10(cand, ctrl, dev_src, drop)
        for pool in (c2, k2, d2):
            self.assertFalse({x['sid'] for x in pool} & drop)
        self.assertEqual(len(c2) + len(k2), len(cand) + len(ctrl) - 3)
        self.assertEqual(med, float(np.median([x['misfit'] for x in nats if x['silent']])))
        self.assertTrue(all(x['misfit'] < med and not x['pinned'] for x in ctrl))

    def test_short_control_group_stops(self):
        bd.check_groups({'drawn': {CAND: 30, CTRL: 30}})
        with self.assertRaisesRegex(SystemExit, r'blocked.*29.*30'):
            bd.check_groups({'drawn': {CAND: 30, CTRL: 29}})

    def test_check_stops_before_freeze_when_control_short(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'pl11-r313'
            with mock.patch.object(bd, '_prepare', return_value=({CAND: [1, 2], CTRL: [1]},
                                                                  {'drawn': {CAND: 2, CTRL: 1}}, {})):
                with self.assertRaises(SystemExit):
                    bd.check('root', out)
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
            fz = bd.freeze(out)
            self.assertEqual(fz['prompt_sha256'], br.PL08_PROMPT_SHA256)
            self.assertEqual(fz['caps']['main'], 12 * 40)
            self.assertEqual(fz['code_sha256'], bd.ec.sha256(Path(bd.__file__).resolve()))
            self.assertEqual(fz['items_sha256'], bd.ec.sha256(out / 'items.jsonl'))
            for k in ('development_sha256', 'check_json_sha256', 'parse_rule', 'models', 'call', 'prompt'):
                self.assertIn(k, fz)
            with self.assertRaises(SystemExit):
                bd.freeze(out)
            bd.check_frozen(out)
            with mock.patch.object(bd, '_module_sha', return_value='other'):
                with self.assertRaises(SystemExit):
                    bd.check_frozen(out)

    def test_smoke_under_seven_stops_with_no_main_call(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d)
            bd.freeze(out)
            good, bad = Stub('ANSWER: A'), Stub(['ANSWER: A'] * 6 + ['nope'] * 30)
            with mock.patch.object(rr.time, 'sleep'):
                got = bd.label(out, models={'minimax': good, 'deepseek': bad})
            self.assertEqual(got['status'], 'blocked')
            self.assertFalse((out / 'labels.jsonl').exists())
            self.assertLessEqual(got['smoke']['attempts'], 24)
            n = len(good.prompts) + len(bad.prompts)
            got = bd.label(out, models={'minimax': good, 'deepseek': bad})
            self.assertEqual(got['status'], 'blocked')
            self.assertEqual(len(good.prompts) + len(bad.prompts), n)

    def test_label_reads_all(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d)
            bd.freeze(out)
            m, s = Stub('ANSWER: B'), Stub('ANSWER: A')
            got = bd.label(out, models={'minimax': m, 'deepseek': s})
            self.assertEqual(got['status'], 'read')
            self.assertEqual(got['main']['answered'], 4)


class DecideTests(unittest.TestCase):
    def r(self, lo1, c1, lo2, c2):
        return {'minimax': {'lo': lo1, 'cand_rate': c1}, 'deepseek': {'lo': lo2, 'cand_rate': c2}}

    def test_branches_and_boundaries(self):
        ok = {'minimax': 0.0, 'deepseek': 0.0}
        d = lambda rd, n=60, un=ok, dr=0: bd.decide(rd, n, un, dr)['reading']
        self.assertEqual(d(self.r(.1, .25, .1, .3)), bd.STRONG)
        self.assertEqual(d(self.r(.1, .24, .1, .3)), bd.WEAK)
        self.assertEqual(d(self.r(.1, .3, .1, .2)), bd.WEAK)
        self.assertEqual(d(self.r(0.0, .5, .1, .3)), bd.NOT)
        self.assertEqual(d(self.r(.1, .5, -.1, .3)), bd.NOT)
        self.assertEqual(d(self.r(None, .5, .1, .3)), bd.NOT)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=30), bd.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=29), bd.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.15, 'deepseek': 0}), bd.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.1501, 'deepseek': 0}), bd.UNSTEADY_READING)
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=100), bd.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=101), bd.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=29, un={'minimax': 1, 'deepseek': 1}, dr=500), bd.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 1, 'deepseek': 0}, dr=500), bd.UNSTEADY_READING)
        self.assertEqual(bd.decide(self.r(.1, .5, .1, .5), 60, ok, 0)['label'], bd.LABEL)

    def test_label_words(self):
        self.assertEqual(bd.LABEL, "LLM-built stand-in read of word-silent natives in the band under PL-03's threshold, "
                                   "one draw; no expert judgment; the operator's marks outrank it")
        self.assertEqual(bd.STRONG, "careful readers name the vector's paragraph in the next band")
        self.assertEqual(bd.WEAK, 'careful readers name it in the next band, weakly')
        self.assertEqual(bd.NOT, 'not shown in the next band at this size')
        self.assertEqual(bd.LIMITS[8], 'at most 724 band candidates, one draw')
        self.assertEqual(bd.LIMITS[:8], br.LIMITS[:8])
        self.assertEqual(bd.LIMITS[9], br.LIMITS[9])
        self.assertEqual(len(bd.LIMITS), 14)


class SummaryTests(unittest.TestCase):
    def test_strong_reading(self):
        items = items_of(40, 40)
        got = {(it['item'], m): letter(it, 'other' if it['group'] == CAND else 'own')
               for it in items for m in pr.MODELS}
        res = bd.summarise(items, got, [], {}, n_docs=40)
        self.assertEqual(res['reading'], bd.STRONG)
        self.assertEqual(res['readers']['minimax']['difference']['ci95'], [1.0, 1.0])
        self.assertEqual(res['beside']['means'][CAND]['size'], 4.0)

    def test_kappa_on_own_other_not_letters(self):
        items = items_of(40, 40)
        # both readers always say "own", but the letter flips with the layout: letters A/B vary, meaning does not
        got = {(it['item'], m): letter(it, 'own') for it in items for m in pr.MODELS}
        # minimax names own on all; deepseek names other on half of the controls: agreement on meaning is partial
        for it in items:
            if it['group'] == CTRL and it['doc'] % 2:
                got[(it['item'], 'deepseek')] = letter(it, 'other')
        res = bd.summarise(items, got, [], {}, n_docs=40)
        k = res['beside']['kappa']
        self.assertEqual(k[CTRL]['kappa'], 0.0)       # one reader constant: chance agreement on own/other
        self.assertIsNone(k[CAND]['kappa'])           # both constant on own: undefined, not 1 from letters
        letters = pr.kappa_block(items, got, CAND, pr.pm.resample_index(40, 10, 1))['kappa']
        self.assertEqual(letters, 1.0)                # on letters it would read as perfect

    def test_hits_documents_distance_opens_halves(self):
        items = items_of(40, 20)
        for j, it in enumerate(items):
            it['value'] = j / 100
            if j % 4 == 0:
                it['other_key'] = [0, 5]              # distance 4
            it['first'] = j % 5 == 0
        got = {(it['item'], m): letter(it, 'other' if (it['group'] == CAND and it['doc'] < 2) else 'own')
               for it in items for m in pr.MODELS}
        res = bd.summarise(items, got, [], {}, n_docs=20)
        b = res['beside']
        self.assertEqual(b['hits'][CAND]['minimax']['hits'], 4)
        self.assertEqual(b['hits'][CAND]['minimax']['documents'], 2)
        self.assertEqual(b['hits'][CAND]['minimax']['largest_share'], 0.5)
        self.assertEqual(b['hits'][CTRL]['minimax']['documents'], 0)
        dist = b['by_distance'][CAND]
        self.assertEqual(dist['1']['minimax']['items'] + dist['more']['minimax']['items'], 40)
        self.assertEqual(dist['more']['minimax']['items'], 10)
        op = b['by_opens'][CAND]
        self.assertEqual(op['opens']['minimax']['items'], 8)
        h = b['halves']
        self.assertEqual(h['upper']['minimax']['candidate']['items'] + h['lower']['minimax']['candidate']['items'], 40)
        self.assertEqual(h['upper']['minimax']['candidate']['items'], 20)
        self.assertEqual(h['upper']['minimax']['control']['items'], 40)
        cands = sorted(it['value'] for it in items if it['group'] == CAND)
        self.assertEqual(h['split'], float(np.median(cands)))

    def test_attempts_per_group(self):
        items = items_of(2, 2)
        log = [{'event': 'sent', 'item': 'p000', 'provider': 'minimax'},
               {'event': 'error', 'item': 'p000', 'provider': 'minimax', 'failure': {'finish_reason': 'length'}},
               {'event': 'sent', 'item': 'p000', 'provider': 'minimax'},
               {'event': 'sent', 'item': 'p002', 'provider': 'deepseek'},
               {'event': 'error', 'item': 'p002', 'provider': 'deepseek', 'failure': {'kind': 'timeout'}}]
        a = bd.attempts_by_group(items, log)
        self.assertEqual(a[CAND]['minimax'], {'attempts': 2, 'budget_cut': 1})
        self.assertEqual(a[CTRL]['deepseek'], {'attempts': 1, 'budget_cut': 0})

    def test_pooled_equals_pl10_when_band_empty(self):
        old = items_of(40, 40)
        got_old = {}
        for it in old:
            for m in pr.MODELS:
                got_old[(it['item'], m)] = letter(it, 'other' if (it['group'] == CAND and it['doc'] % 3 == 0)
                                                  else 'own')
        idx = pr.pm.resample_index(40, bd.BOOT, bd.BOOT_SEED)
        pooled = bd.pooled([], {}, old, got_old, idx, 40)
        for m in pr.MODELS:
            own = pr.difference(old, got_old, 'N', m, idx, 40)
            self.assertEqual(pooled[m]['difference'], own)
            self.assertEqual(pooled[m]['candidate']['rival_rate'], pr.rate(old, got_old, CAND, m)['rival_rate'])

    def test_pooled_keys_by_sentence_id(self):
        new = items_of(30, 30)
        old = items_of(30, 30)                   # same item names p000.., other sentences
        for it in old:
            it['sentence_id'] = 'old:' + it['sentence_id']
        got_new = {(it['item'], m): letter(it, 'other') for it in new for m in pr.MODELS}
        got_old = {(it['item'], m): letter(it, 'own') for it in old for m in pr.MODELS}
        idx = pr.pm.resample_index(30, bd.BOOT, bd.BOOT_SEED)
        p = bd.pooled(new, got_new, old, got_old, idx, 30)
        self.assertEqual(p['minimax']['candidate']['items'], 60)
        self.assertEqual(p['minimax']['candidate']['rival_rate'], 0.5)


if __name__ == '__main__':
    unittest.main()
