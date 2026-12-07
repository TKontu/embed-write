"""PL-10 careful read beyond shared words: synthetic data, fixed seeds and stub readers only; no provider call."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import placement_beyond_read as br
from experiments import placement_read as pr
from experiments import placement_reread as rr
from experiments import trial_provider as tp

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


def nat(sid, doc, q, misfit=0.0, silent=True, show=True, cand=False, pinned=False):
    return {'sid': sid, 'doc': doc, 'q': q, 'misfit': misfit, 'silent': silent, 'show': show, 'cand': cand,
            'pinned': pinned}


def item(name, group, doc, own_first=True, **kw):
    it = {'item': name, 'group': group, 'score': 'N', 'sentence_id': f'x.md:{name}', 'doc': doc, 'q': 1,
          'other_key': [0, 2], 'value': 0.1, 'own_first': own_first, 'sentence': 'alpha', 'own': 'beta',
          'other': 'gamma', 'marked': '[...] beta', 'first': True, 'size': 4, 'wm': -0.5, 'strict': True,
          'tfidf': -0.1, 'elig': True, 'rule2': True}
    it.update(kw)
    return it


def items_of(n, docs, **kw):
    out, k = [], 0
    for g in br.GROUPS:
        for j in range(n):
            out.append(item(f'p{k:03d}', g, j % docs, own_first=bool(j % 2), **kw))
            k += 1
    return out


def letter(it, meaning):
    if meaning == 'cannot tell':
        return meaning
    return 'A' if (meaning == 'own') == it['own_first'] else 'B'


class PinTests(unittest.TestCase):
    def test_hash_stop(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'f'
            p.write_text('x')
            with self.assertRaises(SystemExit):
                br.pinned(p, '0' * 64)
            br.pinned(p, br.ec.sha256(p))

    def test_prompt_hash_stop(self):
        with tempfile.TemporaryDirectory() as d:
            fz = Path(d) / 'freeze.json'
            fz.write_text(json.dumps({'prompt_sha256': rr.PROMPT_SHA256}))
            sha = br.ec.sha256(fz)
            br.check_pl08(fz, sha)
            with self.assertRaises(SystemExit):
                br.check_pl08(fz, '0' * 64)
            with mock.patch.object(rr, 'PROMPT_SHA256', 'changed'):
                with self.assertRaises(SystemExit):
                    br.check_pl08(fz, sha)
            fz.write_text(json.dumps({'prompt_sha256': 'other'}))
            with self.assertRaises(SystemExit):
                br.check_pl08(fz, br.ec.sha256(fz))

    def test_pl08_prompt_constant(self):
        self.assertEqual(rr.PROMPT_SHA256, br.PL08_PROMPT_SHA256)

    def test_neighbour_check_names_count(self):
        cands = [{'sentence_id': f's{j}', 'neighbour': ['k', j + 1]} for j in range(5)]
        named = {f's{j}': ['k', j + 1] for j in range(5)}
        br.check_neighbours(cands, named)
        named['s1'], named['s3'] = ['k', 9], ['k', 9]
        with self.assertRaisesRegex(SystemExit, r'\b2 of 5\b'):
            br.check_neighbours(cands, named)
        del named['s4']
        with self.assertRaisesRegex(SystemExit, r'\b3 of 5\b'):
            br.check_neighbours(cands, named)


class PoolDrawTests(unittest.TestCase):
    def natives(self):
        out = []
        for j in range(40):
            out.append(nat(f'n{j:03d}', j % 10, j % 4, misfit=j / 40))
        out += [nat('c000', 0, 0, misfit=0.0, cand=True, pinned=True),
                nat('c001', 1, 1, misfit=0.0, cand=True),               # PL-03 candidate, not word-silent list
                nat('w000', 2, 2, misfit=0.0, silent=False),            # named by the word rule
                nat('h000', 3, 3, misfit=0.01, show=False)]             # not showable
        return out

    def test_control_pool(self):
        nats = self.natives()
        cand, ctrl, med = br.pools(nats)
        silent = [x['misfit'] for x in nats if x['silent']]
        self.assertEqual(med, float(np.median(silent)))
        ids = {x['sid'] for x in ctrl}
        self.assertNotIn('c000', ids)
        self.assertNotIn('c001', ids)
        self.assertNotIn('w000', ids)
        self.assertNotIn('h000', ids)
        self.assertTrue(all(x['misfit'] < med for x in ctrl))
        self.assertTrue(any(x['misfit'] < med for x in nats if x['sid'] not in ids))  # the excluded ones
        self.assertEqual([x['sid'] for x in cand], ['c000'])
        nats.append(nat('m000', 5, 9, misfit=med))
        _, ctrl2, med2 = br.pools(nats)
        self.assertNotIn('m000', {x['sid'] for x in ctrl2 if x['misfit'] >= med2})
        self.assertTrue(all(x['misfit'] < med2 for x in ctrl2))

    def test_draw_limits_and_equal_sizes(self):
        cands = [nat(f'c{j:03d}', j % 6, j % 5, misfit=1.0, pinned=True, cand=True) for j in range(60)]
        ctrls = [nat(f'k{j:03d}', j % 20, 10 + j % 7, misfit=-1.0) for j in range(300)]
        groups, info = br.draw(sorted(cands, key=lambda x: x['sid'])[::-1], ctrls, np.random.default_rng(1))
        c, k = groups[CAND], groups[CTRL]
        self.assertEqual(len(c), len(k))
        self.assertEqual(info['drawn'], {CAND: len(c), CTRL: len(k)})
        for g in (c, k):
            per = {}
            for x in g:
                per[x['doc']] = per.get(x['doc'], 0) + 1
            self.assertLessEqual(max(per.values()), 3)
        keys = [(x['doc'], x['q']) for x in c + k]
        self.assertEqual(len(keys), len(set(keys)))
        sids = [x['sid'] for x in c + k]
        self.assertEqual(len(sids), len(set(sids)))
        # 6 documents x at most 3 = 18; distinct receiving paragraphs per document bound it too
        self.assertLessEqual(len(c), 18)
        self.assertGreater(len(c), 0)

    def test_draw_no_cap_and_seeded(self):
        cands = [nat(f'c{j:03d}', j, 1, cand=True, pinned=True) for j in range(100)]
        ctrls = [nat(f'k{j:03d}', j, 2, misfit=-1) for j in range(200)]
        g1, _ = br.draw(cands, ctrls, np.random.default_rng(20261214))
        g2, _ = br.draw(cands, ctrls, np.random.default_rng(20261214))
        self.assertEqual(len(g1[CAND]), 100)
        self.assertEqual(len(g1[CTRL]), 100)
        self.assertEqual([x['sid'] for x in g1[CTRL]], [x['sid'] for x in g2[CTRL]])

    def test_short_control_pool_is_reported(self):
        cands = [nat(f'c{j:03d}', j, 1, cand=True, pinned=True) for j in range(10)]
        ctrls = [nat(f'k{j:03d}', j, 2, misfit=-1) for j in range(4)]
        groups, info = br.draw(cands, ctrls, np.random.default_rng(3))
        self.assertEqual((info['drawn'][CAND], info['drawn'][CTRL]), (10, 4))

    def test_own_first_and_development(self):
        groups = {CAND: [nat(f'c{j}', j, 1) for j in range(5)], CTRL: [nat(f'k{j}', j, 2) for j in range(4)]}
        first = br.own_first(groups, np.random.default_rng(7))
        self.assertEqual(sum(first[x['sid']] for x in groups[CAND]), 2)
        self.assertEqual(sum(first[x['sid']] for x in groups[CTRL]), 2)
        pool = [nat(f'z{d}{j}', d, j) for d in range(12) for j in range(3)] + groups[CAND]
        dev = br.development(pool, groups)
        self.assertEqual(len(dev), 8)
        self.assertEqual([x['sid'] for x in dev], [f'z{d}0' for d in range(8)])


class FreezeReadTests(unittest.TestCase):
    def _out(self, d, n_c=2):
        out = Path(d)
        (out / 'items.jsonl').write_text(''.join(json.dumps(item(f'p{j:03d}', CAND, j)) + '\n'
                                                 for j in range(n_c)))
        (out / 'development.jsonl').write_text(''.join(json.dumps(item(f'd{j:03d}', 'development', j)) + '\n'
                                                       for j in range(8)))
        (out / 'check.json').write_text(json.dumps({'n_c': n_c}))
        return out

    def test_freeze_once_prompt_hash_and_caps(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d, n_c=31)
            fz = br.freeze(out)
            self.assertEqual(fz['prompt_sha256'], br.PL08_PROMPT_SHA256)
            self.assertEqual(fz['prompt'], rr.PROMPT)
            self.assertEqual(fz['caps']['main'], 12 * 31)
            self.assertEqual(fz['code_sha256'], br.ec.sha256(Path(br.__file__).resolve()))
            for k in ('items_sha256', 'development_sha256', 'check_json_sha256', 'parse_rule', 'models', 'call'):
                self.assertIn(k, fz)
            with self.assertRaises(SystemExit):
                br.freeze(out)
            br.check_frozen(out)
            with mock.patch.object(br, '_module_sha', return_value='other'):
                with self.assertRaises(SystemExit):
                    br.check_frozen(out)

    def test_freeze_does_not_use_pl08_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d)
            with mock.patch.object(rr, 'freeze', side_effect=AssertionError), \
                    mock.patch.object(rr, 'check_frozen', side_effect=AssertionError):
                br.freeze(out)
                br.check_frozen(out)

    def test_smoke_under_seven_stops_with_no_main_call(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d)
            br.freeze(out)
            good, bad = Stub('ANSWER: A'), Stub(['ANSWER: A'] * 6 + ['nope'] * 30)
            with mock.patch.object(rr.time, 'sleep'):
                got = br.label(out, models={'minimax': good, 'deepseek': bad})
            self.assertEqual(got['status'], 'blocked')
            self.assertFalse((out / 'labels.jsonl').exists())
            self.assertLessEqual(got['smoke']['attempts'], 24)
            n = len(good.prompts) + len(bad.prompts)
            got = br.label(out, models={'minimax': good, 'deepseek': bad})
            self.assertEqual(got['status'], 'blocked')
            self.assertEqual(len(good.prompts) + len(bad.prompts), n)

    def test_label_reads_with_frozen_cap_and_marker(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._out(d)
            br.freeze(out)
            m, s = Stub('ANSWER: B'), Stub('ANSWER: A')
            got = br.label(out, models={'minimax': m, 'deepseek': s})
            self.assertEqual(got['status'], 'read')
            self.assertEqual(got['main']['answered'], 4)
            self.assertTrue(all('[...]' in p for p in m.prompts))
            self.assertTrue(all(p.startswith(rr.INSTRUCTION) for p in m.prompts))


class DecideTests(unittest.TestCase):
    def r(self, lo1, c1, lo2, c2):
        return {'minimax': {'lo': lo1, 'cand_rate': c1}, 'deepseek': {'lo': lo2, 'cand_rate': c2}}

    def test_branches_and_boundaries(self):
        ok = {'minimax': 0.0, 'deepseek': 0.0}
        d = lambda rd, n=60, un=ok, dr=0: br.decide(rd, n, un, dr)['reading']
        self.assertEqual(d(self.r(.1, .25, .1, .3)), br.STRONG)
        self.assertEqual(d(self.r(.1, .24, .1, .3)), br.WEAK)
        self.assertEqual(d(self.r(.1, .3, .1, .2)), br.WEAK)
        self.assertEqual(d(self.r(0.0, .5, .1, .3)), br.NOT)
        self.assertEqual(d(self.r(.1, .5, -.1, .3)), br.NOT)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=30), br.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=29), br.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.15, 'deepseek': 0}), br.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.1501, 'deepseek': 0}), br.UNSTEADY_READING)
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=100), br.STRONG)
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=101), br.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=29, un={'minimax': 1, 'deepseek': 1}, dr=500), br.SIZE)
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 1, 'deepseek': 0}, dr=500), br.UNSTEADY_READING)
        self.assertEqual(br.decide(self.r(.1, .5, .1, .5), 60, ok, 0)['label'], br.LABEL)

    def test_label_words(self):
        self.assertEqual(br.LABEL, "LLM-built stand-in read of PL-09's word-silent native candidates, one draw; no "
                                   "expert judgment; the operator's marks outrank it")
        self.assertEqual(br.STRONG, "careful readers name the vector's paragraph beyond shared words")
        self.assertEqual(br.WEAK, 'careful readers name it beyond shared words, weakly')
        self.assertEqual(br.NOT, 'not shown beyond shared words at this size')


class SummaryTests(unittest.TestCase):
    def test_strong_reading_and_beside(self):
        items = items_of(40, 40)
        got = {(it['item'], m): letter(it, 'other' if it['group'] == CAND else 'own')
               for it in items for m in pr.MODELS}
        res = br.summarise(items, got, n_docs=40)
        self.assertEqual(res['reading'], br.STRONG)
        self.assertEqual(res['readers']['minimax']['difference']['ci95'], [1.0, 1.0])
        self.assertIn('kappa', res['beside'])
        self.assertIsNotNone(res['beside']['strata']['strict']['minimax']['difference'])
        self.assertEqual(res['beside']['means'][CAND]['size'], 4.0)

    def test_small_stratum_has_no_interval(self):
        items = items_of(40, 40)
        for it in items[:15]:
            it['wm'] = 0.0
        got = {(it['item'], m): letter(it, 'other') for it in items for m in pr.MODELS}
        res = br.summarise(items, got, n_docs=40)
        self.assertEqual(res['beside']['strata']['strict']['minimax']['difference'], br.SIZE)
        self.assertEqual(res['beside']['strata']['strict']['minimax']['candidate']['items'], 25)

    def test_resamples_keep_documents_together(self):
        items = items_of(40, 40)
        # in each document the candidate and the control get the same answer; per-document rates differ
        got = {}
        for it in items:
            for m in pr.MODELS:
                got[(it['item'], m)] = letter(it, 'other' if it['doc'] % 3 == 0 else 'own')
        res = br.summarise(items, got, n_docs=40)
        self.assertEqual(res['readers']['minimax']['difference']['ci95'], [0.0, 0.0])
        self.assertEqual(res['reading'], br.NOT)

    def test_unanswered_unsteady(self):
        items = items_of(40, 40)
        got = {(it['item'], m): letter(it, 'other' if it['group'] == CAND else 'own')
               for it in items for m in pr.MODELS}
        six = {k: v for k, v in got.items() if not (k[1] == 'deepseek' and int(k[0][1:]) < 6)}
        self.assertEqual(br.summarise(items, six, n_docs=40)['reading'], br.STRONG)  # 6/40 = 15 %
        seven = {k: v for k, v in got.items() if not (k[1] == 'deepseek' and int(k[0][1:]) < 7)}
        self.assertEqual(br.summarise(items, seven, n_docs=40)['reading'], br.UNSTEADY_READING)


if __name__ == '__main__':
    unittest.main()
