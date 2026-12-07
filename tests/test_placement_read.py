"""PL-07 stand-in read of native placement candidates: synthetic data and stub readers only; no provider call."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import placement_read as pr
from experiments import trial_provider as tp

LONG = 'This sentence has well over eight words in it to pass rule two.'


class Stub:
    """A stub reader: ``answers`` is a reply string, a callable of the prompt, or a list consumed in order."""

    def __init__(self, answers, fail=0, fatal=False):
        self.answers, self.fail, self.fatal, self.prompts = answers, fail, fatal, []
        self.model_id, self.last_failure_meta, self.last_reply_meta = 'stub', None, None

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.prompts.append(prompt)
        if self.fail:
            self.fail -= 1
            self.last_failure_meta = {'kind': 'timeout'}
            raise tp.TrialProviderError('stub failure', retryable=not self.fatal)
        if isinstance(self.answers, list):
            return self.answers.pop(0)
        return self.answers(prompt) if callable(self.answers) else self.answers


def natives(n_docs=12, paras=12, per=4, seed=0):
    """Synthetic natives: every one showable under both scores; N and W uniform, W >= N."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(n_docs):
        for q in range(1, paras - 1):
            for i in range(per):
                n = float(rng.random())
                w = n + float(rng.random()) * 0.2
                best = int(rng.integers(0, paras))
                best = best if best != q else q + 1
                out.append({'sid': f'd{d:02d}:{q:02d}:{i}', 'doc': d, 'q': q, 'N': n, 'W': w, 'nb': q - 1 + 2 * (i % 2),
                            'best': best, 'best_is_nb': abs(best - q) == 1, 'show_N': True, 'show_W': True})
    return out


class NativeTests(unittest.TestCase):
    def test_better_neighbour_lower_index_on_tie(self):
        self.assertEqual(pr.better_neighbour(np.array([0.5, 9.0, 0.5]), 1), 0)
        self.assertEqual(pr.better_neighbour(np.array([0.4, 9.0, 0.5]), 1), 2)
        self.assertEqual(pr.better_neighbour(np.array([0.6, 9.0, 0.5]), 1), 0)

    def test_showable_rules(self):
        para = 'An opening sentence that is here. ' + LONG + ' A closing sentence ends this one.'
        self.assertTrue(pr.showable(LONG, para, para, True, True))
        self.assertFalse(pr.showable(LONG, para, para, False, True))
        self.assertFalse(pr.showable(LONG, para, para, True, False))
        self.assertFalse(pr.showable('Not in the paragraph at all but long enough here.', para, para, True, True))
        big = para + ' word' * 150 + '.'
        self.assertFalse(pr.showable(LONG, big, para, True, True))
        self.assertFalse(pr.showable(LONG, para, big, True, True))
        self.assertFalse(pr.showable('too short here.', 'X too short here. Y', para, True, True))

    def test_own_shown_without_the_sentence_no_gap(self):
        para = 'Before it.  ' + LONG + '  After it.'
        self.assertEqual(pr.take_out(LONG, para), 'Before it. After it.')
        self.assertIsNone(pr.take_out('Missing sentence.', para))

    def test_rederivation_stop_fires_on_changed_list(self):
        nat = [{'sid': 'a', 'N': 0.5, 'W': 0.6, 'nb_key': (1, 2), 'best_key': (1, 3)},
               {'sid': 'b', 'N': 0.1, 'W': 0.7, 'nb_key': (1, 4), 'best_key': (1, 5)},
               {'sid': 'c', 'N': 0.1, 'W': 0.2, 'nb_key': (1, 6), 'best_key': (1, 7)}]
        pl03 = [{'sentence_id': 'a', 'neighbour': [1, 2]}]
        pl05 = [{'sentence_id': 'a', 'best': [1, 3]}, {'sentence_id': 'b', 'best': [1, 5]}]
        pr.check_candidates(nat, 0.3, 0.5, pl03, pl05, expect=None)
        with self.assertRaises(SystemExit):
            pr.check_candidates(nat, 0.3, 0.5, [{'sentence_id': 'a', 'neighbour': [1, 9]}], pl05, expect=None)
        with self.assertRaises(SystemExit):
            pr.check_candidates(nat, 0.3, 0.5, pl03, pl05[:1], expect=None)
        with self.assertRaises(SystemExit):
            pr.check_candidates(nat, 0.3, 0.5, pl03, pl05, expect=938)


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.nat = natives()
        self.thr = {'N': 0.7, 'W': 0.85}

    def test_groups_disjoint_cap_and_paragraphs(self):
        groups, _ = pr.draw(self.nat, self.thr)
        sids = [x['sid'] for g in pr.GROUPS for x in groups[g]]
        self.assertEqual(len(sids), len(set(sids)))
        paras = [(x['doc'], x['q']) for g in pr.GROUPS for x in groups[g]]
        self.assertEqual(len(paras), len(set(paras)))
        for g in pr.GROUPS:
            docs = np.bincount([x['doc'] for x in groups[g]])
            self.assertLessEqual(int(docs.max()), pr.PER_DOC)

    def test_controls_never_candidates_and_below_median(self):
        groups, info = pr.draw(self.nat, self.thr)
        for s in pr.SCORES:
            for x in groups[f'{s}/control']:
                self.assertTrue(x['N'] < self.thr['N'] and x['W'] < self.thr['W'])
                self.assertLess(x[s], info['median'][s])
            for x in groups[f'{s}/candidate']:
                self.assertGreaterEqual(x[s], self.thr[s])

    def test_same_seed_same_sample(self):
        a, _ = pr.draw(self.nat, self.thr)
        b, _ = pr.draw(list(reversed(self.nat)), self.thr)
        self.assertEqual({g: [x['sid'] for x in a[g]] for g in a}, {g: [x['sid'] for x in b[g]] for g in b})

    def test_short_group_keeps_what_it_has(self):
        groups, info = pr.draw(self.nat, {'N': 0.99, 'W': 1.15})
        self.assertLess(info['drawn']['N/candidate'], pr.SIZE)
        self.assertEqual(info['drawn']['N/candidate'], len(groups['N/candidate']))

    def test_a_b_balanced_within_group(self):
        groups, _ = pr.draw(self.nat, self.thr)
        rng = np.random.default_rng(1)
        order = pr.own_first(groups, rng)
        for g in pr.GROUPS:
            flags = [order[x['sid']] for x in groups[g]]
            self.assertLessEqual(abs(sum(flags) - (len(flags) - sum(flags))), 1)

    def test_development_items(self):
        groups, _ = pr.draw(self.nat, self.thr)
        doc_order = list(range(12))
        dev = pr.development(self.nat, groups, doc_order)
        drawn = {x['sid'] for g in groups.values() for x in g}
        self.assertEqual(len(dev), 8)
        self.assertEqual(len({x['doc'] for x in dev}), 8)
        self.assertFalse({x['sid'] for x in dev} & drawn)
        self.assertEqual([x['doc'] for x in dev], sorted(x['doc'] for x in dev))


class PromptTests(unittest.TestCase):
    def item(self, own_first=True):
        return {'item': 'p007', 'group': 'N/candidate', 'score': 'N', 'value': 0.412345, 'sentence_id': 'doc.md:abc',
                'sentence': LONG, 'own': 'Own paragraph text.', 'other': 'Other paragraph text.', 'own_first': own_first}

    def test_prompt_carries_no_score_group_or_id(self):
        p = pr.prompt(self.item())
        for bad in ('p007', 'N/candidate', 'candidate', '0.41', 'doc.md', 'abc', 'score'):
            self.assertNotIn(bad, p)
        self.assertIn(LONG, p)
        self.assertLess(p.index('Own paragraph text.'), p.index('Other paragraph text.'))
        q = pr.prompt(self.item(False))
        self.assertLess(q.index('Other paragraph text.'), q.index('Own paragraph text.'))

    def test_answer_maps_to_other(self):
        self.assertEqual(pr.meaning('B', True), 'other')
        self.assertEqual(pr.meaning('A', True), 'own')
        self.assertEqual(pr.meaning('A', False), 'other')
        self.assertEqual(pr.meaning('cannot tell', False), 'cannot tell')

    def test_parse_rule(self):
        for reply, want in (('A', 'A'), ('b', 'B'), ('**B**', 'B'), ('"A".', 'A'), ('A. It fits', 'A'),
                            ('B: because', 'B'), ('A, since', 'A'), ('B) yes', 'B'), ('A\nreason', 'A'),
                            ('<think>B</think>A', 'A'), ('Cannot tell.', 'cannot tell'),
                            ('CANNOT TELL - unclear', 'cannot tell'), ('A or B', None), ('Answer: A', None),
                            ('Both', None), ('', None), ('AB', None)):
            self.assertEqual(pr.parse(reply), want, reply)


class ReadTests(unittest.TestCase):
    def items(self, n=4):
        return [{'item': f'p{k:03d}', 'sentence': LONG, 'own': 'O.', 'other': 'T.', 'own_first': True}
                for k in range(n)]

    def test_unparsed_retried_at_most_three_and_counted(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'l.jsonl'
            m = {'minimax': Stub('maybe'), 'deepseek': Stub(['huh', 'A'])}
            st = pr.read_items(self.items(1), m, log, 'h', cap=100)
            self.assertEqual(len(m['minimax'].prompts), 3)
            self.assertEqual(len(m['deepseek'].prompts), 2)
            self.assertEqual(st['attempts'], 5)
            got = pr.answers(log, 'h')
            self.assertEqual(got, {('p000', 'deepseek'): 'A'})

    def test_resume_skips_answered(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'l.jsonl'
            pr.read_items(self.items(2), {'minimax': Stub('A'), 'deepseek': Stub('B')}, log, 'h', cap=2)
            m = {'minimax': Stub('A'), 'deepseek': Stub('B')}
            st = pr.read_items(self.items(2), m, log, 'h', cap=100)
            self.assertEqual(len(m['minimax'].prompts) + len(m['deepseek'].prompts), 2)
            self.assertEqual(st['attempts'], 4)

    def test_cap_stops_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'l.jsonl'
            m = {'minimax': Stub('x'), 'deepseek': Stub('x')}
            st = pr.read_items(self.items(10), m, log, 'h', cap=7)
            self.assertTrue(st['stopped_at_cap'])
            self.assertEqual(st['attempts'], 7)
            self.assertEqual(len(m['minimax'].prompts) + len(m['deepseek'].prompts), 7)

    def test_errors_count_as_attempts(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'l.jsonl'
            m = {'minimax': Stub('A', fail=2), 'deepseek': Stub('B', fail=1, fatal=True)}
            st = pr.read_items(self.items(1), m, log, 'h', cap=100, backoff=0)
            self.assertEqual(st['attempts'], 4)
            self.assertEqual(pr.answers(log, 'h'), {('p000', 'minimax'): 'A'})

    def test_smoke_stops_under_seven_of_eight(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 's.jsonl'
            dev = self.items(8)
            bad = {'p000', 'p001'}
            m = {'minimax': Stub(lambda p: 'A'), 'deepseek': Stub('A')}

            def deep(prompt, _seen=[]):
                return 'A'
            st = pr.smoke(dev, m, log, 'h')
            self.assertTrue(st['passed'])
            log2 = Path(d) / 's2.jsonl'
            calls = {'n': 0}

            def two_bad(prompt):
                calls['n'] += 1
                return 'garbage' if calls['n'] <= 2 * 3 else 'A'
            st = pr.smoke(dev, {'minimax': Stub(two_bad), 'deepseek': Stub('A')}, log2, 'h')
            self.assertFalse(st['passed'])
            self.assertLessEqual(st['attempts'], pr.SMOKE_CAP)
            self.assertEqual(st['parsed']['minimax'], 6)
            self.assertIn('diagnostics', st)
            del bad, deep

    def test_smoke_cap_is_24(self):
        with tempfile.TemporaryDirectory() as d:
            st = pr.smoke(self.items(8), {'minimax': Stub('x'), 'deepseek': Stub('x')}, Path(d) / 's.jsonl', 'h')
            self.assertEqual(st['attempts'], 24)
            self.assertFalse(st['passed'])


class FreezeTests(unittest.TestCase):
    def test_freeze_refuses_second_and_changed_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / 'sample.jsonl').write_text('{"item": "p000"}\n')
            (out / 'development.jsonl').write_text('{"item": "d000"}\n')
            (out / 'sample.json').write_text(json.dumps({'sample_sha256': pr._file_sha(out / 'sample.jsonl'),
                                                         'development_sha256': pr._file_sha(out / 'development.jsonl')}))
            pr.freeze(out)
            pr.check_frozen(out)
            with self.assertRaises(SystemExit):
                pr.freeze(out)
            old = pr.PROMPT_SHA256
            try:
                pr.PROMPT_SHA256 = 'changed'
                with self.assertRaises(SystemExit):
                    pr.check_frozen(out)
            finally:
                pr.PROMPT_SHA256 = old
            (out / 'sample.jsonl').write_text('{"item": "p001"}\n')
            with self.assertRaises(SystemExit):
                pr.check_frozen(out)


def _items(rates, docs=20, size=60):
    """Items per group with the given share naming the other paragraph, both readers alike."""
    items, got = [], {}
    k = 0
    for g, rate in rates.items():
        for j in range(size):
            it = {'item': f'p{k:03d}', 'group': g, 'score': g.split('/')[0], 'doc': j % docs, 'own_first': j % 2 == 0,
                  'value': float(j), 'best_is_nb': j % 3 == 0, 'sentence_id': f's{k}', 'other_key': [0, j]}
            items.append(it)
            other = j < round(rate * size)
            ans = ('B' if it['own_first'] else 'A') if other else ('A' if it['own_first'] else 'B')
            for p in pr.MODELS:
                got[(it['item'], p)] = ans
            k += 1
    return items, got


class FigureTests(unittest.TestCase):
    def test_rival_rate_counts_unanswered_and_cannot_tell_as_not_other(self):
        items, got = _items({'N/candidate': 0.5})
        got[('p000', 'minimax')] = 'cannot tell'
        del got[('p001', 'minimax')]
        r = pr.rate(items, got, 'N/candidate', 'minimax')
        self.assertEqual(r['items'], 60)
        self.assertEqual(r['cannot_tell'], 1)
        self.assertEqual(r['unanswered'], 1)
        self.assertAlmostEqual(r['rival_rate'], 28 / 60)

    def test_reading_branches(self):
        lab = pr.LABEL
        def row(lo_a, lo_b, ca, cb, nc=60, nk=60, un=0.0, dropped=0):
            return pr.decide({'minimax': {'lo': lo_a, 'cand_rate': ca}, 'deepseek': {'lo': lo_b, 'cand_rate': cb}},
                             nc, nk, {'minimax': un, 'deepseek': 0.0}, dropped)
        self.assertEqual(row(0.01, 0.02, 0.25, 0.3)['reading'], 'readers agree with the list')
        self.assertEqual(row(0.01, 0.02, 0.2499, 0.3)['reading'], 'readers agree weakly')
        self.assertEqual(row(0.0, 0.02, 0.5, 0.5)['reading'], 'readers do not agree with the list')
        self.assertEqual(row(0.1, -0.2, 0.5, 0.5)['reading'], 'readers do not agree with the list')
        self.assertEqual(row(0.1, 0.1, 0.5, 0.5, nc=29)['reading'], 'cannot tell at this size')
        self.assertEqual(row(0.1, 0.1, 0.5, 0.5, nk=29)['reading'], 'cannot tell at this size')
        self.assertEqual(row(0.1, 0.1, 0.5, 0.5, un=0.15)['reading'], 'readers agree with the list')
        self.assertEqual(row(0.1, 0.1, 0.5, 0.5, un=0.1501)['reading'], 'instrument unsteady')
        self.assertEqual(row(0.1, 0.1, 0.5, 0.5, dropped=100)['reading'], 'readers agree with the list')
        self.assertEqual(row(0.1, 0.1, 0.5, 0.5, dropped=101)['reading'], 'cannot tell at this size')
        self.assertEqual(row(0.1, 0.1, 0.5, 0.5)['label'], lab)

    def test_summarise_end_to_end(self):
        items, got = _items({'N/candidate': 0.6, 'W/candidate': 0.2, 'N/control': 0.1, 'W/control': 0.05})
        res = pr.summarise(items, got)
        self.assertEqual(res['scores']['N']['reading'], 'readers agree with the list')
        self.assertEqual(res['scores']['N']['name'], 'the neighbour list')
        self.assertEqual(res['scores']['W']['reading'], 'readers agree weakly')
        self.assertEqual(res['scores']['W']['name'], 'the document-wide list')
        lo, hi = res['scores']['N']['readers']['minimax']['difference']['ci95']
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        side = res['beside']
        self.assertEqual(side['both_name_other']['N/candidate'], 36)
        self.assertAlmostEqual(side['kappa']['N/candidate']['kappa'], 1.0)
        self.assertIn('W/candidate', side['by_best_is_neighbour'])
        self.assertIn('upper', side['by_score_half']['N/candidate']['minimax'])

    def test_unsteady_group_marks_score(self):
        items, got = _items({'N/candidate': 0.6, 'W/candidate': 0.6, 'N/control': 0.1, 'W/control': 0.1})
        for it in items[60 * 2:60 * 2 + 10]:   # N/control: 10 of 60 unanswered by deepseek
            got.pop((it['item'], 'deepseek'))
        res = pr.summarise(items, got)
        self.assertEqual(res['scores']['N']['reading'], 'instrument unsteady')
        self.assertEqual(res['scores']['W']['reading'], 'readers agree with the list')


if __name__ == '__main__':
    unittest.main()
