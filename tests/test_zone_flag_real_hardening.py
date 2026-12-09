"""ZP-14 part 1 hardening (R313/A194): worked figures, draws against a known generator, reading boundaries, the
judge job list, the confirmed filename with a draft body, and ``read`` checking the judge plan.

Synthetic data and fake providers only; no provider is called, no key is read, no corpus text is used."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from unittest import mock

from tests.test_zone_flag_real import (HEAD, KEYS, _sec, confirmed_record, format_model, judge_model, label_model,
                                     log_lines, synthetic)

try:
    from experiments import zone_flag_real as zfr
except ImportError:
    zfr = None


class Base(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(zfr, 'experiments.zone_flag_real does not exist')
        self.data = synthetic()
        self.tmp = Path(tempfile.mkdtemp())
        self.out, self.rr = self.tmp / 'out', self.tmp / 'records'


def _seq(doc, key, index, zones, kind='engineering'):
    return {'key': (doc, key), 'doc': doc, 'kind': kind, 'index': index, 'pars': list(range(len(zones))),
            'zones': list(zones)}


def bigger(n_docs=40):
    """Many documents of the three kinds, each with several drawn sections (agreed zones) of mixed order."""
    secs, area_of, drawn, agreed, pop = {}, {}, [], [], {}
    patterns = [['frame', 'grounding', 'findings', 'method', 'reasoning', 'verdict'],
                ['frame', 'method', 'grounding', 'findings', 'verdict'],
                ['frame', 'grounding', 'method', 'findings', 'reasoning'],
                ['grounding', 'frame', 'findings', 'reasoning', 'method', 'verdict'],
                ['frame', 'findings', 'findings', 'reasoning', 'verdict']]
    kinds = ('engineering', 'social-science', 'computing')
    for d in range(n_docs):
        doc = f'doc-{d:03d}'
        area_of[doc] = kinds[d % 3]
        for s in range(3):
            pars = list(range(s * 10, s * 10 + len(patterns[(d + s) % 5])))
            k = (doc, f'z{9 - s}')  # keys sort against text order
            secs[k] = _sec(doc, k[1], s, pars)
            pop[k] = list(pars)
            drawn.append((k, list(pars)))
            agreed += [((k, p), z) for p, z in zip(pars, patterns[(d + s) % 5])]

    def views(keys):
        return {k: {'heading': 'Synthetic heading',
                    'paragraphs': [{'text': f'Synthetic sentence number {p}.', 'par': p} for p in secs[k]['paragraphs']]}
                for k in keys}
    return {'secs': secs, 'pop': pop, 'drawn': drawn, 'zp01_agreed': agreed, 'area_of': area_of,
            'zones': ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict'],
            'rendered': 'Zones (synthetic list)', 'views': views, 'inputs_sha256': {'synthetic': '0' * 64}}


# --- (a) worked figures ---------------------------------------------------------------------------------------------

class TestWorkedFigures(Base):
    def test_kappa_hand_computed(self):
        # stays (S) against move (M), 10 rows where both placed, plus 2 rows with a non-placed answer (dropped):
        #   A=S,B=S: 4   A=M,B=M: 3   A=S,B=M: 2   A=M,B=S: 1
        # po = 7/10; A says S 6/10, B says S 5/10; pe = .6*.5 + .4*.5 = .5; kappa = (.7-.5)/(1-.5) = 0.4
        rows = ([('stays', 'stays')] * 4 + [('earlier', 'later')] * 2 + [('later', 'later')]
                + [('stays', 'earlier')] * 2 + [('later', 'stays')] + [('cannot tell', 'stays'), ('stays', None)])
        got = zfr._kappa(rows)
        self.assertEqual(got['n'], 10)
        self.assertAlmostEqual(got['kappa'], 0.4, places=12)

    @staticmethod
    def _independent_interval(pairs):
        """Resample documents (sorted ids) with all their pairs: 2,000 draws of default_rng(20261219)."""
        docs = sorted({d for d, _, _ in pairs})
        by = {d: [x - y for e, x, y in pairs if e == d] for d in docs}
        rng = np.random.default_rng(20261219)
        vals = []
        for row in rng.integers(0, len(docs), size=(2000, len(docs))):
            v = [t for i in row for t in by[docs[i]]]
            vals.append(sum(v) / len(v))
        return np.percentile(vals, [2.5, 97.5])

    def test_diff_point_and_interval(self):
        # 3 docs, 6 pairs: x (flagged moves) = 1,1,0,1,0,1 -> 4/6; y (control moves) = 0,1,0,0,0,0 -> 1/6
        pairs = [('a', 1, 0), ('a', 1, 1), ('b', 0, 0), ('c', 1, 0), ('c', 0, 0), ('c', 1, 0)]
        got = zfr._diff(pairs)
        self.assertEqual(got['pairs'], 6)
        self.assertEqual(got['documents'], 3)
        self.assertAlmostEqual(got['precision'], 4 / 6, places=12)
        self.assertAlmostEqual(got['base'], 1 / 6, places=12)
        self.assertAlmostEqual(got['diff'], 0.5, places=12)
        lo, hi = self._independent_interval(pairs)
        self.assertAlmostEqual(got['lo'], lo, places=12)
        self.assertAlmostEqual(got['hi'], hi, places=12)
        self.assertLess(got['lo'], got['hi'])
        self.assertEqual(zfr._diff(pairs), got)  # fresh generator per figure

    def test_diff_single_document_zero_width(self):
        got = zfr._diff([('only', 1, 0), ('only', 1, 1), ('only', 0, 0), ('only', 1, 0)])
        self.assertAlmostEqual(got['diff'], 0.5, places=12)
        self.assertEqual((got['lo'], got['hi']), (got['diff'], got['diff']))

    def test_figures_fixed_answers(self):
        it = lambda role, pair, doc='d1', kind='engineering': {'kind': kind, 'role': role, 'pair': pair, 'doc': doc}
        items = [it('flagged', 'e:f0'), it('control', 'e:f0'), it('flagged', 'e:f1'), it('control', 'e:f1'),
                 it('flagged', 'e:f2', 'd2'), it('control', 'e:f2', 'd2'), it('flagged', 'e:f3', 'd2'),
                 it('control', 'e:f3', 'd2'), it('moved', 'e:m0'), it('unmoved', 'e:m0')]
        answers = {0: ('earlier', 'later'), 1: ('stays', 'stays'),         # f0: flagged moves, control not
                   2: ('later', 'later'), 3: ('earlier', 'stays'),         # f1: flagged moves, control not
                   4: ('cannot tell', 'later'), 5: ('later', 'earlier'),   # f2: non-answer; control moves
                   6: (None, None), 7: ('earlier', None),                  # f3: no reply; control unparsed
                   8: ('earlier', 'earlier'), 9: ('stays', 'stays')}
        got = zfr.figures(items, answers)
        # non-answers stay in the denominators: precision 2/4, base 1/4
        self.assertEqual(got['flag']['pairs'], 4)
        self.assertAlmostEqual(got['flag']['precision'], 0.5, places=12)
        self.assertAlmostEqual(got['flag']['base'], 0.25, places=12)
        self.assertAlmostEqual(got['flag']['diff'], 0.25, places=12)
        # kappa over the 5 flag items both placed (0, 1, 2, 3, 5): S/M rows MM, SS, MM, MS, MM
        # po = 4/5; A S 1/5, B S 2/5; pe = .2*.4 + .8*.6 = .56; kappa = .24/.44 = 6/11
        self.assertEqual(got['flag']['n'], 5)
        self.assertAlmostEqual(got['flag']['kappa'], 6 / 11, places=12)
        self.assertEqual((got['instrument']['pairs'], got['instrument']['precision'], got['instrument']['base']),
                         (1, 1.0, 0.0))
        self.assertEqual(got['non_answers'], 3)  # items 4, 6, 7
        self.assertEqual(got['items'], 10)
        self.assertEqual(zfr.figures(items, answers, ('computing',))['items'], 0)


# --- (b) targets against a known generator --------------------------------------------------------------------------

class TestTargetDraw(Base):
    def _many(self, n):
        # each section: 4 agreed, position 2 flagged; keys and docs in sorted order
        seqs = [_seq(f'd{i // 10:03d}', f's{i % 10}', i % 10, ['frame', 'method', 'grounding', 'findings'])
                for i in range(n)]
        return seqs, [[False, False, True, False] for _ in range(n)]

    def test_more_than_150_drawn_by_the_seed(self):
        for k in (0, 2):
            seqs, fl = self._many(173)
            pairs, dropped = zfr.targets(seqs, fl, k)
            rng = np.random.default_rng(20261217 + k)
            pick = sorted(int(i) for i in rng.choice(173, 150, replace=False))
            self.assertEqual(dropped, 0)
            self.assertEqual([(p['doc'], p['index']) for p in pairs], [(seqs[i]['doc'], seqs[i]['index']) for i in pick])
            self.assertEqual(len({tuple(p['target_section']) for p in pairs}), 150)
            # then one integers per control, in target order, from the same generator
            ctl = [[1, 3][int(rng.integers(2))] for _ in pick]
            self.assertEqual([p['control_position'] for p in pairs], ctl)

    def test_at_most_150_all_taken_generator_not_used_for_the_draw(self):
        seqs, fl = self._many(150)
        pairs, _ = zfr.targets(seqs, fl, 1)
        self.assertEqual([p['index'] for p in pairs], [s['index'] for s in seqs])
        rng = np.random.default_rng(20261218)
        self.assertEqual([p['control_position'] for p in pairs], [[1, 3][int(rng.integers(2))] for _ in range(150)])

    def test_controls_own_section_never_flagged_first_or_reused(self):
        seqs = [_seq('a', 'x', 0, ['frame', 'findings', 'method', 'grounding', 'verdict', 'frame']),  # 2,3,5 flagged
                _seq('a', 'y', 1, ['method', 'frame']),  # 2 agreed: its flag is no candidate
                _seq('b', 'z', 0, ['frame', 'grounding', 'findings', 'method'])]  # 3 flagged, controls 1 and 2
        fl = [[False, False, True, True, False, True], [False, True], [False, False, False, True]]
        for k in range(3):
            pairs, dropped = zfr.targets(seqs, fl, k)
            # section x: three targets, two possible controls (1, 4): one dropped
            self.assertEqual(dropped, 1)
            self.assertEqual([(p['doc'], p['position']) for p in pairs[:2]], [('a', 2), ('a', 3)])
            used = set()
            for p in pairs:
                si = [s['key'] for s in seqs].index(tuple(p['control_section']))
                self.assertEqual(p['control_section'], p['target_section'])
                self.assertNotEqual(p['control_position'], 0)
                self.assertFalse(fl[si][p['control_position']])
                self.assertNotIn((si, p['control_position']), used)
                used.add((si, p['control_position']))
            self.assertNotIn(['a', 'y'], [p['target_section'] for p in pairs])


# --- (c) positive control -------------------------------------------------------------------------------------------

class TestPositiveControlDraw(Base):
    def _setup(self, n, big=()):
        seqs, fl, secs = [], [], {}
        for i in range(n):
            key = (f'd{i:03d}', 'q')
            npar = 30 if i in big else 6
            secs[key] = _sec(key[0], 'q', 0, range(npar), fs=5 if i in big else 3)
            agreed = [0, 2, 3, npar - 1] if i in big else [0, 1, 3, 5]
            seqs.append({'key': key, 'doc': key[0], 'kind': 'engineering', 'index': 0, 'pars': agreed,
                         'zones': ['frame', 'grounding', 'method', 'findings']})
            fl.append([False] * 4)
        # never drawable: a flagged section, a section of 3 shown paragraphs
        seqs.insert(3, {'key': ('d003b', 'q'), 'doc': 'd003b', 'kind': 'engineering', 'index': 0,
                        'pars': [0, 1, 2, 3], 'zones': ['findings', 'frame', 'method', 'verdict']})
        fl.insert(3, [False, True, False, False])
        secs[('d003b', 'q')] = _sec('d003b', 'q', 0, range(6))
        seqs.insert(5, {'key': ('d004b', 'q'), 'doc': 'd004b', 'kind': 'engineering', 'index': 0,
                        'pars': [0, 1, 2], 'zones': ['frame', 'method', 'findings']})
        fl.insert(5, [False] * 3)
        secs[('d004b', 'q')] = _sec('d004b', 'q', 0, range(3))
        return seqs, fl, secs

    def test_drawn_before_skips_by_the_seed(self):
        big = set(range(0, 90, 2))  # long sections in two windows: many moves leave the window -> skipped
        for k in (0, 1):
            seqs, fl, secs = self._setup(90, big)
            items, skipped = zfr.positive_control(seqs, fl, secs, k)
            pool = [si for si, s in enumerate(seqs) if s['doc'] not in ('d003b', 'd004b')]
            rng = np.random.default_rng(20261218 + k)
            pick = [pool[j] for j in sorted(int(i) for i in rng.choice(len(pool), 60, replace=False))]
            # independent replay: per drawn section one integers for the paragraph, one for the position
            want, skip = [], 0
            for si in pick:
                s = seqs[si]
                shown = list(secs[s['key']]['paragraphs'])
                cand = [p for p in s['pars'] if shown.index(p) != 0]
                p = cand[int(rng.integers(len(cand)))]
                i = shown.index(p)
                js = [j for j in range(len(shown)) if abs(j - i) >= 2]
                j = js[int(rng.integers(len(js)))]
                if zfr.window_holding(secs[s['key']], zfr.zf.move(shown, i, j), j, i) is None:
                    skip += 1
                    continue
                want.append((s['key'], p, i, j))
            self.assertGreater(skip, 0)
            self.assertEqual(skipped, skip)
            self.assertEqual(len(items) // 2 + skipped, 60)  # skipped sections are not replaced
            moved = [it for it in items if it['role'] == 'moved']
            self.assertEqual([(tuple(m['section']), m['target'], m['old'], m['new']) for m in moved], want)
            for m in moved:
                self.assertNotEqual(m['old'], 0)
                self.assertGreaterEqual(abs(m['new'] - m['old']), 2)
                self.assertEqual(m['shown'].index(m['target']), m['new'])
            self.assertFalse({tuple(it['section']) for it in items} & {('d003b', 'q'), ('d004b', 'q')})

    def test_at_most_60_all_taken(self):
        seqs, fl, secs = self._setup(20)
        items, skipped = zfr.positive_control(seqs, fl, secs, 2)
        self.assertEqual(skipped, 0)
        self.assertEqual([tuple(it['section']) for it in items if it['role'] == 'moved'],
                         [s['key'] for s in seqs if s['doc'] not in ('d003b', 'd004b')])


# --- (d) reading boundaries -----------------------------------------------------------------------------------------

class TestReadingBoundaries(Base):
    good = {'diff': 0.5, 'lo': 0.3, 'hi': 0.7}

    @staticmethod
    def f(**k):
        return dict({'pairs': 100, 'precision': 0.5, 'base': 0.2, 'diff': 0.3, 'lo': 0.1, 'hi': 0.5}, **k)

    def test_boundaries(self):
        R = zfr.READINGS
        rr = zfr.reading_rule
        self.assertNotEqual(rr({'diff': 0.20, 'lo': 0.05, 'hi': 0.3}, self.f()), R[0])
        self.assertNotEqual(rr({'diff': 0.7 - 0.5, 'lo': 0.05, 'hi': 0.3}, self.f()), R[0])  # 0.1999..96 -> 0.2
        self.assertEqual(rr({'diff': 0.19999, 'lo': 0.05, 'hi': 0.3}, self.f()), R[0])
        self.assertNotEqual(rr(self.good, self.f(base=0.70)), R[0])
        self.assertEqual(rr(self.good, self.f(base=0.7000001)), R[0])
        self.assertEqual(rr(self.good, self.f(pairs=60)), R[2])
        self.assertEqual(rr(self.good, self.f(pairs=59)), R[1])
        self.assertEqual(rr(self.good, self.f(precision=0.30, lo=0.01)), R[2])
        self.assertEqual(rr(self.good, self.f(precision=0.1 + 0.2, lo=0.01)), R[2])  # 0.30000000000000004
        self.assertEqual(rr(self.good, self.f(precision=0.10, diff=0.05, lo=-0.05, hi=0.15)), R[4])
        self.assertEqual(rr(self.good, self.f(precision=0.0999, diff=0.05, lo=-0.05, hi=0.15)), R[3])
        self.assertEqual(rr(self.good, self.f(diff=0.0, lo=-0.1, hi=0.1)), R[3])
        self.assertEqual(rr(self.good, self.f(diff=0.0, lo=0.0, hi=0.0, precision=0.5)), R[3])
        self.assertEqual(rr(self.good, self.f(lo=0.0, diff=0.2)), R[4])  # interval not wholly over 0


# --- (e) the judge job list -----------------------------------------------------------------------------------------

class TestJudgeListBlind(Base):
    def test_role_not_recoverable(self):
        data = bigger()
        items, _ = zfr.judge_items(data, dict(data['zp01_agreed']))
        self.assertGreater(len(items), 100)
        # position: exactly the default_rng(20261220) permutation of the per-kind list (pairs flagged, control, then
        # positive moved, unmoved). Fails if the list is left in build order, sorted, or shuffled with another seed.
        plan = zfr.kind_plan(data, dict(data['zp01_agreed']))
        pre = []
        for kind in zfr.KINDS:
            for pr in plan[kind]['pairs']:
                pre += [('flagged', pr['target']), ('control', pr['control'])]
            pre += [(it['role'], it['target']) for it in plan[kind]['positive']]
        perm = np.random.default_rng(20261220).permutation(len(pre))
        self.assertEqual([(it['role'], it['target']) for it in items], [pre[int(i)] for i in perm])
        # key and job fields: fail if any job field other than the item number varies with the item, or names a role
        jobs = zfr.judge_jobs(items)
        for j in jobs:
            n = j[3][0]
            self.assertEqual(j, (f'zj:{j[1]}:{n:05d}', j[1], 'judge', (n,), (0, 1)))
        # the prompt (the only text sent): fails if it differs for two items with the same section, window and target
        views = data['views']({tuple(it['section']) for it in items})
        seen = {}
        for it in items:
            text = zfr.item_prompt(views[tuple(it['section'])], it)
            key = (tuple(it['section']), tuple(it['window']), it['target'])
            self.assertEqual(seen.setdefault(key, text), text)
            for w in ('flag', 'control', 'moved', 'unmoved', 'zone', 'engineering', 'computing', 'social'):
                self.assertNotIn(w, text.lower())


# --- (f) confirmed filename, draft body -----------------------------------------------------------------------------

class TestDraftBodyAtConfirmedName(Base):
    def test_refused_by_all(self):
        draft = json.loads((zfr.HERE / 'preregistration' / 'zone_flag_real.draft.json').read_text(encoding='utf-8'))
        self.assertNotIn('confirmed_by', draft)
        self.rr.mkdir(parents=True)
        (self.rr / 'zone_flag_real.json').write_text(json.dumps(draft), encoding='utf-8')
        for cmd in (lambda: zfr.freeze(None, self.out, record_root=self.rr, data=self.data),
                    lambda: zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model),
                    lambda: zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=judge_model),
                    lambda: zfr.read(None, self.out, record_root=self.rr, data=self.data)):
            with self.assertRaises(SystemExit) as cm:
                cmd()
            self.assertIn('refused', str(cm.exception))
        self.assertFalse(self.out.exists())


# --- (g) read checks the judge plan; item_prompt placeholders -------------------------------------------------------

class TestReadChecksPlan(Base):
    def _judged(self):
        confirmed_record(self.rr, self.data)
        for patch in (mock.patch.dict('os.environ', KEYS), mock.patch.object(zfr, '_git_state', return_value=(HEAD, False))):
            patch.start()
            self.addCleanup(patch.stop)
        zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        zfr.format_check(None, self.out, record_root=self.rr, model_factory=format_model())  # A195: before label
        zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model)
        zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=judge_model)

    def test_read_refuses_outcome_for_a_job_not_in_the_plan(self):
        self._judged()
        n = len(json.loads((self.out / 'judge_plan.json').read_text(encoding='utf-8'))['items'])
        with (self.out / 'judge' / 'first.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps({'event': 'outcome', 'key': f'zj:minimax:{n:05d}', 'provider': 'minimax',
                                 'task': 'judge', 'section': [n], 'chunk': [0, 1], 'labels': ['later'],
                                 'attempts': 1}) + '\n')
        with self.assertRaises(SystemExit) as cm:
            zfr.read(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn('stopped', str(cm.exception))
        self.assertFalse((self.out / 'results.json').exists())

    def test_read_refuses_a_plan_that_differs_from_the_rebuilt_one(self):
        self._judged()
        path = self.out / 'judge_plan.json'
        plan = json.loads(path.read_text(encoding='utf-8'))
        plan['items'][0]['doc'] = 'another-document'  # still readable: only the rebuilt-plan check can catch it
        path.write_text(json.dumps(plan), encoding='utf-8')
        with self.assertRaises(SystemExit) as cm:
            zfr.read(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn('stopped', str(cm.exception))
        self.assertFalse((self.out / 'results.json').exists())

    def test_read_accepts_the_true_plan(self):
        self._judged()
        res = zfr.read(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn(res['reading'], zfr.READINGS)
        self.assertTrue(log_lines(self.out / 'judge' / 'first.jsonl'))


def _old_item_prompt(view, item):
    """The prompt as built at base debd907 (``{section}`` filled first, then ``{number}``)."""
    text = {q['par']: q['text'] for q in view['paragraphs'] if q.get('par') is not None}
    lines = [f'Heading: {" ".join(str(view.get("heading") or "(none)").split())}', '']
    lines += [f'{n}. {" ".join(text[p].split())}\n' for n, p in enumerate(item['window'], 1)]
    number = item['window'].index(item['target']) + 1
    return zfr.JUDGE_PROMPT.replace('{section}', '\n'.join(lines).rstrip()).replace('{number}', str(number))


class TestItemPromptPlaceholders(Base):
    def test_literal_braces_left_as_they_are(self):
        view = {'heading': 'About {section} and {number}',
                'paragraphs': [{'par': 0, 'text': 'First.'}, {'par': 1, 'text': 'See {number} and {section} here.'},
                               {'par': 2, 'text': 'Third.'}]}
        got = zfr.item_prompt(view, {'window': [0, 1, 2], 'target': 2})
        self.assertIn('Heading: About {section} and {number}', got)
        self.assertIn('2. See {number} and {section} here.', got)
        self.assertIn('Look at paragraph 3. Would a careful editor leave paragraph 3 where', got)
        self.assertEqual(got.count('{'), 4)

    def test_ordinary_input_byte_identical(self):
        data = bigger(9)
        items, _ = zfr.judge_items(data, dict(data['zp01_agreed']))
        views = data['views']({tuple(it['section']) for it in items})
        for it in items:
            v = views[tuple(it['section'])]
            self.assertEqual(zfr.item_prompt(v, it).encode(), _old_item_prompt(v, it).encode())


if __name__ == '__main__':
    unittest.main()
