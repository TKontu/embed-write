"""ZP-01 part 1: the zone probe harness. Synthetic data only, fixed seeds, a fake provider; no corpus text, no
network, no provider call."""
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import moves_zones as mz
from experiments import zone_probe as zp
from experiments.moves_paragraphs import sources_manifest
from service.review_placement import eligible_flags

LONG = ' '.join(['Words of a plain body paragraph that runs on'] * 6)  # 54 words, no digit, no URL
OK = f'This paragraph opens well. {LONG}.'
ZONES = ['z1', 'z2', 'z3', 'z4', 'z5', 'z6', 'other']


def _rows(doc, key, sizes, index=1, first=0):
    """Membership rows: one section, paragraphs numbered from ``first`` with the given frame sizes."""
    out = []
    for p, size in enumerate(sizes):
        for o in range(size):
            out.append({'sentence_id': f'{doc}:{key}:{p}:{o}', 'doc_id': doc, 'section_key': f'{doc}#{key}',
                        'paragraph': first + p, 'ordinal': o, 'paragraph_size_frame': size,
                        'paragraph_size_source': size, 'source_section_index': index, 'source_section_path': []})
    return out


def _secs(*parts):
    rows = [r for p in parts for r in p]
    return mz.sections_of(rows)


class PopulationTest(unittest.TestCase):
    def test_three_frame_sentences_filter_and_spent_sections(self):
        secs = _secs(_rows('d1', 'a', [3, 2, 4, 3], first=0), _rows('d1', 'b', [3, 3], index=2, first=4),
                     _rows('d2', 'a', [5, 3], first=0))
        flags = {'d1': [True, True, True, False, True, True], 'd2': [True, True]}
        spent = {('d2', 'd2#a')}
        pop, counts = zp.build_population(secs, spent, lambda d: flags[d])
        self.assertEqual(pop[('d1', 'd1#a')], [0, 2])  # 2 sentences out; paragraph 3 fails the filter
        self.assertEqual(pop[('d1', 'd1#b')], [4, 5])
        self.assertNotIn(('d2', 'd2#a'), pop)
        self.assertEqual(counts['population_paragraphs'], 4)
        self.assertEqual(counts['paragraphs_under_3_frame_sentences'], 1)
        self.assertEqual(counts['paragraphs_failing_the_filter'], 1)
        self.assertEqual(counts['paragraphs_in_spent_sections'], 2)

    def test_each_filter_clause_leaves_a_paragraph_out(self):
        bad = {'short': 'This paragraph is short.',
               'lowercase start': f'this paragraph opens in lowercase. {LONG}.',
               'no sentence end': f'This paragraph never ends. {LONG}',
               'url': f'This paragraph has a link http://x.org in it. {LONG}.',
               'digits': 'This paragraph ' + ' '.join(['12 34'] * 30) + f' {LONG}.',
               'list marker': f'1. This paragraph is a list item. {LONG}.'}
        for name, text in bad.items():
            paras = [(None, 'H', 1, OK), (None, 'H', 1, text), (None, 'H', 1, OK)]
            secs = _secs(_rows('d', 'a', [3, 3, 3]))
            pop, _ = zp.build_population(secs, set(), lambda d: eligible_flags(paras))
            self.assertEqual(pop[('d', 'd#a')], [0, 2] if name != 'no sentence end' else [0], name)
        # the guard: a paragraph after one without sentence punctuation is out (shown by 'no sentence end' above)

    def test_paragraph_beyond_the_source_stops(self):
        secs = _secs(_rows('d', 'a', [3, 3]))
        with self.assertRaises(SystemExit):
            zp.build_population(secs, set(), lambda d: [True])

    def test_count_stop(self):
        zp.check_population({'population_paragraphs': 10}, {'population_paragraphs': 10})
        with self.assertRaises(SystemExit) as cm:
            zp.check_population({'population_paragraphs': 11}, {'population_paragraphs': 10})
        self.assertIn('stopped', str(cm.exception))
        with self.assertRaises(SystemExit):
            zp.check_population({'population_paragraphs': 10}, {})


def _pop(n_docs=30, seed=0):
    rng = np.random.default_rng(seed)
    pop, area = {}, {}
    for d in range(n_docs):
        doc = f'd{d:02d}'
        area[doc] = ['engineering', 'biology', 'essays'][d % 3]
        for s in range(int(rng.integers(1, 6))):
            pop[(doc, f'{doc}#s{s}')] = list(range(10 * s, 10 * s + int(rng.integers(1, 9))))
    if True:  # one very large document
        pop[('d00', 'd00#big')] = list(range(100, 160))
    return pop, area


class HalvesAndDrawTest(unittest.TestCase):
    def test_no_document_in_both_halves_and_balanced(self):
        pop, area = _pop()
        counts = zp.doc_counts(pop, cap=20)
        h = zp.deal_halves(counts, area)
        self.assertEqual(set(h), set(counts))
        self.assertTrue(set(h.values()) <= {0, 1})
        tot = [sum(c for d, c in counts.items() if h[d] == k) for k in (0, 1)]
        self.assertLessEqual(abs(tot[0] - tot[1]), max(counts.values()))
        for a in set(area.values()):
            n = [sum(c for d, c in counts.items() if area[d] == a and h[d] == k) for k in (0, 1)]
            self.assertLessEqual(abs(n[0] - n[1]), max(c for d, c in counts.items() if area[d] == a))
        self.assertEqual(h, zp.deal_halves(counts, area))

    def test_per_document_cap_and_same_seed_same_draw(self):
        pop, _ = _pop()
        d1 = zp.draw(pop, cap=12, target=150)
        per_doc = {}
        for k, pars in d1:
            per_doc[k[0]] = per_doc.get(k[0], 0) + len(pars)
            self.assertEqual(pars, pop[k])  # whole sections
        self.assertLessEqual(max(per_doc.values()), 12)
        self.assertLessEqual(sum(per_doc.values()), 150)
        self.assertEqual(d1, zp.draw(pop, cap=12, target=150))
        self.assertNotEqual(d1, zp.draw(pop, cap=12, target=150, seed=99))
        self.assertEqual(len({k for k, _ in d1}), len(d1))  # a section once

    def test_draw_order_and_first_400(self):
        pop, _ = _pop(60)
        d = zp.draw(pop, cap=30, target=1000)
        order = zp.draw_order(d)
        self.assertEqual(len(order), sum(len(p) for _, p in d))
        self.assertEqual(order[0], (d[0][0], d[0][1][0]))


class WindowTest(unittest.TestCase):
    def test_short_section_whole_long_section_windows(self):
        sec = _secs(_rows('d', 'a', [10, 10, 10, 10]))[('d', 'd#a')]
        w = zp.windows(sec, [0, 3])
        self.assertEqual(len(w), 1)
        sec = _secs(_rows('d', 'a', [20, 15, 10, 30, 45, 5]))[('d', 'd#a')]
        w = zp.windows(sec, [0, 2, 4, 5])
        self.assertEqual([x['pars'] for x in w], [[0, 1], [2, 3], [4], [5]])
        self.assertEqual([x['drawn'] for x in w], [[0], [2], [4], [5]])
        self.assertTrue(all(sum(sec['frame_size'][p] for p in x['pars']) <= 40 or len(x['pars']) == 1 for x in w))

    def test_planned_calls(self):
        wins = [{'drawn': list(range(13))}, {'drawn': [1, 2]}]
        got = zp.planned_calls(wins)
        self.assertEqual(got['minimax'], 3 + 1)
        self.assertEqual(got['deepseek'], 2 + 1)
        self.assertEqual(got['smoke'], 2)
        self.assertEqual(got['total'], 4 + 3 + 2)

    def test_only_drawn_paragraphs_are_numbered(self):
        view = {'heading': 'H', 'paragraphs': [
            {'text': 'Alpha one. Alpha two. Alpha three.', 'frame': ['Alpha one.', 'Alpha two.', 'Alpha three.'],
             'par': 0},
            {'text': 'Beta one. Beta two. Beta three.', 'frame': ['Beta one.', 'Beta two.', 'Beta three.'],
             'par': 1},
            {'text': 'Gamma context.', 'frame': [], 'par': None},
            {'text': 'Delta one. Delta two. Delta three.', 'frame': ['Delta one.', 'Delta two.', 'Delta three.'],
             'par': 2}]}
        text = zp.render_window(view, {'pars': [0, 1, 2], 'drawn': [1, 2]}, (0, 2))
        self.assertIn('1. Beta one.', text)
        self.assertIn('2. Delta one.', text)
        alpha = [line for line in text.splitlines() if 'Alpha' in line]
        self.assertEqual(len(alpha), 1)
        self.assertFalse(alpha[0][0].isdigit())
        self.assertIn('Gamma context.', text)
        self.assertFalse(any(line.startswith('3.') for line in text.splitlines()))
        cut = zp.render_window(view, {'pars': [2], 'drawn': [2]}, (0, 1))
        self.assertNotIn('Alpha', cut)
        self.assertNotIn('Beta', cut)


class Fake:
    """A fake reader: answers every numbered paragraph with ``pick(provider, i)``, ``i`` read from the paragraph's
    synthetic text ``P<s>x<i>``, so both readers label the same paragraph alike whatever their chunks."""

    def __init__(self, pick, provider):
        self.pick, self.provider, self.prompts, self.last_failure_meta = pick, provider, [], None

    def __call__(self, prompt):
        self.prompts.append(prompt)
        got = re.findall(r'^(\d+)\. P\d+x(\d+) ', prompt, re.M)
        return '\n'.join(f'{n}: {self.pick(self.provider, int(i))}' for n, i in got)


class LabellingTest(unittest.TestCase):
    def _setup(self, n_sections=60):
        views, wins, order = {}, [], []
        for s in range(n_sections):
            key = ('d%02d' % (s % 20), 'k%d' % s)
            views[key] = {'heading': 'H', 'paragraphs': [
                {'text': f'P{s}x{i} one. P{s}x{i} two. P{s}x{i} three.',
                 'frame': [f'P{s}x{i} one.', f'P{s}x{i} two.', f'P{s}x{i} three.'], 'par': i} for i in range(10)]}
            wins.append((key, 0, {'pars': list(range(10)), 'drawn': list(range(10))}))
            order += [(key, i) for i in range(10)]
        return views, wins, order

    def _run(self, pick, cap=10000):
        views, wins, order = self._setup()
        made = []

        def factory(p):
            f = Fake(pick, p)
            made.append(f)
            return f
        with tempfile.TemporaryDirectory() as t:
            got = zp.labelling(Path(t), views, wins, order, ZONES, mz.CallCounter(cap), model_factory=factory,
                               sleep=lambda s: None)
            labels = zp.collect_labels(Path(t), wins)
        return got, labels, made

    def test_readers_agree_runs_to_the_end(self):
        got, labels, _ = self._run(lambda p, i: ZONES[i % 7])
        self.assertFalse(got['early']['early_stop'])
        self.assertFalse(got['early']['unsteady'])
        self.assertTrue(got['completed'])
        self.assertEqual(len(labels['minimax']), 600)

    def test_early_stop_sends_nothing_after_the_first_400(self):
        got, labels, made = self._run(lambda p, i: ZONES[i % 7] if p == 'minimax' else ZONES[(i * 3 + 1) % 7])
        self.assertTrue(got['early']['early_stop'])
        self.assertFalse(got['completed'])
        self.assertEqual(got['reading'], 'readers do not agree on eligible paragraphs')
        sent = {k for k, v in labels['minimax'].items() if v is not None}
        self.assertTrue(len(sent) <= 400 + 5)  # whole calls: only chunks touching the first 400

    def test_unanswered_reader_is_instrument_unsteady_at_400(self):
        got, _, _ = self._run(lambda p, i: (ZONES[i % 7] if p == 'minimax' else 'not a zone'))
        self.assertTrue(got['early']['unsteady'])
        self.assertEqual(got['reading'], 'instrument unsteady')
        self.assertFalse(got['completed'])

    def test_every_attempt_counts_against_the_cap(self):
        got, _, _ = self._run(lambda p, i: 'not a zone', cap=7)
        self.assertEqual(got['calls_total'], 7)


class AgreedTest(unittest.TestCase):
    def test_agreed_only(self):
        a = ['z1', None, 'z2', 'z3', 'other']
        b = ['z1', 'z1', None, 'z4', 'other']
        self.assertEqual(zp.agreed_only(a, b), [(0, 'z1'), (4, 'other')])

    def test_first_checkpoint(self):
        a = ['z1'] * 200 + ['z2'] * 200
        b = list(a)
        c = zp.first_checkpoint(a, b)
        self.assertFalse(c['early_stop'])
        self.assertAlmostEqual(c['kz'], 1.0)
        b = [None] * 41 + a[41:]
        self.assertTrue(zp.first_checkpoint(a, b)['unsteady'])
        b = [None] * 40 + a[40:]
        self.assertFalse(zp.first_checkpoint(a, b)['unsteady'])


def _items(signal, n_docs=40, per_doc=40, seed=3):
    """Planted items: ``signal`` 'vectors' (B carries the zone), 'position' (only arm A's position does) or 'noise'."""
    rng = np.random.default_rng(seed)
    items, B = [], []
    for d in range(n_docs):
        for i in range(per_doc):
            z = int(rng.integers(0, 7))
            pos = z if signal == 'position' else int(rng.integers(0, 10))
            items.append({'doc': f'd{d:02d}', 'half': d % 2, 'area': ['engineering', 'biology'][d % 4 // 2],
                          'label': ZONES[z], 'par_third': int(rng.integers(0, 3)), 'doc_bin': pos,
                          'heading': 'introduction' if rng.random() < 0.5 else 'method', 'frame_n': 3 + i % 3,
                          'words': int(rng.integers(40, 200)), 'order': d * per_doc + i})
            v = rng.normal(size=8)
            if signal == 'vectors':
                v[z] += 4.0
            B.append(v)
    B = np.array(B)
    noise = lambda k: rng.normal(size=(len(items), k))  # noqa: E731
    arms = {'B': B, 'C': noise(8), 'D': np.hstack([B, noise(4)]), 'E': noise(5)}
    return items, arms


class ProbeTest(unittest.TestCase):
    def test_planted_vectors_recovered(self):
        items, arms = _items('vectors')
        res = zp.probe_reading(items, arms, ZONES, draws=200)
        self.assertEqual(res['reading']['reading'], 'zones recovered from the vectors')
        for h in res['directions']:
            self.assertIn(h['best'], ('B', 'D'))

    def test_planted_position_not_recovered_with_A_ahead(self):
        items, arms = _items('position')
        res = zp.probe_reading(items, arms, ZONES, draws=200)
        self.assertEqual(res['reading']['reading'], 'zones not recovered from the vectors')
        for h in res['directions']:
            self.assertGreater(h['arms']['A']['kappa'], h['arms'][h['best']]['kappa'])

    def test_noise_gives_the_kill(self):
        items, arms = _items('noise')
        res = zp.probe_reading(items, arms, ZONES, draws=200)
        self.assertEqual(res['reading']['reading'], 'zones not recovered from the vectors')

    def test_best_arm_chosen_without_the_test_half(self):
        items, arms = _items('vectors')
        res = zp.probe_reading(items, arms, ZONES, draws=50)
        scrambled = [dict(it) for it in items]
        rng = np.random.default_rng(1)
        for it in scrambled:
            if it['half'] == 1:
                it['label'] = ZONES[int(rng.integers(0, 7))]
        arms2 = {k: v.copy() for k, v in arms.items()}
        test = np.array([it['half'] == 1 for it in items])
        for k in ('B', 'C', 'D'):
            arms2[k][test] = rng.normal(size=(int(test.sum()), arms2[k].shape[1]))
        res2 = zp.probe_reading(scrambled, arms2, ZONES, draws=50)
        self.assertEqual(res['directions'][0]['best'], res2['directions'][0]['best'])
        self.assertEqual(res['directions'][0]['selection'], res2['directions'][0]['selection'])

    def test_choose_best_refuses_test_half_rows(self):
        items, arms = _items('vectors', n_docs=10, per_doc=10)
        with self.assertRaises(ValueError):
            zp.choose_best(items, arms, ZONES, train_half=0)

    def test_tie_rule(self):
        self.assertEqual(zp.tie_break({'B': 0.3, 'C': 0.3, 'D': 0.3}), 'B')
        self.assertEqual(zp.tie_break({'B': 0.2, 'C': 0.3, 'D': 0.3}), 'C')
        self.assertEqual(zp.tie_break({'B': 0.2, 'C': 0.1, 'D': 0.3}), 'D')

    def test_learning_curve_sizes(self):
        self.assertEqual(zp.curve_sizes(800), [125, 250, 500, 800])
        self.assertEqual(zp.curve_sizes(1200), [125, 250, 500, 1000, 1200])
        self.assertEqual(zp.curve_sizes(1000), [125, 250, 500, 1000])
        self.assertEqual(zp.curve_sizes(300), [125, 250, 300])

    def test_engineering_split_partitions_the_test_half(self):
        eng, rest = zp.engineering_split(['engineering', 'biology', 'engineering', 'essays'])
        self.assertEqual(eng.tolist(), [True, False, True, False])
        self.assertTrue((eng ^ rest).all())

    def test_connectives(self):
        v = zp.connective_counts('However, the test failed. As a result we stopped; however it ran.',
                                 ['however', 'as a result', 'because'])
        self.assertEqual(v, [2, 1, 0])


def _f(best, a, lo, n=2000, best2=None, a2=None, lo2=None, **kw):
    h1 = {'best_kappa': best, 'a_kappa': a, 'diff_ci': [lo, 0.5], 'best_ci': [best - 0.05, best + 0.05]}
    h2 = {'best_kappa': best if best2 is None else best2, 'a_kappa': a if a2 is None else a2,
          'diff_ci': [lo if lo2 is None else lo2, 0.5],
          'best_ci': [(best if best2 is None else best2) - 0.05, 0.9]}
    return {'agreed_total': n, 'unsteady_first': False, 'unsteady_end': False, 'early_kz': 0.6,
            'halves': [h1, h2], **kw}


class ReadingRuleTest(unittest.TestCase):
    def r(self, f):
        return zp.reading_rule(f)

    def test_pass_at_boundaries_in_both_halves(self):
        self.assertEqual(self.r(_f(0.40, 0.30, 0.02))['reading'], 'zones recovered from the vectors')
        self.assertNotEqual(self.r(_f(0.40, 0.30, 0.02, best2=0.3999))['reading'],
                            'zones recovered from the vectors')
        self.assertNotEqual(self.r(_f(0.40, 0.3001, 0.02))['reading'], 'zones recovered from the vectors')
        self.assertNotEqual(self.r(_f(0.40, 0.30, 0.02, a2=0.3001))['reading'], 'zones recovered from the vectors')

    def test_kill_at_boundaries(self):
        self.assertEqual(self.r(_f(0.2499, 0.2, 0.01))['reading'], 'zones not recovered from the vectors')
        self.assertEqual(self.r(_f(0.25, 0.2, 0.01))['reading'], 'cannot tell at this size')
        self.assertEqual(self.r(_f(0.30, 0.25, 0.0))['reading'], 'zones not recovered from the vectors')
        self.assertEqual(self.r(_f(0.30, 0.25, 0.001))['reading'], 'cannot tell at this size')
        self.assertEqual(self.r(_f(0.30, 0.25, 0.0, n=1500))['reading'], 'zones not recovered from the vectors')

    def test_under_1500_never_kills(self):
        self.assertEqual(self.r(_f(0.0, 0.2, -0.3, n=1499))['reading'], 'cannot tell at this size')

    def test_one_half_killed_cannot_tell(self):
        self.assertEqual(self.r(_f(0.10, 0.05, 0.01, best2=0.35, a2=0.1, lo2=0.05))['reading'],
                         'cannot tell at this size')

    def test_pass_with_interval_including_zero(self):
        got = self.r(_f(0.45, 0.30, -0.01))
        self.assertEqual(got['reading'], 'zones recovered from the vectors')
        self.assertIn('interval of the difference to A includes 0', got['labels'])

    def test_pass_low_end_under_the_bar_is_labelled(self):
        got = self.r(_f(0.42, 0.30, 0.02))
        self.assertIn('low end of the best embedding arm under 0.40', ' '.join(got['labels']))

    def test_early_stop_at_0499_and_050(self):
        self.assertEqual(self.r(_f(0.5, 0.1, 0.2, early_kz=0.499))['reading'],
                         'readers do not agree on eligible paragraphs')
        self.assertEqual(self.r(_f(0.5, 0.1, 0.2, early_kz=0.50))['reading'], 'zones recovered from the vectors')

    def test_unsteady_first_and_early_stop_is_not_unsteady(self):
        self.assertEqual(self.r(_f(0.5, 0.1, 0.2, unsteady_first=True, early_kz=0.3))['reading'],
                         'instrument unsteady')
        self.assertEqual(self.r(_f(0.5, 0.1, 0.2, unsteady_end=True))['reading'], 'instrument unsteady')
        self.assertEqual(self.r(_f(0.5, 0.1, 0.2, early_kz=0.3))['reading'],
                         'readers do not agree on eligible paragraphs')

    def test_always_labelled(self):
        self.assertIn(zp.ALWAYS, self.r(_f(0.5, 0.1, 0.2))['labels'])


def _world(t: Path, count=None):
    """A private-data stand-in: membership, frame, vectors, two spent-section freezes, the zone file and its freeze,
    a converted folder and EP-52 entries, each hashed into a draft record."""
    rows = []
    for d in range(4):
        for s in range(3):
            rows += _rows(f'doc{d}.md', f's{s}', [3, 4, 3], index=s + 1, first=3 * s)
    (t / 'membership.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    frame = [{'sentence_id': r['sentence_id'], 'doc_id': r['doc_id'], 'area': 'engineering',
              'text': 'Frame sentence %d.' % j, 'pos': j % 27 / 27} for j, r in enumerate(rows)]
    (t / 'frame.jsonl').write_text('\n'.join(json.dumps(r) for r in frame) + '\n')
    np.save(t / 'vectors.npy', np.zeros((len(rows), 4), np.float32))
    spent = {'development': [['doc0.md', 'doc0.md#s0']], 'main': [['doc1.md', 'doc1.md#s0']],
             'reread': [['doc1.md', 'doc1.md#s0']]}
    (t / 'mv10.json').write_text(json.dumps(spent))
    (t / 'mv16.json').write_text(json.dumps({**spent, 'main': [['doc2.md', 'doc2.md#s0']]}))
    zfile = json.loads((zp.REPO / 'docs/discovery/moves-zones-zone-file-r313.json').read_text())
    (t / 'zones.json').write_text(json.dumps(zfile))
    rendered = mz.render_zones(zfile)
    (t / 'zones_freeze.json').write_text(json.dumps({
        'zone_sha256': ec.sha256(t / 'zones.json'), 'zones': mz.validate_zone_file(zfile), 'rendered': rendered,
        'prompt_zone': mz.PROMPT_ZONE.replace('{zones}', rendered)}))
    conv = t / 'conv'
    conv.mkdir()
    for d in range(4):
        (conv / f'doc{d}.md').write_text(''.join(
            f'# Heading {s}\n\n' + ''.join(f'Para {s}{p} one. Para {s}{p} two.\n\n' for p in range(3))
            for s in range(3)))
    files = {'frame.jsonl': 'frame.jsonl', 'vectors': 'vectors.npy', 'membership': 'membership.jsonl',
             'mv10_freeze': 'mv10.json', 'mv16_freeze': 'mv16.json', 'zones_freeze': 'zones_freeze.json'}
    inputs = {k: {'path': str(t / v), 'base': 'absolute', 'sha256': ec.sha256(t / v)} for k, v in files.items()}
    inputs['zone_file'] = {'path': str(t / 'zones.json'), 'base': 'absolute', 'sha256': ec.sha256(t / 'zones.json')}
    inputs['converted_sources'] = {'path': str(conv), 'base': 'absolute', 'files': 4,
                                   'manifest_sha256': sources_manifest(conv)}
    rec = {'gate': 'zone_probe', 'status': 'draft', 'inputs': inputs,
           'rules': {'population': {'count': {'population_paragraphs': count}},
                     'draw': {'per_document_cap': 4, 'target': 12},
                     'arms': {'E': {'connectives': {'contrast': ['however']}}},
                     'calls': {'max': 100, 'planned_first_attempts': None},
                     'rivals': {'ep52_scores': {'files': {
                         'units': {'path': str(t / 'frame.jsonl'), 'base': 'absolute',
                                   'sha256': ec.sha256(t / 'frame.jsonl')},
                         'code at promotion': {'experiments/moves_zones.py': ec.sha256(zp.HERE / 'moves_zones.py')}
                     }}}}}
    return rec


class FreezeTest(unittest.TestCase):
    def test_counts_only_writes_nothing_and_counts(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            rec = _world(t, count=27)
            (t / 'draft.json').write_text(json.dumps(rec))
            got = zp.count(t, t / 'draft.json', flags_of=lambda d: [True] * 9)
            # 12 sections of 3 paragraphs; 3 spent sections (doc0#s0, doc1#s0, doc2#s0)
            self.assertEqual(got['population']['population_paragraphs'], 27)
            out = t / 'out'
            got = zp.freeze(t, out, record_file=t / 'draft.json', write=False, flags_of=lambda d: [True] * 9)
            self.assertFalse(out.exists())
            self.assertLessEqual(got['summary']['drawn_paragraphs'], 12)
            self.assertGreater(got['planned_first_attempts']['total'], 0)

    def test_count_stop_and_a_second_freeze_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            rec = _world(t, count=26)
            (t / 'draft.json').write_text(json.dumps(rec))
            with self.assertRaises(SystemExit) as cm:
                zp.freeze(t, t / 'out', record_file=t / 'draft.json', write=False, flags_of=lambda d: [True] * 9)
            self.assertIn('stopped', str(cm.exception))
            rec = _world(Path(tempfile.mkdtemp(dir=t)), count=27)
            plan = zp.freeze(t, t / 'o', record=rec, write=False, flags_of=lambda d: [True] * 9)
            rec['rules']['calls']['planned_first_attempts'] = plan['planned_first_attempts']['total']
            with self.assertRaises(SystemExit):  # an unconfirmed record writes nothing
                zp.freeze(t, t / 'o', record=rec, write=True, flags_of=lambda d: [True] * 9)
            rec['confirmed_by'] = 'synthetic test record'
            zp.freeze(t, t / 'o', record=rec, write=True, flags_of=lambda d: [True] * 9)
            self.assertTrue((t / 'o' / 'freeze.json').exists())
            with self.assertRaises(SystemExit) as cm:
                zp.freeze(t, t / 'o', record=rec, write=True, flags_of=lambda d: [True] * 9)
            self.assertIn('one freeze only', str(cm.exception))

    def test_a_changed_input_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            rec = _world(t, count=27)
            (t / 'mv16.json').write_text('{}')
            with self.assertRaises(SystemExit):
                zp.freeze(t, t / 'o', record=rec, write=False, flags_of=lambda d: [True] * 9)

    def test_a_draft_cannot_write(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            rec = _world(t, count=27)
            (t / 'draft.json').write_text(json.dumps(rec))
            with self.assertRaises(SystemExit):
                zp.freeze(t, t / 'o', record_file=t / 'draft.json', write=True, flags_of=lambda d: [True] * 9)


class _Emb:
    def embed(self, texts, level):
        from types import SimpleNamespace
        return [SimpleNamespace(values=tuple(float(len(t) % (k + 2)) for k in range(4))) for t in texts]


class StagesTest(unittest.TestCase):
    def test_freeze_smoke_label_read_with_a_fake_provider(self):
        names = mz.validate_zone_file(json.loads((zp.REPO / 'docs/discovery/moves-zones-zone-file-r313.json')
                                                 .read_text()))

        def factory(provider):
            def call(prompt):
                items = prompt.split('Heading:')[-1]
                got = re.findall(r'^(\d+)\. Para (\d)(\d) ', items, re.M)
                return '\n'.join(f'{n}: {names[(int(a) * 3 + int(b)) % len(names)]}' for n, a, b in got)
            call.last_failure_meta = None
            return call
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            rec = _world(t, count=27)
            rec.update(threshold='t', metric='m', confirmed_by='synthetic test record',
                       confirmed_at='2026-12-07T00:00:00Z')
            plan = zp.freeze(t, t / 'o', record=rec, write=False, flags_of=lambda d: [True] * 9)
            rec['rules']['calls']['planned_first_attempts'] = plan['planned_first_attempts']['total']
            rr = t / 'records'
            rr.mkdir()
            (rr / 'zone_probe.json').write_text(json.dumps(rec))
            out = t / 'out'
            zp.freeze(t, out, write=True, flags_of=lambda d: [True] * 9, record_root=rr)
            with self.assertRaises(SystemExit):
                zp.label_stage(t, out, rr, model_factory=factory)  # no smoke yet
            self.assertTrue(zp.smoke_stage(t, out, rr, model_factory=factory)['passed'])
            got = zp.label_stage(t, out, rr, model_factory=factory)
            self.assertTrue(got['completed'])
            self.assertLessEqual(zp.calls_so_far(out), rec['rules']['calls']['max'])
            res = zp.read_stage(t, out, rr, embedder=_Emb(), draws=20,
                                ep52=lambda ids: ({i: [0.1, 0.2, 0.3, 0.4] for i in ids}, {'scored': len(ids)}))
            self.assertEqual(res['agreed_labels'], 12)
            self.assertEqual(res['reading']['reading'], 'cannot tell at this size')
            self.assertTrue((out / 'results.json').exists())
            self.assertEqual(set(res['probe']['directions'][0]['arms']), {'A', 'B', 'C', 'D', 'E', 'P', 'A+P'})


class DraftRecordTest(unittest.TestCase):
    def test_draft_carries_the_bars_and_the_harness_reads_them(self):
        path = zp.HERE / 'preregistration' / 'zone_probe.draft.json'
        if not path.exists():
            self.skipTest('draft record not yet written')
        rec = json.loads(path.read_text())
        self.assertEqual(rec['gate'], 'zone_probe')
        bars = rec['rules']['bars']
        self.assertEqual((bars['pass_kappa'], bars['pass_margin'], bars['kill_kappa'], bars['kill_min_agreed'],
                          bars['early_stop_kz'], bars['unanswered_max']),
                         (zp.PASS_KAPPA, zp.PASS_MARGIN, zp.KILL_KAPPA, zp.KILL_N, zp.EARLY_KZ, zp.UNANSWERED_MAX))
        self.assertIsInstance(rec['rules']['population']['count']['population_paragraphs'], int)
        self.assertIsInstance(rec['rules']['draw']['per_document_cap'], int)
        self.assertTrue(zp.connective_list(rec))
        self.assertNotIn('confirmed_by', rec)


if __name__ == '__main__':
    unittest.main()
