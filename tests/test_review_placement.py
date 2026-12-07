"""OP-01 zones and placement page: synthetic data only, fixed seeds; no corpus, no network."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from service import review_placement as rp
from service.review_calibration import Refusal


def seq(doc, sec, n):
    return {'doc_key': doc, 'section_key': sec, 'minimax': {'zones': ['frame'] * n},
            'deepseek': {'zones': ['frame'] * n}, 'paragraph_sizes': [3] * n}


def synthetic_report(seed=0, paragraphs=8, size=4, dim=6):
    """Two sections of population paragraphs with vectors near their paragraph's own direction, a few strays."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(paragraphs, dim))
    vecs = []
    for h in range(paragraphs):
        v = centres[h] + 0.4 * rng.normal(size=(size, dim))
        vecs.append(v)
    for h in range(0, paragraphs, 2):  # one stray sentence per even paragraph: it belongs to the next one
        vecs[h][0] = centres[h + 1] + 0.1 * rng.normal(size=dim)
    sections = [0] * (paragraphs // 2) + [1] * (paragraphs - paragraphs // 2)
    paras = []
    for h in range(paragraphs):
        sents = [f'Sentence {h}.{i} says a thing.' for i in range(size)]
        text = ' '.join(sents)
        spans, at = [], 0
        for s in sents:
            k = text.index(s, at)
            spans.append([k, k + len(s)])
            at = k + len(s)
        paras.append({'text': text, 'sentences': sents, 'spans': spans})
    zones = [{'heading': 'One', 'blocks': [
        {'kind': 'zoned', 'text': 'First paragraph.', 'a': 'frame', 'b': 'frame'},
        {'kind': 'gap', 'text': 'A gap paragraph.'},
        {'kind': 'zoned', 'text': 'Second paragraph.', 'a': 'findings', 'b': 'method'}]},
        {'heading': 'Two', 'blocks': [{'kind': 'zoned', 'text': 'Third paragraph.', 'a': 'verdict', 'b': 'verdict'}]}]
    return {'zones': zones, 'paragraphs': paras, 'vectors': vecs, 'sections': sections}


class RuleTest(unittest.TestCase):
    def test_report_rule_two_sections_most_zoned_tie_smallest_key(self):
        lines = [seq('b', 's1', 4), seq('b', 's2', 5),      # 9
                 seq('a', 's3', 6), seq('a', 's4', 3),      # 9, smaller key wins the tie
                 seq('c', 's5', 9), seq('c', 's6', 9), seq('c', 's7', 9),  # three sections: never
                 seq('d', 's8', 20)]                        # one section: never
        got = rp.choose_report(lines)
        self.assertEqual([g['doc_key'] for g in got], ['a', 'b'])
        self.assertEqual(got[0], {'doc_key': 'a', 'sections': 2, 'zoned': 9})

    def test_leave_one_out_home_centroid(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        Y = np.array([[5.0, 5.0], [6.0, 4.0], [4.0, 6.0]])
        scored = rp.score_report([X, Y], [0, 0])
        first = next(s for s in scored if s['h'] == 0 and s['i'] == 0)
        loo = X[1:].mean(axis=0)
        want = float(X[0] @ loo / (np.linalg.norm(X[0]) * np.linalg.norm(loo)))
        self.assertAlmostEqual(first['home'], want)
        ym = Y.mean(axis=0)
        self.assertAlmostEqual(first['others'][1], float(X[0] @ ym / (np.linalg.norm(X[0]) * np.linalg.norm(ym))))

    def test_candidates_are_same_section_only(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        for s in scored:
            self.assertTrue(all(r['sections'][j] == r['sections'][s['h']] and j != s['h'] for j in s['others']))

    def test_suggestion_is_exactly_best_not_home_ranked_by_strength(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        sug = rp.find_suggestions(scored)
        want = {(s['h'], s['i']) for s in scored if s['others'] and max(s['others'].values()) > s['home']}
        self.assertEqual({(s['h'], s['i']) for s in sug}, want)
        self.assertTrue(want)
        strengths = [s['strength'] for s in sug]
        self.assertEqual(strengths, sorted(strengths, reverse=True))
        for s in sug:
            self.assertEqual(s['x'], max(s['others'], key=s['others'].get))
            self.assertAlmostEqual(s['strength'], s['others'][s['x']] - s['home'])
            self.assertGreater(s['strength'], 0)

    def test_controls_are_home_best_never_suggestions_x_second_best(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        sug = {(s['h'], s['i']) for s in rp.find_suggestions(scored)}
        ctrl = rp.pick_controls(scored, 5, rp.SEED)
        self.assertEqual(len(ctrl), 5)
        self.assertEqual(ctrl, rp.pick_controls(scored, 5, rp.SEED))
        for c in ctrl:
            self.assertNotIn((c['h'], c['i']), sug)
            self.assertGreater(c['home'], max(c['others'].values()))
            self.assertEqual(c['x'], max(c['others'], key=c['others'].get))

    def test_short_supply_gives_what_there_is(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        self.assertLessEqual(len(rp.pick_controls(scored, 10 ** 6, rp.SEED)), len(scored))

    def test_display_keeps_dollar_amounts_and_plains_tex(self):
        self.assertEqual(rp.show('paid $50 million in   fines'), 'paid $50 million in fines')
        self.assertEqual(rp.show('into $\\mathrm { B P }$ programs'), 'into BP programs')

    def test_zone_question_one_choice_when_agreed_two_when_differing(self):
        same = [c['value'] for c in rp.zone_choices('frame', 'frame')]
        diff = [c['value'] for c in rp.zone_choices('findings', 'method')]
        self.assertEqual(same, ['AB', 'neither', 'unsure'])
        self.assertEqual(diff, ['A', 'B', 'neither', 'unsure'])


class PageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.out, self.root = base / 'out', base / 'root'
        self.report = synthetic_report()

    def tearDown(self):
        self.tmp.cleanup()

    def frozen(self):
        rp.write_freeze(self.out, {'row': 'OP-01', 'seed': rp.SEED})

    def test_page_carries_no_key(self):
        self.frozen()
        got = rp.build(self.out, self.root, report=self.report)
        html = (self.root / 'pages' / f'{rp.PAGE}.html').read_text()
        key = json.loads((self.out / f'key-{rp.PAGE}.json').read_text())
        kinds = [v['kind'] for v in key['items'].values()]
        self.assertIn('control', kinds)
        self.assertIn('suggestion', kinds)
        for word in ('control', 'suggestion', 'strength', '"kind"'):
            self.assertNotIn(word, html.lower().replace('controls', ''))
        data = rp.page_data(rp.PAGE, self.report, rp.arrange(*rp.choose_items(self.report)))
        fields = {tuple(sorted(i)) for i in data['placement']}
        self.assertEqual(len(fields), 1)  # every item has the same fields
        ids = [i['id'] for i in data['placement']]
        self.assertEqual(ids, [f'p{k + 1:02d}' for k in range(len(ids))])
        # order does not group the kinds: controls are not all first or all last
        pos = [k for k, kind in enumerate(kinds) if kind == 'control']
        self.assertNotEqual(pos, list(range(len(pos))))
        self.assertNotEqual(pos, list(range(len(kinds) - len(pos), len(kinds))))
        self.assertEqual(got['items'], len(ids))

    def test_arrange_is_seeded(self):
        a = rp.arrange(*rp.choose_items(self.report))
        b = rp.arrange(*rp.choose_items(self.report))
        self.assertEqual([(k, e['h'], e['i']) for k, e in a], [(k, e['h'], e['i']) for k, e in b])

    def test_build_refuses_without_freeze(self):
        with self.assertRaises(Refusal):
            rp.build(self.out, self.root, report=self.report)

    def test_build_refuses_existing_page(self):
        self.frozen()
        rp.build(self.out, self.root, report=self.report)
        with self.assertRaises(Refusal):
            rp.build(self.out, self.root, report=self.report)

    def test_build_refuses_root_in_git(self):
        self.frozen()
        repo = Path(self.tmp.name) / 'repo'
        repo.mkdir()
        subprocess.run(['git', 'init', '-q', str(repo)], check=True)
        with self.assertRaises(Refusal):
            rp.build(self.out, repo / 'root', report=self.report)

    def test_freeze_is_once(self):
        self.frozen()
        with self.assertRaises(Refusal):
            self.frozen()

    def test_summary_counts_marks_by_kind(self):
        self.frozen()
        rp.build(self.out, self.root, report=self.report)
        key = json.loads((self.out / f'key-{rp.PAGE}.json').read_text())
        zkey = key['zones']
        marks = {}
        for i, v in key['items'].items():
            marks[i] = 'yes' if v['kind'] == 'suggestion' else 'no'
        agreed = [i for i, v in zkey.items() if v['agreed']]
        differing = [i for i, v in zkey.items() if not v['agreed']]
        marks[agreed[0]] = 'AB'
        marks[differing[0]] = 'B'
        answers = self.root / 'answers.json'
        answers.write_text(json.dumps({rp.PAGE: {'page_sha256': key['page_sha256'], 'marks': marks,
                                                 'notes': {'useful': 'more context'}}}))
        got = rp.summary(self.out, answers)
        n_sug = sum(v['kind'] == 'suggestion' for v in key['items'].values())
        self.assertEqual(got['placement']['suggestion']['yes'], n_sug)
        self.assertEqual(got['placement']['control']['no'], len(key['items']) - n_sug)
        self.assertEqual(got['zones']['agreed']['AB'], 1)
        self.assertEqual(got['zones']['agreed']['unanswered'], len(agreed) - 1)
        self.assertEqual(got['zones']['differing']['B'], 1)
        self.assertTrue(got['free_text_written'])
        with self.assertRaises(Refusal):
            answers.write_text(json.dumps({rp.PAGE: {'page_sha256': 'other', 'marks': marks}}))
            rp.summary(self.out, answers)


if __name__ == '__main__':
    unittest.main()
