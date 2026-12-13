"""MV-23 on invented sections, planted labels and fake cloud readers; no request leaves the process."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_order as mo
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration

INVENTORY = dict(moves=[dict(name=m, definition=f'Def {m}.', **{'not': f'Other than {m}.'}) for m in mo.MOVES[:-1]],
                 other='Anything else.', procedure=[*(f'Is it {m}? Then {m}.' for m in mo.MOVES[:-1]),
                                                    'Otherwise: other.'])
NEW = [dict(name='greet', definition='welcome the reader', **{'not': 'a farewell'})]
GREET = 'greet | welcome the reader | a farewell'


class SplitTests(unittest.TestCase):
    def test_halves_by_the_seeded_permutation_of_sorted_documents(self):
        from experiments import move_categories as t
        docs = [f'd{i:02}' for i in range(40)]
        order = np.random.default_rng(23001).permutation(40)
        got = t.halves(docs[::-1])
        self.assertEqual(got, dict(A=sorted(docs[i] for i in order[:20]), B=sorted(docs[i] for i in order[20:])))

    def test_settled_needs_the_same_one_of_the_eight_moves_from_all_three(self):
        from experiments import move_categories as t
        cases = [(('report',) * 3, False), (('report', 'report', 'describe'), True), (('other',) * 3, True),
                 ((None, 'report', 'report'), True), ((None,) * 3, True)]
        for (l, m, d), want in cases:
            self.assertEqual(t.unsettled(dict(L=l, M=m, D=d)), want)


class PromptTests(unittest.TestCase):
    view = {'heading': 'Shapes', 'paragraphs': [{'text': 'A circle. Aside. A dot.', 'frame': ['A circle.', 'A  dot.']},
                                                {'text': 'A square.', 'frame': ['A square.']}]}

    def test_targets_stand_as_in_mv20s_display(self):
        from experiments import move_categories as t
        self.assertEqual(mz.PROMPT_MOVE.replace('{inventory}', 'INV').replace('{items}', t.items(self.view, [1, 2])),
                         mt._prompt(self.view, (1, 3), 'INV', 'M'))

    def test_name_shows_the_section_and_asks_about_the_chosen_sentences_only(self):
        from experiments import move_categories as t
        prompt = t.name_prompt(self.view, [0, 2])
        self.assertIn('Heading: Shapes\n\nA circle. Aside. A dot.\n\nA square.\n\nSentences to label:\n'
                      '1. SENTENCE: A circle.\n2. SENTENCE: A square.\n', prompt)
        self.assertTrue(prompt.startswith(mz.SECTION_CONTEXT))
        self.assertIn('at most eight words', prompt)
        for told in ('inventory', 'move', 'disagree', 'unsettled', *mo.MOVES[:-1], *(c['name'] for c in t.CANDIDATES)):
            self.assertNotRegex(t.PROMPT_NAME.lower(), rf'\b{told}\b')

    def test_new_categories_stand_before_other_and_are_asked_first_in_order(self):
        from experiments import move_categories as t
        lines = t.extended(INVENTORY, t.CANDIDATES).splitlines()
        names = [m[1] for m in (re.match(r'- (\w+): ', line) for line in lines) if m]
        self.assertEqual(names, [*mo.MOVES[:-1], *(c['name'] for c in t.CANDIDATES), 'other'])
        asked = [re.search(r'(\w+)\.$', line)[1] for line in lines if re.match(r'\d+\. ', line)]
        self.assertEqual(asked, [*(c['name'] for c in t.CANDIDATES), *mo.MOVES[:-1], 'other'])
        old = mi.render_inventory(INVENTORY).splitlines()
        self.assertEqual(lines[:9], old[:9])  # the eight moves are unchanged
        self.assertIn('1. Does it mark how sure the writer is of a claim (may, seems, probably) without naming an '
                      'exception? Then hedge.', lines)
        self.assertEqual(INVENTORY['procedure'][0], 'Is it apparatus? Then apparatus.')

    def test_a_question_is_the_definition_with_its_verbs_in_base_form(self):
        from experiments import move_categories as t
        self.assertEqual([c['name'] for c in t.CANDIDATES], ['hedge', 'cite', 'define', 'compare', 'motivate', 'method',
                                                            'signpost', 'illustrate', 'evaluate'])
        third = re.compile(r'\b(mark|say|set|point|give)s\b')
        for c in t.CANDIDATES:
            first, rest = c['definition'].split(' ', 1)
            want = f"{third.sub(r'\1', first)} {rest.replace('or marks the', 'or mark the')}"
            self.assertEqual(c['question'], want)
            self.assertTrue(c['not'])

    def test_functions_are_at_most_four_lines_or_none(self):
        from experiments import move_categories as t
        self.assertEqual(t.parse_functions(GREET + '\n', mo.MOVES[:-1]), NEW)
        self.assertEqual(t.parse_functions('1. **Greet** | Welcome the reader. | A farewell.', mo.MOVES[:-1]), NEW)
        self.assertEqual(t.parse_functions('None.', mo.MOVES[:-1]), [])
        four = '\n'.join(f'{n} | do {n} | not' for n in ('aa', 'bb', 'cc', 'dd'))
        self.assertEqual(len(t.parse_functions(four, mo.MOVES[:-1])), 4)
        for bad in ('', 'greet: welcome', 'greet | welcome', 'greet | | x', GREET + '\n' + GREET, four + '\nee | do | x',
                    'report | do | x', 'Other | do | x', 'none\n' + GREET, '123 | do | x'):
            self.assertIsNone(t.parse_functions(bad, mo.MOVES[:-1]), bad)

    def test_a_definition_written_as_a_question_gives_the_rows_procedure_line(self):
        from experiments import move_categories as t
        for asked in ('Does it welcome the reader?', 'does it  Welcome the reader', 'DOES IT welcome the reader.?',
                      'Welcome the reader?', 'welcome the reader. ?'):
            got = t.parse_functions(f'greet | {asked} | Does it say a farewell?', mo.MOVES[:-1])
            self.assertEqual(got, [dict(name='greet', definition='welcome the reader', **{'not': 'say a farewell'})], asked)
            lines = t.extended(INVENTORY, got).splitlines()
            self.assertIn('1. Does it welcome the reader? Then greet.', lines)
            self.assertIn('- greet: Welcome the reader. Not: Say a farewell.', lines)
        for bad in ('Does it?', 'Does it ?', 'does it ...?', '?', 'Does it welcome? Or greet the reader?',
                    'Does it welcome the reader? If so, greet.'):
            self.assertIsNone(t.parse_functions(f'greet | {bad} | a farewell', mo.MOVES[:-1]), bad)
        self.assertIsNone(t.parse_functions('greet | welcome the reader | Does it?', mo.MOVES[:-1]))

    def test_harmless_dressing_of_a_group_reply_is_read(self):
        from experiments import move_categories as t
        rest = GREET.removeprefix('greet')
        for name in ('`greet`', '"greet"', "'greet'", '\u201cgreet\u201d', '\u2018Greet\u2019', '**`greet`**'):
            self.assertEqual(t.parse_functions(name + rest, mo.MOVES[:-1]), NEW, name)
        for reply in (f'```\n{GREET}\n```', f'```text\n{GREET}\n```', f'Functions:\n\n{GREET}', f'## New functions\n{GREET}',
                      f'```\nFunctions:\n{GREET}\n```', f'Functions:\n```\n{GREET}\n```',
                      f'name | definition | not\n{GREET}', f'**Name** | **Definition** | **What it is not**\n{GREET}',
                      f'name | definition | not\n--- | :--- | ---\n{GREET}', f'---|---|---\n{GREET}'):
            self.assertEqual(t.parse_functions(reply, mo.MOVES[:-1]), NEW, reply)
        self.assertEqual(t.parse_functions('```\nnone\n```', mo.MOVES[:-1]), [])

    def test_any_other_dressing_stays_unreadable(self):
        from experiments import move_categories as t
        second = 'part | say goodbye | a greeting'
        five = '\n'.join(f'{n} | do {n} | not' for n in ('aa', 'bb', 'cc', 'dd', 'ee'))
        for bad in ('Functions:', f'Here they are.\nFunctions:\n{GREET}', f'{GREET}\nAnd one more:\n{second}',
                    f'{GREET}\nThat is all.', f'none\n{GREET}', f'Functions:\nnone', f'Functions:\n{five}',
                    f'- greet: welcome the reader\n{second}', f'1. greet: welcome the reader\n{second}',
                    f'Functions:\nname | definition | not\n{GREET}', f'{GREET}\nname | definition | not',
                    f'{GREET}\n---|---|---\n{second}', 'name | definition | not', f'`greet{GREET[5:]}',
                    f'"greet\'{GREET[5:]}', f'`report`{GREET[5:]}', f'a warm greeting{GREET[5:]}', f'| {GREET} |',
                    '```\n```'):
            self.assertIsNone(t.parse_functions(bad, mo.MOVES[:-1]), bad)

    def test_group_lists_shuffled_phrases_and_cluster_numbers_only_when_steady(self):
        from experiments import move_categories as t
        phrases = [(f'phrase {i}', i % 3) for i in range(7)]
        order = np.random.default_rng(23003).permutation(7)
        plain = t.group_prompt(INVENTORY, phrases, False)
        self.assertEqual(re.findall(r'^\d+\. (phrase \d)$', plain, re.M), [f'phrase {i}' for i in order])
        self.assertNotIn('cluster', plain)
        steady = t.group_prompt(INVENTORY, phrases, True)
        self.assertEqual(re.findall(r'^\d+\. (phrase \d) \[(\d)\]$', steady, re.M),
                         [(f'phrase {i}', str(i % 3)) for i in order])
        self.assertIn('cluster', steady)
        for text in (plain, steady):
            self.assertIn(mi.render_inventory(INVENTORY), text)
            for c in t.CANDIDATES:
                self.assertNotRegex(text.lower(), rf'\b{c["name"]}\b')
            self.assertNotIn('{', text)


def half(new, old, per=10, docs=10):
    """``docs`` documents of ``per`` sentences, the first half of each unsettled; ``new(reader, doc, pos)``."""
    return [dict(doc=f'd{d:02}', unsettled=p < per // 2, old=dict(L='report', M='report', D=old(d, p)),
                 candidates={r: new(r, d, p) for r in 'MD'}) for d in range(docs) for p in range(per)]


class FigureTests(unittest.TestCase):
    rest = 'describe'

    def get(self, new, **kwargs):
        from experiments import move_categories as t
        rows = half(new, lambda d, p: 'report', **kwargs)
        return t.figure(rows, 'candidates', 'hedge'), rows

    def test_an_agreed_category_of_unsettled_sentences_enters(self):
        got, rows = self.get(lambda r, d, p: 'hedge' if p == 0 else self.rest)
        self.assertTrue(got['enters'])
        self.assertEqual((got['share_unsettled'], got['share_settled']), (dict(M=.2, D=.2), dict(M=0, D=0)))
        self.assertEqual((got['kappa'], got['documents'], got['both_unsettled']), (1., 10, .2))

    def test_kappa_interval_is_the_document_bootstrap_of_the_row(self):
        new = lambda r, d, p: 'hedge' if p == 0 or (r == 'M' and d < 4 and p == 1) else self.rest
        got, rows = self.get(new)
        a, b = ([row['candidates'][r] == 'hedge' for row in rows] for r in 'MD')
        values = []
        for draw in np.random.default_rng(23004).integers(0, 10, size=(2000, 10)):
            times = [i for d in draw for i in range(d * 10, d * 10 + 10)]
            values.append(mi.kappa([a[i] for i in times], [b[i] for i in times]))
        np.testing.assert_allclose(got['interval'], np.percentile(values, [2.5, 97.5]))
        self.assertAlmostEqual(got['kappa'], mi.kappa(a, b))

    def test_each_bar_alone_keeps_a_category_out(self):
        cases = dict(
            share=lambda r, d, p: 'hedge' if p == 0 and (r == 'M' or d < 2) else self.rest,
            kappa=lambda r, d, p: 'hedge' if p == (0 if r == 'M' else 1) else self.rest,
            ratio=lambda r, d, p: 'hedge' if p in (0, 9) else self.rest,
            documents=lambda r, d, p: 'hedge' if d < 4 and p < 5 else self.rest)
        for bar, new in cases.items():
            with self.subTest(bar=bar):
                got, _ = self.get(new)
                self.assertFalse(got['bars'][bar])
                self.assertFalse(got['enters'])
        got, _ = self.get(cases['documents'])
        self.assertEqual([b for b, ok in got['bars'].items() if not ok], ['documents'])
        got, _ = self.get(cases['ratio'])
        self.assertEqual([b for b, ok in got['bars'].items() if not ok], ['ratio'])

    def test_bars_meet_at_equality_except_the_lower_end(self):
        from experiments import move_categories as t
        base = dict(share_unsettled=dict(M=.05, D=.05), share_settled=dict(M=.025, D=.025), kappa=.4,
                    interval=[math.nextafter(.2, 1), .9], documents=5)
        self.assertTrue(all(t.bars(base).values()))
        for change, bar in [(dict(interval=[.2, .9]), 'lower'), (dict(kappa=math.nextafter(.4, 0)), 'kappa'),
                            (dict(kappa=None), 'kappa'), (dict(interval=[None, None]), 'lower'), (dict(documents=4), 'documents'),
                            (dict(share_unsettled=dict(M=.05, D=math.nextafter(.05, 0))), 'share'),
                            (dict(share_settled=dict(M=None, D=0.)), 'ratio')]:
            self.assertFalse(t.bars(base | change)[bar])

    def test_unanswered_sentences_leave_each_base(self):
        def new(r, d, p):
            return None if r == 'M' and p == 1 else 'hedge' if p == 0 else self.rest
        got, _ = self.get(new)
        self.assertEqual(got['share_unsettled'], dict(M=.25, D=.2))
        self.assertEqual(got['answered_by_both'], 90)

    def test_a_category_nobody_gives_meets_no_bar_of_kappa(self):
        got, _ = self.get(lambda r, d, p: self.rest)
        self.assertEqual((got['kappa'], got['interval'], got['left_out']), (None, [None, None], 2000))
        self.assertFalse(got['enters'])


class ReadingTests(unittest.TestCase):
    def entry(self, name, arm, share, *both):
        return dict(name=name, arm=arm, both_unsettled=share, both=set(both))

    def test_readings_in_order_with_the_exact_bar(self):
        from experiments import move_categories as t
        one = [dict(name='hedge')]
        over = math.nextafter(.1, 1)
        self.assertEqual(t.decide(dict(data=dict(M=0., D=over)), one), (1, t.READINGS[0]))
        self.assertEqual(t.decide(dict(data=dict(M=.1, D=.1)), [*one, dict(name='cite')]),
                         (2, 'categories are missing: hedge, cite'))
        self.assertEqual(t.decide(dict(data=dict(M=.1, D=.1)), []), (3, t.READINGS[2]))

    def test_a_function_and_a_candidate_on_the_same_sentences_count_as_one(self):
        from experiments import move_categories as t
        got = t.propose([self.entry('doubt', 'data', .3, 1, 2, 3), self.entry('hedge', 'candidates', .1, 2, 3, 4)])
        self.assertEqual([(g['name'], g['also']) for g in got], [('hedge', ['doubt'])])  # 2 of 4
        got = t.propose([self.entry('doubt', 'data', .3, 1, 2, 3), self.entry('hedge', 'candidates', .1, 3, 4)])
        self.assertEqual([g['name'] for g in got], ['doubt', 'hedge'])
        # Two functions, or two candidates, are never counted as one.
        got = t.propose([self.entry('hedge', 'candidates', .1, 1), self.entry('cite', 'candidates', .2, 1)])
        self.assertEqual([g['name'] for g in got], ['cite', 'hedge'])

    def test_a_function_with_a_candidates_name_is_marked_whether_or_not_that_candidate_entered(self):
        from experiments import move_categories as t
        self.assertEqual([g['name'] for g in t.propose([self.entry('hedge', 'data', .3, 1)])], ['hedge (from group)'])
        got = t.propose([self.entry('hedge', 'data', .3, 1), self.entry('hedge', 'candidates', .2, 2),
                         self.entry('greet', 'data', .1, 3)])
        self.assertEqual([g['name'] for g in got], ['hedge (from group)', 'hedge', 'greet'])
        self.assertEqual(t.decide(dict(data=dict(M=0., D=0.)), got[:1])[1],
                         'categories are missing: hedge (from group)')

    def test_at_most_three_by_the_share_both_readers_give(self):
        from experiments import move_categories as t
        got = t.propose([self.entry(n, 'candidates', s, n) for n, s in zip('abcd', (.1, .3, .2, .4))])
        self.assertEqual([g['name'] for g in got], ['d', 'b', 'c'])


class StageTests(unittest.TestCase):
    """The real freeze, clusters, sending and reading on files; MV-16's record checks and MV-20's labels are faked."""

    def setUp(self):
        from experiments import move_categories as t
        self.t = t
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv23', self.root/'move_categories.json'
        self.docs = [f'd{i:02}' for i in range(12)]
        keys = [(d, 's') for d in self.docs[::-1]]
        ids = {k: [f'{k[0]}-{p}' for p in range(12)] for k in keys}
        text = lambda k, p: f'{k[0]} thing {p} rests.'
        sections = {k: dict(sentences=ids[k], paragraphs=[0, 1]) for k in keys}
        views = {k: dict(heading='Kettles', paragraphs=[
            dict(text=' '.join(text(k, p) for p in part), frame=[text(k, p) for p in part])
            for part in (range(6), range(6, 12))]) for k in keys}
        # The first six sentences of a section are unsettled: L says otherwise than D, gives no answer, or says other.
        old = dict(L=['report'] * 3 + [None, 'other', 'other'], M=['report'] * 6, D=['describe'] * 3 + ['report'] * 3)
        labels = {r: [first + ['explain'] * 6 for _ in keys] for r, first in old.items()}
        self.enterContext(mock.patch.object(mo, 'stored', return_value=dict(labels=labels)))
        source = self.root/'mv20'
        source.mkdir()
        (source/'freeze.json').write_text(json.dumps(dict(main=keys)))
        self.enterContext(mock.patch.object(mo, 'SOURCE', source))
        paths = {k: self.root/k for k in ('inventory', 'frame.jsonl', 'vectors')}
        paths['inventory'].write_text(json.dumps(INVENTORY))
        with paths['frame.jsonl'].open('w') as fh:
            for k in keys:
                for sid in ids[k]:
                    fh.write(json.dumps(dict(sentence_id=sid, doc_id=k[0], text='x')) + '\n')
        self.vectors(paths, lambda d, p: p % 4)
        self.paths = paths
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        prior = dict(record_sha256='fixture')
        (self.root/'moves/zones2-r313').mkdir(parents=True)
        (self.root/'moves/zones2-r313/freeze.json').write_text(json.dumps(prior))
        self.enterContext(mock.patch.object(mz, '_stage_setup', return_value=(rec, prior, sections, paths)))
        self.enterContext(mock.patch.object(mz, 'section_views', return_value=views))
        each = dict(documents=6, sentences=72, unsettled=36, settled=36)
        self.enterContext(mock.patch.object(t, 'EXPECTED', dict(A=each, B=each)))
        self.merged = self.enterContext(mock.patch.object(t, 'on_main', return_value=True))
        self.prompts, self.models = [], []
        self.group_reply = GREET
        self.give = lambda reader, arm, doc, pos: 'greet' if arm == 'data' and pos < 2 else (
            'hedge' if arm == 'candidates' and pos < 2 else 'describe')
        self.factory = self.enterContext(mock.patch.object(t.engine.tp, 'cloud_model', side_effect=self.model))

    def vectors(self, paths, group):
        rng = np.random.default_rng(1)
        X = rng.normal(0, .01, (144, 8))
        for i in range(144):
            X[i, group(i // 12, i % 12)] += 1
        with paths['vectors'].open('wb') as fh:
            np.save(fh, X.astype(np.float32))

    def model(self, provider, **settings):
        self.models.append((provider, settings))
        reader = dict(minimax='M', deepseek='D')[provider]

        def call(prompt, temperature=None):
            self.assertEqual(temperature, 0)
            self.prompts.append((reader, prompt))
            if 'Phrases:' in prompt:
                return self.group_reply
            targets = re.findall(r'^(\d+)\. SENTENCE: (d\d+) thing (\d+) rests\.$', prompt, re.M)
            if 'eight words' in prompt:
                return '\n'.join(f'{k}: {reader} says {d} {p}' for k, d, p in targets)
            arm = 'candidates' if '- hedge:' in prompt else 'data'
            return '\n'.join(f'{k}: {self.give(reader, arm, d, int(p))}' for k, d, p in targets)
        call.last_failure_meta = None
        return call

    def prepare(self):
        frozen = self.t.freeze(self.root, self.out)
        self.t.clusters(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_categories', opt_in='D-084', confirmed_by='fixture', confirmed_at='2026-12-13T00:00:00Z',
            threshold='test', metric='test', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            clusters_sha256=mz.ec.sha256(self.out/'clusters.json'), module_sha256=mz.ec.sha256(self.t.__file__)) | overrides))

    def stage(self, stage, **kwargs):
        return self.t.run(stage, self.root, self.out, self.root, **kwargs)

    def events(self):
        return [json.loads(line) for line in (self.out/'requests.jsonl').read_text().splitlines()]

    def test_freeze_stores_counts_jobs_and_seeds_and_no_text_and_happens_once(self):
        frozen = self.prepare()
        self.assertEqual(frozen['counts'], self.t.EXPECTED)
        # A: 6 unsettled a section (2 chunks of 5, 1 of 10); B: 12 sentences a section (3 of 5, 2 of 10).
        self.assertEqual(frozen['jobs'], dict(name_M=12, name_D=6, group=1, data_M=18, data_D=12, candidates_M=18,
                                              candidates_D=12))
        self.assertEqual((frozen['first_requests'], frozen['first_requests_stop'], frozen['caps']),
                         (79, 450, dict(cloud=600)))
        self.assertEqual(frozen['seeds'], dict(halves=23001, phrases=23003, interval=23004, kmeans=list(range(20))))
        self.assertEqual(set(frozen['cloud']), {'minimax', 'deepseek'})
        text = (self.out/'freeze.json').read_text()
        for word in ('rests', 'Kettles'):
            self.assertNotIn(word, text)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.t.freeze(self.root, self.out)
        self.assertEqual(self.prompts, [])

    def test_freeze_stops_on_other_counts_or_too_many_first_requests(self):
        other = dict(self.t.EXPECTED, B=dict(self.t.EXPECTED['B'], unsettled=35))
        with mock.patch.object(self.t, 'EXPECTED', other), self.assertRaisesRegex(SystemExit, 'counts'):
            self.t.freeze(self.root, self.out)
        with mock.patch.object(self.t, 'FIRST_REQUESTS', 78), self.assertRaisesRegex(SystemExit, '79'):
            self.t.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_clusters_need_the_freeze_run_once_and_say_steady_or_not(self):
        with self.assertRaisesRegex(SystemExit, 'freeze'):
            self.t.clusters(self.root, self.out)
        self.t.freeze(self.root, self.out)
        got = self.t.clusters(self.root, self.out)
        # Four planted groups of unsettled sentences, spread alike over the documents.
        self.assertEqual((got['steady'], got['best_k'], got['sentences']), (True, 4, 36))
        self.assertEqual(set(got['rows']), {'4', '6', '8'})
        self.assertGreater(got['rows']['4']['median_ari'], .9)
        self.assertLess(got['rows']['4']['nmi_document'], .15)
        self.assertIn('nmi_moves', got['rows']['4'])
        self.assertEqual(len(got['labels']), 36)
        self.assertEqual(len(set(got['labels'][:4])), 4)  # positions 0 to 3 of one section
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.t.clusters(self.root, self.out)
        self.assertEqual(self.prompts, [])

    def test_unsteady_clusters_pass_no_numbers_on(self):
        rng = np.random.default_rng(5)
        with self.paths['vectors'].open('wb') as fh:
            np.save(fh, rng.normal(size=(144, 64)).astype(np.float32))
        self.prepare()
        self.assertFalse(json.loads((self.out/'clusters.json').read_text())['steady'])
        self.stage('name')
        self.stage('group')
        self.assertNotIn('cluster', self.prompts[-1][1])

    def test_every_request_stage_refuses_without_the_merged_confirmed_record(self):
        self.prepare()
        for stage in ('name', 'group', 'label', 'read'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_categories'):
                self.stage(stage)
            for wrong in ('opt_in', 'freeze_sha256', 'clusters_sha256', 'module_sha256'):
                self.confirm(**{wrong: 'x'})
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'main'):
                self.stage(stage)
            self.merged.return_value = True
            with mock.patch.object(self.t, 'PROMPT_GROUP', 'changed {inventory}{clusters}{phrases}'), \
                    self.assertRaisesRegex(SystemExit, 'freeze'):
                self.stage(stage)
        self.factory.assert_not_called()

    def test_stages_in_order_each_job_once_and_each_half_in_its_own_stage(self):
        self.prepare()
        for stage, needs in (('group', 'name'), ('label', 'group')):
            with self.assertRaisesRegex(SystemExit, needs):
                self.stage(stage)
        a, b = (set(h) for h in self.t.halves(self.docs).values())
        seen = lambda: {d for _, p in self.prompts for d in re.findall(r'SENTENCE: (d\d+)', p)}
        for _ in range(2):
            self.assertTrue(self.stage('name')['complete'])
        self.assertEqual((len(self.prompts), seen()), (18, a))
        self.assertEqual({int(p) for _, text in self.prompts for p in re.findall(r'SENTENCE: d\d+ thing (\d+)', text)},
                         set(range(6)))
        for _ in range(2):
            self.assertTrue(self.stage('group')['complete'])
        reader, prompt = self.prompts[-1]
        self.assertEqual((reader, len(self.prompts)), ('D', 19))
        self.assertEqual(len(re.findall(r'^\d+\. [MD] says d\d+ \d+ \[\d\]$', prompt, re.M)), 72)
        stored = json.loads((self.out/'group.json').read_text())
        self.assertEqual(stored['functions'], NEW)
        self.assertEqual(stored['reply_sha256'], self.t.hashlib.sha256(GREET.encode()).hexdigest())
        self.prompts.clear()
        for _ in range(2):
            self.assertTrue(self.stage('label')['complete'])
        self.assertEqual((len(self.prompts), seen()), (60, b))
        data = [p for _, p in self.prompts if '- greet:' in p]
        self.assertEqual(len(data), 30)
        self.assertTrue(all('1. Does it welcome the reader? Then greet.' in p and '- hedge:' not in p for p in data))
        self.assertEqual({(p, tuple(sorted(s))) for p, s in self.models},
                         {(p, tuple(sorted(mz.SETTINGS_2[p]))) for p in ('minimax', 'deepseek')})

    def test_a_changed_group_reply_or_hash_stops_label_and_read(self):
        self.prepare()
        self.stage('name')
        self.stage('group')
        stored = json.loads((self.out/'group.json').read_text())
        (self.out/'group.json').write_text(json.dumps(stored | dict(reply_sha256='x')))
        for stage in ('label', 'read'):
            with self.assertRaisesRegex(SystemExit, 'group'):
                self.stage(stage)

    def test_no_function_leaves_the_data_arm_out(self):
        self.group_reply = 'none'
        self.prepare()
        for stage in ('name', 'group', 'label'):
            self.stage(stage)
        got = self.stage('read')
        self.assertEqual(got['arms'], ['candidates'])
        self.assertEqual({e['arm'] for e in self.events()}, {'name_M', 'name_D', 'group', 'candidates_M', 'candidates_D'})
        self.assertEqual(got['reading'], 'categories are missing: hedge')

    def test_an_unreadable_group_reply_three_times_is_the_planners(self):
        self.group_reply = 'I think so'
        self.prepare()
        self.stage('name')
        for _ in range(2):
            with self.assertRaisesRegex(SystemExit, 'planner'):
                self.stage('group')
        self.assertEqual(sum(e['arm'] == 'group' and e['event'] == 'sent' for e in self.events()), 3)
        self.assertFalse((self.out/'group.json').exists())

    def test_reached_cap_stops_and_decides_nothing(self):
        self.enterContext(mock.patch.dict(self.t.CAPS, cloud=25))
        self.prepare()
        for stage in ('name', 'group'):
            self.stage(stage)
        for _ in range(2):
            got = self.stage('label')
            self.assertFalse(got['complete'])
            self.assertIn('cloud cap; planner decision', got['stop'])
            self.assertEqual(len(self.prompts), 25)
        with self.assertRaisesRegex(SystemExit, 'outcome'):
            self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def readings(self, give):
        self.give = give
        self.prepare()
        for stage in ('name', 'group', 'label'):
            self.stage(stage)
        return self.stage('read')

    def test_read_finds_the_planted_category_once_under_the_candidates_name(self):
        got = self.readings(self.give)
        self.assertEqual((got['number'], got['reading']), (2, 'categories are missing: hedge'))
        self.assertEqual(got['proposed'][0]['also'], ['greet'])
        self.assertEqual(sorted(got['entered']), ['greet', 'hedge'])
        figure = got['figures']['candidates']['hedge']
        self.assertAlmostEqual(figure['share_unsettled']['M'], 1 / 3)
        self.assertEqual(figure['documents'], 6)
        beside = got['beside']
        self.assertEqual(beside['taken_from']['hedge'], dict(L=dict(report=12), M=dict(report=12), D=dict(describe=12)))
        self.assertEqual(beside['found_unprompted'], dict(hedge=['greet']))
        self.assertEqual(beside['kappa_MD']['candidates']['n'], 72)
        # L and D differ on all six unsettled sentences of a section: L's missing answer and its two others count too.
        self.assertEqual(beside['unsettled_as_L_and_D_differ']['unsettled'], 36)
        self.assertEqual(beside['labels']['candidates']['M']['hedge'], 12)
        self.assertEqual(got['counts']['candidates_M'], dict(requests=18, attempts=18, failed_jobs=0, length_cuts=0))
        with self.assertRaisesRegex(SystemExit, 'results'):
            self.stage('read')

    def test_read_without_a_category(self):
        got = self.readings(lambda reader, arm, doc, pos: 'describe')
        self.assertEqual((got['number'], got['reading']), (3, self.t.READINGS[2]))

    def test_read_with_unsteady_readers(self):
        hedge = self.give
        got = self.readings(lambda reader, arm, doc, pos: 'unknown word' if (reader, arm, pos) == ('M', 'candidates', 9)
                            else hedge(reader, arm, doc, pos))
        self.assertEqual((got['number'], got['reading']), (1, self.t.READINGS[0]))
        self.assertEqual(got['proposed'], [])


class MergedTests(unittest.TestCase):
    def test_only_a_file_identical_to_the_one_on_origin_main_counts_as_merged(self):
        from experiments import move_categories as t
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        git = lambda *a: subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x@example.invalid', *a], cwd=root,
                                        check=True, capture_output=True)
        path = root/'move_categories.json'
        path.write_text('{"a": 1}')
        self.assertFalse(t.on_main(path))  # no repository
        git('init', '-q')
        git('add', '.')
        git('commit', '-qm', 'x')
        self.assertFalse(t.on_main(path))  # no origin/main
        git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.assertTrue(t.on_main(path))
        path.write_text('{"a": 2}')
        self.assertFalse(t.on_main(path))


class RecordTests(unittest.TestCase):
    def test_record_carries_this_module_its_prompts_readings_and_the_decision(self):
        from experiments import move_categories as t
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        self.assertIn('D-084', record['opt_in'])
        for reading in t.READINGS:
            self.assertIn(reading, record['threshold'])
        prompts = record['prompts']
        self.assertEqual((prompts['name'], prompts['group']), (t.PROMPT_NAME, t.PROMPT_GROUP))
        self.assertEqual(prompts['group_clusters_sentence_if_steady'], t.CLUSTERS)
        for c in t.CANDIDATES:
            self.assertIn(f'Does it {c["question"]}? Then {c["name"]}.', prompts['label_candidates'])
            self.assertIn(c['not'], prompts['label_candidates'])


if __name__ == '__main__':
    unittest.main()
