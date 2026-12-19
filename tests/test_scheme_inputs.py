"""The draft of MV-43's input from an invented result that ``candidate_test.read`` itself wrote: what goes on the page,
what stays off it, where the examples come from. No corpus, no real candidate, no request."""
from collections import Counter
import contextlib
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import candidate_test as t
from experiments import d132_definition_round as d132, d135_own_conclusion as own, mv124_two_marks as two
from experiments.d112_v3_scheme import build_mark_prompt, build_v3_scheme
from service import review_placement as rp, review_scheme as rs, scheme_inputs as si
from service.review_calibration import Refusal
from tests import test_candidate_test as invented
from tests.test_d132_definition_round import _asked

M, D = 'M', 'D'
# the marks with yes or no answers on the final page, as the invented journals number them
MARKS_READ = (*d132.SEVEN_MARKS, own.CANDIDATE)
HIDDEN = 'd0'  # holds examples of every role, and MV-33 shows it


class Scheme(invented.World):
    """Seven roles and two marks: delta and omega are revised, still taken for each other, and merge; describe stands in
    four documents only; method is too rare; quantified passes after its revision."""
    MORE = (invented.goes('list 1', 8),)
    NAMES = ('alpha', 'beta', 'gamma', None, None, 'alpha', 'other', 'beta', 'describe', None)
    FEW = ('d0', 'd1', 'd2', 'd3')

    def setUp(self):
        super().setUp()
        self.sources.person = [((HIDDEN, 's'), 0, 24)]
        (self.person/'freeze.json').write_text(json.dumps(dict(sections=[
            dict(drawn=0, key=[HIDDEN, 's'], sentences=24)])))

    def say(self, reader, question, text):
        if question:
            return super().say(reader, question, text)

        def role(s):
            i, doc = self.number(s), s.split()[1]
            if self.NAMES[i % 10] is None:
                return ('delta', 'omega')[(i % 3 > 0) == (reader == M)]
            return 'gamma' if i % 10 == 8 and doc not in self.FEW else self.NAMES[i % 10]
        return role

    def read(self):
        self.to_set_1()
        self.label(1)
        self.revise()
        self.label(2)
        return self.stage('read', None)

    def draft(self, name='draft', **changes):
        what = dict(sections=2, examples=6, longest_words=400, seed=7) | changes
        got = si.draft(self.out/name, **what, root=None, source=self.run_out, record_root=self.records)
        return got, *(json.loads((self.out/name/f).read_bytes()) for f in (si.DRAFT, si.BESIDE))


def examples(data, name):
    """(document, text) of the sentences that carry the name."""
    return [(s['document'], x['text']) for s in data['sections'] for p in s['paragraphs'] for x in p['sentences']
            if name in (x.get('role'), *x.get('marks', []))]


class DraftTests(Scheme):
    def setUp(self):
        super().setUp()
        self.assertEqual(self.read()['roles']['number'], 2)

    def test_the_roles_left_and_the_marks_alike_stand_as_decided_and_the_rest_beside(self):
        got, data, beside = self.draft()
        its = {c['name']: c for c in data['candidates']}
        merge, = json.loads((self.run_out/'results.json').read_bytes())['roles']['merges']
        kept = dict(zip(merge['roles'], merge['names']))[merge['into']]
        other = ({'delta', 'omega'} - {kept}).pop()
        self.assertEqual(set(its), {'alpha', 'beta', 'gamma', 'describe', kept, 'sparkly', 'quantified'})
        self.assertEqual([c['kind'] for c in data['candidates']], ['role'] * 5 + ['mark'] * 2)
        self.assertEqual((its['alpha']['definition'], its['alpha']['test']),
                         ('Is of the alpha sort.', 'Does it seem alpha?'))
        self.assertEqual((its['quantified']['definition'], its['quantified']['test']),
                         ('Is of the REVISED sort.', 'Does it bear REVISED marks?'))  # results.json has the old one
        self.assertEqual(its[kept]['definition'],
                         f'Is of the REVISED sort. Joined with {other}: Is of the REVISED sort.')
        self.assertIn(f'for {other}: Does it bear REVISED marks?', its[kept]['test'])
        self.assertIn('“alpha”', its['alpha']['question'])
        self.assertIn('true of a sentence', its['sparkly']['question'])
        self.assertEqual([(x['name'], x['reason']) for x in beside['dropped']], [('method', t.RARE)])
        self.assertEqual(next(x for x in beside['candidates'] if x['name'] == kept)['joined_from'], [kept, other])
        self.assertEqual((got['candidates'], got['dropped']), (7, 1))

    def test_what_is_named_beside_a_candidate(self):
        path = self.run_out/'results.json'
        result = json.loads(path.read_bytes())
        alpha, sparkly = (next(x for x in result['candidates'] if x['name'] == n) for n in ('alpha', 'sparkly'))
        alpha['only_d_in_mv41'], sparkly['figures']['set 1']['near_the_line'] = True, ['share']
        path.write_text(json.dumps(result))
        roles = {x['name']: x['number'] for x in json.loads((self.run_out/'list.json').read_bytes())['roles']}
        digest = t.mz.ec.sha256(self.run_out/'freeze.json')
        _, _, before = self.draft('before')
        (self.run_out/'person.json').write_text(json.dumps(dict(freeze_sha256=digest, roles=[
            dict(number=roles['alpha'], state=t.DISAGREES), dict(number=roles['beta'], state=t.AGREES)])))
        _, _, beside = self.draft('after')
        its = {x['name']: x for x in beside['candidates']}
        self.assertEqual({x['person'] for x in before['candidates']}, {t.UNCHECKED})
        self.assertEqual([its[n]['person'] for n in ('alpha', 'beta', 'gamma', 'sparkly')],
                         [t.DISAGREES, t.AGREES, t.UNCHECKED, t.UNCHECKED])
        self.assertEqual([its[n]['only_d_in_mv41'] for n in ('alpha', 'beta')], [['alpha'], []])
        self.assertEqual((its['sparkly']['near_the_line'], its['beta']['near_the_line']), (['share'], []))
        self.assertEqual([its[n]['decided_on_set_2'] for n in ('alpha', 'quantified')], [False, True])
        self.assertTrue(next(x for x in its.values() if x.get('joined_from'))['decided_on_set_2'])
        self.assertIn('person', beside['dropped'][0])

    def test_an_example_has_both_readers_and_the_wording_as_decided(self):
        _, data, _ = self.draft(sections=12, examples=200)
        joined = next(c['name'] for c in data['candidates'] if 'Joined' in c['definition'])
        for name in ('alpha', 'quantified', joined):
            for _, text in examples(data, name):
                i = self.number(text)
                if name == 'alpha':
                    self.assertIn(i % 10, (0, 5))
                else:  # decided on set 2, so the labels under the old wording give no example
                    self.assertGreaterEqual(i, 20)
                    self.assertTrue(i % 4 == 0 if name == 'quantified' else i % 10 in (3, 4, 9))
        self.assertEqual({self.number(x) < 20 for _, x in examples(data, 'alpha')}, {True, False})
        for section in data['sections']:  # whole sections, each sentence in its paragraph
            self.assertEqual(sum(len(p['sentences']) for p in section['paragraphs']), 40)

    def test_a_document_of_mv33_is_never_drawn(self):
        _, data, _ = self.draft(sections=12, examples=16)
        self.assertEqual(data['not_shown'], [HIDDEN])
        self.assertEqual({d for d, _ in examples(data, 'describe')}, {'d1', 'd2', 'd3'})
        with mock.patch.object(si, '_hidden', lambda work: ['p']):
            _, data, _ = self.draft('other', sections=12, examples=16)
        self.assertEqual({d for d, _ in examples(data, 'describe')}, set(self.FEW))

    def test_too_few_examples_are_counted_and_never_filled(self):
        got, data, beside = self.draft(sections=4, examples=14)
        its = {x['name']: x for x in beside['candidates']}
        self.assertEqual(len(examples(data, 'describe')), 12)
        self.assertEqual((its['describe']['examples'], its['describe']['both_readers_gave']), (12, 16))
        self.assertEqual((its['alpha']['examples'], got['too_few_examples']), (14, 1))
        self.assertEqual(got['without_example'], 0)

    def test_a_candidate_without_any_example_leaves_the_page_and_stays_in_the_list(self):
        self.sources.person = [((d, 's'), 0, 40) for d in self.FEW]
        with mock.patch.object(t, '_confirmed', self.same_freeze()):
            got, data, beside = self.draft()
        self.assertNotIn('describe', [c['name'] for c in data['candidates']])
        self.assertEqual([(x['name'], x['definition']) for x in beside['without_example']],
                         [('describe', 'Does describe things.')])
        self.assertEqual((got['candidates'], got['without_example']), (6, 1))

    def same_freeze(self):
        """The freeze as it stands, with the sources of now."""
        path = self.run_out/'freeze.json'
        held = t.Plan(json.loads(path.read_bytes()), self.sources, json.loads((self.book/'codebook.json').read_bytes()))
        return lambda *a: (held, t.mz.ec.sha256(path))

    def test_the_bounds_hold_and_the_seed_gives_the_bytes(self):
        got, data, _ = self.draft()
        self.assertEqual((got['sections'], len(data['sections'])), (2, 2))
        self.assertTrue(all(len(examples(data, c['name'])) == 6 for c in data['candidates']))
        self.draft('again')
        self.draft('third', seed=8)
        raw = lambda name: [(self.out/name/f).read_bytes() for f in (si.DRAFT, si.BESIDE)]
        self.assertEqual(raw('draft'), raw('again'))
        self.assertNotEqual(raw('draft')[0], raw('third')[0])
        with self.assertRaisesRegex(Refusal, 'no section'):
            self.draft('short', longest_words=20)  # every section is longer
        with self.assertRaisesRegex(Refusal, 'exists'):
            self.draft()

    def test_from_the_reading_to_the_page(self):
        _, data, _ = self.draft()
        out, root, template = self.out/'draft', self.out/'pages', self.out/'index.html'
        template.write_bytes(b'<!doctype html><script type="application/json" id="review-data">\n{}\n</script>')
        (out/'freeze.json').write_bytes((out/si.DRAFT).read_bytes())  # the planner's step
        with mock.patch.multiple(rp, TEMPLATE=template, code_commit=lambda: dict(commit='c' * 40, dirty=False)), \
                mock.patch.object(rs, 'TEMPLATE_SHA', hashlib.sha256(template.read_bytes()).hexdigest()):
            got = rs.build(out, root)
        self.assertEqual((got['candidates'], got['examples'], got['sections']), (7, 42, 2))
        self.assertEqual(got['dropped'], 1)
        self.assertTrue(all('fields' in c and 'MV-42' in c['fields'] for c in data['candidates']))
        self.assertEqual(len(data['dropped']), 1)
        self.assertEqual(data['dropped'][0]['name'], 'method')
        self.assertEqual(data['dropped'][0]['reason'], t.RARE)
        self.assertIn('Figures', data['dropped'][0]['fields'])

    def test_it_refuses_without_its_inputs_and_for_a_result_that_is_not_the_labels(self):
        path = self.person/'freeze.json'
        path.unlink()
        with self.assertRaisesRegex(Refusal, 'MV-33'):
            self.draft()
        path.write_text('{}')
        path = self.run_out/'results.json'
        result = json.loads(path.read_bytes())
        result['candidates'][0]['outcome'] = t.OUTCOMES[3]
        path.write_text(json.dumps(result))
        with self.assertRaisesRegex(Refusal, 'labels'):
            self.draft()
        path.unlink()
        with self.assertRaisesRegex(Refusal, 'results.json'):
            self.draft()
        self.assertFalse((self.out/'draft').exists())

    def test_the_command_prints_counts_only_and_has_no_default(self):
        args = ['--out', str(self.out/'draft'), '--sections', '2', '--examples', '3', '--longest-words', '400',
                '--seed', '7']
        for k in range(0, len(args), 2):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                si.main(args[:k] + args[k + 2:])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), mock.patch.multiple(t, ROOT=None, OUT=self.run_out), \
                mock.patch.object(t.preregistration, 'DEFAULT_ROOT', self.records):
            si.main(args)
        self.assertTrue(all(isinstance(x, int) for x in json.loads(printed.getvalue()).values()))


class NoDraftTests(Scheme):
    MORE = ()
    FEW = ()  # describe is too rare then, and four roles are left

    def test_a_role_set_that_does_not_hold_goes_to_the_planner(self):
        self.assertEqual(self.read()['roles']['number'], 4)
        with self.assertRaisesRegex(Refusal, 'planner'):
            self.draft()
        self.assertFalse((self.out/'draft').exists())


V3 = build_v3_scheme()  # tracked wording only: names, definitions and boundary rules, no document text
ROLES9 = (*(r['name'] for r in V3['roles']), 'other')
MARKS9 = tuple(m['name'] for m in V3['marks'])
KEPT = tuple(m for m in MARKS9 if m not in ('boosted', 'scope_or_limitation'))
CAVEAT = 'LLM-built; no person has confirmed any label'


class PublicWorld(unittest.TestCase):
    """An invented public pool in the files of OOD-01: four documents in two groups, six of every eight sentences
    labelled by two teachers and scored by a tagger. Sentence ``n`` has role ``n % 9`` of the nine classes from
    teacher A; B differs where ``n % 5 == 0``, the tagger where ``n % 7 == 0``, and B is missing where
    ``n % 23 == 0``. Mark ``j`` stands for A where ``(n + j) % 3 == 0``, for B also only where ``n % 4``, for the
    tagger also only where ``n % 5``; on the mark ``least`` B agrees only where ``n % 4 == 0``."""
    DOCS = (('ax1', 'arxiv'), ('ax2', 'arxiv'), ('pg1', 'gutenberg'), ('pg2', 'gutenberg'))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pool, self.out = Path(tmp.name)/'pool', Path(tmp.name)/'out'
        self.pool.mkdir()
        self.make()

    @staticmethod
    def number(text) -> int:
        return int(re.search(r'entence (\d+) of ', text)[1])

    def names(self, doc) -> list:
        return ['s1', 's2', 's3'] + ['long'] * (doc == 'ax1') + ['torn'] * (doc == 'ax2') + ['bare']

    def sentence(self, i, doc, name) -> str:
        return f'Sentence {i} of {doc} {name} stands here in plain words.'

    def make(self, least='boosted', never=None):
        sections, table, labels, role_p, mark_p, n = [], [], {'A': [], 'B': []}, [], {m: [] for m in MARKS9}, 0
        for doc, source in self.DOCS:
            for name in self.names(doc):
                paragraphs, rows = [], {'A': [], 'B': []}
                for k in range(2):
                    frame = [self.sentence(n + i, doc, name) for i in range(4)]
                    n += 4
                    text = ' '.join(frame[:-1] if name == 'torn' and k else frame)
                    paragraphs.append(dict(paragraph=k, text=text, frame=frame))
                if name == 'long':
                    paragraphs.append(dict(paragraph=2, text='filler ' * 200, frame=[]))
                sections.append(dict(doc=doc, section=name, heading=f'Heading of {doc} {name}', paragraphs=paragraphs,
                                     domain=f'{source}_x', super_domain=source, source=source))
                if name == 'bare':  # no label at all: never drawn
                    continue
                for index, text in enumerate(x for q in paragraphs for x in q['frame'][:3]):
                    i, place = self.number(text), (index // 3) * 4 + index % 3  # the last of each four is unlabelled
                    a = ROLES9[i % 9]
                    b = ROLES9[(i + 1) % 9] if i % 5 == 0 or a == never else a
                    marks_a = {m: 'yes' if (i + j) % 3 == 0 else 'no' for j, m in enumerate(MARKS9)}
                    marks_b = {m: 'yes' if v == 'yes' and (i % 4 == 0) == (m == least) else 'no'
                               for m, v in marks_a.items()}
                    whole = i % 23 != 0
                    rows['A'].append(dict(index=place, role=a, marks=marks_a))
                    if whole:
                        rows['B'].append(dict(index=place, role=b, marks=marks_b))
                    table.append(dict(
                        doc=doc, domain=f'{source}_x', super_domain=source, section=name, index=place,
                        role=dict(A=a, B=b if whole else None), agreed_role=a if whole and a == b else None,
                        marks={m: dict(A=marks_a[m], B=marks_b[m] if whole else None) for m in MARKS9},
                        agreed_marks={m: marks_a[m] if whole and marks_a[m] == marks_b[m] else None for m in MARKS9},
                        teacher_complete=whole))
                    tagger = (i + 2) % 9 if i % 7 == 0 else i % 9
                    role_p.append([0.84 if c == tagger else 0.02 for c in range(9)])
                    for j, m in enumerate(MARKS9):
                        yes = 0.8 if (i + j) % 3 == 0 and i % 5 else 0.2
                        mark_p[m].append([1 - yes, yes])
                for reader, its in rows.items():
                    labels[reader].append(dict(doc=doc, section=name, status='ok', reader=reader, sentences=its))
        labels['A'].append(dict(doc='ax1', section='s1', status='error', reader='A', sentences=[]))
        lines = lambda rows: ''.join(json.dumps(r) + '\n' for r in rows)
        (self.pool/'sections.jsonl').write_text(lines(sections))
        (self.pool/'table_compat.jsonl').write_text(lines(table))
        for reader, rows in labels.items():
            (self.pool/f'labels_{reader}.jsonl').write_text(lines(rows))
        (self.pool/'manifest.json').write_text(json.dumps(dict(documents=[
            dict(doc_id=doc, source=source, source_id=f'{doc}v1', title=f'Title of {doc}',
                 url=f'https://x.invalid/{doc}', license='CC BY 4.0' if source == 'arxiv' else 'Public Domain (Project Gutenberg)')
            | ({'abs_url': f'https://x.invalid/abs/{doc}'} if source == 'arxiv' else {})
            for doc, source in self.DOCS])))
        twice = lambda rows: np.stack([np.array(rows, dtype=np.float64)[None]] * 2)  # (2, 1, N, classes)
        np.savez_compressed(self.pool/'mv84_predictions.npz', shared__role=twice(role_p),
                            **{f'shared__{m}': twice(rows) for m, rows in mark_p.items()})
        self.table = table

    def pinned(self):
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else '0' * 64
        return mock.patch.object(si, 'PUBLIC_SHA', {name: digest(self.pool/name) for name in si.PUBLIC_SHA})

    def freeze(self, name='run', **changes):
        what = dict(sections=4, examples=2, longest_words=120, seed=7) | changes
        with self.pinned():
            got = si.public_freeze(self.out/name, **what, source=self.pool)
        path = self.out/name/'freeze.json'
        return got, json.loads(path.read_bytes()) if path.exists() else None


class PublicWordingTests(unittest.TestCase):
    """The wording MV-122 trains, read from the two pinned tracked files. No data."""

    def test_eight_roles_and_eight_marks_in_the_wording_that_stands(self):
        got = si.public_wording()
        self.assertEqual([x['name'] for x in got['roles']], list(ROLES9[:8]))
        self.assertEqual([x['name'] for x in got['marks']],
                         [{'boosted': 'epistemic_certainty'}.get(m, m) for m in MARKS9 if m != 'scope_or_limitation'])
        self.assertEqual([x['name'] for x in got['dropped']], ['scope_or_limitation'])
        v3 = {x['name']: x for x in V3['roles'] + V3['marks']}
        for x in got['roles'] + got['marks'] + got['dropped']:
            if x['name'] == 'epistemic_certainty':
                continue
            self.assertEqual(x['definition'], v3[x['name']]['definition'])
            self.assertEqual(x['boundaries'],
                             [(b['against'], b['rule']) for b in v3[x['name']]['contrastive_boundaries']])
        self.assertEqual({x['kind'] for x in got['roles']} | {x['kind'] for x in got['marks'] + got['dropped']},
                         {'role', 'mark'})

    def test_the_reworded_mark_has_the_locked_wording_and_not_the_old_one(self):
        its = next(x for x in si.public_wording()['marks'] if x['name'] == 'epistemic_certainty')
        old = next(m for m in V3['marks'] if m['name'] == 'boosted')
        self.assertEqual(its['legacy_alias'], 'boosted')
        self.assertNotIn(its['definition'], (old['definition'], ''))
        self.assertTrue(its['definition'].startswith('Contains an explicit lexical amplifier'))
        self.assertTrue(its['test'].startswith('Does the sentence use an explicit lexical epistemic-certainty'))
        for text in (its['definition'], its['test']):  # the record's markdown is not shown to the reader
            self.assertNotRegex(text, r'[`*>]')
        self.assertEqual(its['source'], dict(file='docs/discovery/d117-carbon-rubric-advisory-r313.md',
                                             sha256=si.WORDING['docs/discovery/d117-carbon-rubric-advisory-r313.md'],
                                             section='1(b)', legacy_alias='boosted'))

    def test_a_changed_wording_file_refuses(self):
        for name in si.WORDING:
            with mock.patch.dict(si.WORDING, {name: '0' * 64}), self.assertRaisesRegex(Refusal, 'pinned'):
                si.public_wording()

    def test_the_nearest_neighbour_of_a_mark_is_a_mark_that_stays(self):
        marks = {x['name']: x for x in si.public_wording()['marks'] + si.public_wording()['dropped']}
        near = {name: si.nearest_mark(x, KEPT) for name, x in marks.items()}
        self.assertEqual(near['evaluative'][0], 'comparative_or_contrastive')  # not the old wording of the reworded one
        self.assertEqual(near['hedged'][0], 'epistemic_certainty')  # its rules name the dropped and the reworded one
        self.assertNotRegex(near['hedged'][1], r'\bboosted\b')
        self.assertIn('epistemic_certainty amplifies', near['hedged'][1])
        self.assertEqual((near['scope_or_limitation'][0], near['epistemic_certainty'][0]), ('hedged', 'evaluative'))
        for name, (against, rule) in near.items():
            self.assertIn(against, (*KEPT, 'epistemic_certainty'))
            self.assertTrue(rule.strip())

    def test_the_nearest_neighbour_of_a_role_is_the_one_the_teachers_gave_in_its_place_most(self):
        role = dict(name='a', boundaries=[('b', 'rule b'), ('c', 'rule c')])
        self.assertEqual(si.nearest_role(role, {'c': 3, 'b': 3, 'd': 9}), ('b', 'rule b'))  # d has no rule; a tie
        self.assertEqual(si.nearest_role(role, {'c': 4, 'b': 3}), ('c', 'rule c'))
        self.assertEqual(si.nearest_role(role, {}), ('b', 'rule b'))
        with self.assertRaisesRegex(Refusal, 'boundary'):
            si.nearest_role(dict(name='a', boundaries=[('other', 'x')]), {})


class PublicFreezeTests(PublicWorld):
    def examples(self, data, name):
        return [self.number(x['text']) for s in data['sections'] for p in s['paragraphs'] for x in p['sentences']
                if name in (x.get('role'), *x.get('marks', []))]

    def test_an_example_has_both_teachers_and_the_tagger(self):
        got, data = self.freeze(sections=12, examples=200)
        shown = 0
        for c in data['candidates']:
            its = self.examples(data, c['name'])
            shown += len(its)
            for i in its:
                self.assertTrue(i % 5 and i % 23)  # B gave another label, the tagger said no, or B is missing
                if c['kind'] == 'role':
                    self.assertTrue(ROLES9[i % 9] == c['name'] and i % 7)
                else:
                    self.assertTrue((i + MARKS9.index(c['name'])) % 3 == 0 and i % 4)
        self.assertEqual(shown, got['examples'])
        both = [t for t in self.table if t['agreed_role'] and t['agreed_role'] != 'other']
        self.assertGreater(len(both), sum(len(self.examples(data, r)) for r in ROLES9[:8]))  # the tagger took some away
        self.assertEqual(self.examples(data, 'other'), [])

    def test_the_reworded_mark_stands_by_definition_only_and_the_dropped_one_in_the_appendix(self):
        got, data = self.freeze(sections=12, examples=200)
        its = {c['name']: c for c in data['candidates']}
        self.assertEqual(list(its), [*ROLES9[:8], 'hedged', 'epistemic_certainty', *KEPT[1:]])
        self.assertEqual([c['name'] for c in data['candidates'] if c.get('definition_only')], ['epistemic_certainty'])
        note = its['epistemic_certainty']['note']
        self.assertIn('agreed least', note)
        # what labels stand behind this head in training, in the figures of MV-122's record and its audit
        for words in ('older name, boosted', '1,201', '6,037', '5 of the 53', 'newer definition',
                      'No example is shown, because no sentence on file was read under the wording shown here'):
            self.assertIn(words, note)
        self.assertEqual(len(re.findall(r'[.?!](?= |$)', note)), 2)  # two plain sentences
        self.assertNotRegex(note, r'kappa|MV-|D-\d|head|column|checkpoint')  # the reader is a writer
        for name in ('epistemic_certainty', 'boosted', 'scope_or_limitation'):
            self.assertEqual(self.examples(data, name), [])
        dropped, = data['dropped']
        self.assertEqual((dropped['kind'], dropped['name']), ('mark', 'scope_or_limitation'))
        self.assertTrue(dropped['reason'] and dropped['definition'] and dropped['test'])
        self.assertEqual((data['not_shown'], data['public_text']), ([], True))
        self.assertNotIn('MV-42', json.dumps(data))
        self.assertEqual((got['candidates'], got['roles'], got['marks'], got['dropped'], got['definition_only'],
                          got['without_example']), (16, 8, 8, 1, 1, 0))
        for c in data['candidates']:
            self.assertEqual(c['question'], si.QUESTIONS[c['kind']].format(name=c['name']))
            self.assertIn(c['fields']['Nearest neighbour'], its)

    def test_the_note_on_the_reworded_mark_is_checked_against_the_labels(self):
        self.make(least='hedged')
        with self.assertRaisesRegex(Refusal, 'agreed least'):
            self.freeze()
        self.assertFalse((self.out/'run').exists())

    def test_both_groups_are_drawn_and_a_section_is_shown_whole(self):
        got, data = self.freeze(sections=2, examples=1)
        self.assertEqual([s['document'][:2] for s in data['sections']], ['ax', 'pg'])
        self.assertEqual((got['sections'], got['arxiv_sections'], got['gutenberg_sections']), (2, 1, 1))
        for s in data['sections']:
            self.assertEqual([len(p['sentences']) for p in s['paragraphs']], [4, 4])
            self.assertTrue(s['heading'].startswith('Heading of '))
        _, data = self.freeze('all', sections=30, examples=200)
        keys = [s['heading'].split()[-2:] for s in data['sections']]
        self.assertEqual(keys, sorted(keys, key=lambda k: ([d for d, _ in self.DOCS].index(k[0]), k[1])))
        self.assertEqual({k[1] for k in keys}, {'s1', 's2', 's3'})  # never the long, the torn or the unlabelled one
        with self.assertRaisesRegex(Refusal, 'group'):
            self.freeze('one', sections=1)
        with self.assertRaisesRegex(Refusal, 'no section'):
            self.freeze('short', longest_words=20)

    def test_a_candidate_with_no_agreed_sentence_is_shown_by_definition_only_and_counted(self):
        self.make(never='compare_or_contrast')
        got, data = self.freeze(sections=12, examples=2)
        only = {c['name']: c['note'] for c in data['candidates'] if c.get('definition_only')}
        self.assertEqual(set(only), {'epistemic_certainty', 'compare_or_contrast'})
        self.assertNotEqual(only['compare_or_contrast'], only['epistemic_certainty'])
        self.assertEqual((got['candidates'], got['definition_only'], got['without_example']), (16, 2, 1))
        self.assertEqual(data['frozen']['without_example'], ['compare_or_contrast'])

    def test_the_record_holds_the_rule_the_parameters_counts_and_hashes_and_no_text(self):
        got, data = self.freeze(examples=3)
        frozen = data['frozen']
        self.assertEqual(frozen['row'], 'MV-124')
        self.assertEqual(frozen['rule'], si.PUBLIC_RULE)
        self.assertEqual(frozen['amendment_2'], si.AMENDMENT_2)
        self.assertEqual(frozen['parameters'], dict(sections=4, examples=3, longest_words=120, seed=7))
        self.assertEqual(frozen['inputs'], {name: hashlib.sha256((self.pool/name).read_bytes()).hexdigest()
                                            for name in si.PUBLIC_SHA})
        self.assertEqual(frozen['wording']['files'], si.WORDING)
        self.assertEqual(frozen['wording']['epistemic_certainty']['legacy_alias'], 'boosted')
        counts = {c['name']: c for c in frozen['candidates']}
        self.assertEqual(len(counts), 16)
        for name, c in counts.items():
            self.assertEqual(c['shown'], len(self.examples(data, name)))
            self.assertLessEqual(c['shown'], min(3, c['in_sections_taken']))
            self.assertLessEqual(c['in_sections_taken'], c['in_sections_that_fit'])
            self.assertLessEqual(c['in_sections_that_fit'], c['agreed_in_sections_that_fit'])
            self.assertLessEqual(c['agreed_in_sections_that_fit'], c['agreed_on_file'])
        self.assertEqual(frozen['too_few_examples'], [n for n, c in counts.items() if 0 < c['shown'] < 3])
        self.assertEqual(got['too_few_examples'], len(frozen['too_few_examples']))
        self.assertEqual(list(frozen['population']['documents_that_fit_by_group']), ['arxiv', 'gutenberg'])  # no set's
        self.assertEqual(frozen['definition_only_by_rule'], ['epistemic_certainty'])
        self.assertEqual(min(frozen['teacher_kappa'], key=frozen['teacher_kappa'].get), 'epistemic_certainty')
        self.assertEqual(got['words'], frozen['words'])
        held = json.dumps(frozen)
        for s in data['sections']:
            self.assertNotIn(s['heading'], held)
            for p in s['paragraphs']:
                for x in p['sentences']:
                    self.assertNotIn(x['text'], held)

    def test_the_first_screen_says_how_to_answer_and_how_many_labels_there_are(self):
        _, data = self.freeze(sections=12, examples=2)
        meta = data['meta']
        self.assertEqual(next(iter(meta.values())), CAVEAT)  # the caveat stays where it is: first
        self.assertEqual(list(meta)[1:3], ['How to answer', 'Scheme'])
        for answer in rs.HINTS:
            self.assertIn(answer, meta['How to answer'])
        self.assertIn('highlighted sentence', meta['How to answer'])
        self.assertTrue(meta['Scheme'].startswith('16 labels: 8 roles '))
        self.assertIn(' and 8 marks ', meta['Scheme'])
        self.assertIn('15 are shown on example sentences, 1 by its definition only', meta['Scheme'])
        self.make(never='compare_or_contrast')  # the figures are counted, not written down
        _, data = self.freeze('fewer', sections=12, examples=2)
        self.assertIn('14 are shown on example sentences, 2 by their definition only', data['meta']['Scheme'])
        rs.page_data(data)  # and the builder takes it: no candidate is named above the text

    def test_each_section_names_its_document_with_title_url_and_licence(self):
        _, data = self.freeze(sections=12, examples=2)
        self.assertEqual({s['document'][:2] for s in data['sections']}, {'ax', 'pg'})
        for s in data['sections']:
            doc, arxiv = s['document'], s['document'].startswith('ax')
            self.assertEqual(s['source'], dict(
                title=f'Title of {doc}', note='excerpt, converted; formulas dropped',
                url=f'https://x.invalid/abs/{doc}' if arxiv else f'https://x.invalid/{doc}',  # abs_url where there is one
                licence='CC BY 4.0' if arxiv else 'Public Domain (Project Gutenberg)'))
        held = json.dumps(data['frozen'])
        self.assertNotIn('Title of', held)  # the record of the freeze holds no title

    def test_the_caveat_and_the_licence_of_each_shown_document_stand_under_the_title(self):
        _, data = self.freeze(sections=2, examples=1)
        self.assertIn(CAVEAT, data['meta'].values())
        text = ' | '.join(data['meta'].values())
        for s in data['sections']:
            self.assertIn(f"{s['document']}v1", text)
        self.assertIn('CC BY 4.0', text)
        self.assertIn('Public Domain (Project Gutenberg)', text)
        self.assertNotIn('ax2v1' if data['sections'][0]['document'] == 'ax1' else 'ax1v1', text)  # shown ones only

    def test_the_seed_gives_the_bytes_and_a_count_writes_nothing(self):
        got, _ = self.freeze()
        self.freeze('again')
        self.freeze('third', seed=8, examples=1)
        self.freeze('fourth', seed=9, examples=1)
        raw = lambda name: (self.out/name/'freeze.json').read_bytes()
        self.assertEqual(raw('run'), raw('again'))
        self.assertNotEqual(raw('third'), raw('fourth'))
        with self.pinned():
            counted = si.public_freeze(self.out/'count', sections=4, examples=2, longest_words=120, seed=7,
                                       source=self.pool, count_only=True)
        self.assertEqual(counted, got)
        self.assertFalse((self.out/'count').exists())
        with self.assertRaisesRegex(Refusal, 'exists'):
            self.freeze()

    def test_it_reads_the_pinned_files_of_the_public_pool_and_nothing_outside_it(self):
        with self.assertRaisesRegex(Refusal, 'pinned'):  # the real hashes do not fit the invented files
            si.public_freeze(self.out/'run', sections=4, examples=2, longest_words=120, seed=7, source=self.pool)
        path = self.pool/'sections.jsonl'
        elsewhere = self.pool.parent/'elsewhere.jsonl'
        path.rename(elsewhere)
        with self.assertRaisesRegex(Refusal, 'sections.jsonl'):
            self.freeze()
        path.symlink_to(elsewhere)  # the same bytes, kept outside the pool
        with self.assertRaisesRegex(Refusal, 'outside'):
            self.freeze()
        path.unlink()
        elsewhere.rename(path)
        row = json.loads((self.pool/'labels_B.jsonl').read_text().splitlines()[0])
        row['sentences'][0]['role'] = 'other' if row['sentences'][0]['role'] != 'other' else ROLES9[0]
        with (self.pool/'labels_B.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        with self.assertRaisesRegex(Refusal, 'label files'):  # the joined table is not what the teachers said
            self.freeze()
        self.assertFalse(self.out.exists())

    def test_from_the_public_freeze_to_the_page(self):
        _, data = self.freeze(sections=6, examples=2)
        out, root, template = self.out/'run', self.out/'pages', self.out/'index.html'
        template.write_bytes(b'<!doctype html><script type="application/json" id="review-data">\n{}\n</script>')
        with mock.patch.multiple(rp, TEMPLATE=template, code_commit=lambda: dict(commit='c' * 40, dirty=False)), \
                mock.patch.object(rs, 'TEMPLATE_SHA', hashlib.sha256(template.read_bytes()).hexdigest()):
            got = rs.build(out, root, 'scheme-public-r313')
        self.assertEqual((got['candidates'], got['dropped'], got['definition_only']), (16, 1, 1))
        self.assertEqual(got['sections'], len(data['sections']))  # at most six, and no more than the examples need
        self.assertLessEqual(got['sections'], 6)
        self.assertEqual(got['examples'], sum(c['shown'] for c in data['frozen']['candidates']))
        self.assertEqual(got['words'], data['frozen']['words'])
        page = (root/'pages/scheme-public-r313.html').read_text(encoding='utf-8')
        doc = json.loads(page[page.index('{'):page.rindex('}') + 1])
        self.assertIn(CAVEAT, doc['meta'].values())
        self.assertEqual(got['sources'], got['sections'])  # the check of public text passes on the freeze as made
        self.assertEqual([(a['kind'], a['title']) for a in doc['annotations'] if a['side'] == 'left'],
                         [('source', f"Title of {s['document']}") for s in data['sections']])
        self.assertEqual([b['text'] for b in doc['blocks'] if b['type'] == 'h2'][-2:],
                         ['Shown by definition only', 'Candidates dropped by the last revision of the scheme'])
        self.assertNotIn(si.PUBLIC_RULE, page)

    def test_the_command_takes_the_public_pool_only_and_prints_counts(self):
        args = ['--out', str(self.out/'run'), '--sections', '4', '--examples', '2', '--longest-words', '120',
                '--seed', '7']
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            si.main([*args, '--count-only'])  # a count belongs to the public freeze
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            si.main([*args, '--public', '--source', str(self.pool)])  # no other place can be named
        for more, written in ((['--count-only'], False), ([], True)):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed), self.pinned(), mock.patch.object(si, 'PUBLIC', self.pool):
                si.main([*args, '--public', *more])
            self.assertTrue(all(isinstance(x, int) for x in json.loads(printed.getvalue()).values()))
            self.assertEqual((self.out/'run'/'freeze.json').exists(), written)


class WholeSentenceTests(unittest.TestCase):
    """Planner Amendment 2 (round 257), on invented sentences: which section is passed over and which sentence can
    be an example. No data."""

    def test_a_sentence_with_a_gap_where_something_was_dropped(self):
        for text, gap in (('The value of , as shown, is small.', True), ('The value is small .', True),
                          ('It holds for all ; the rest follows.', True), ('We write : the rest follows.', True),
                          ('The term (see above ) is small.', True), ('The term ( see above) is small.', True),
                          ('The term () is small.', True), ('The term is small  ,  as shown.', True),
                          ('The term (see above) is small, as shown; it holds: always.', False),
                          ('A list: one, two (three).', False), ('It costs 3.5 units (about).', False)):
            with self.subTest(text):
                self.assertEqual(si.has_gap(text), gap)

    def test_a_section_is_passed_over_for_one_such_sentence_labelled_or_not(self):
        section = lambda *frame: dict(paragraphs=[dict(text=' '.join(frame[:2]), frame=list(frame[:2])),
                                                  dict(text=' '.join(frame[2:]), frame=list(frame[2:]))])
        self.assertTrue(si.clean_section(section('One is here.', 'Two is here.', 'Three (see four) is here.')))
        self.assertFalse(si.clean_section(section('One is here.', 'Two is here.', 'Three ( ) is here.')))
        self.assertFalse(si.clean_section(section('One is , here.', 'Two is here.', 'Three is here.')))
        # the sentence is read as the page shows it: a line break is whitespace like any other
        self.assertFalse(si.clean_section(section('One is here.', 'Two is\n. here', 'Three is here.')))
        # words between two sentences are not a sentence, and the rule is on the sentences
        self.assertTrue(si.clean_section(dict(paragraphs=[dict(text='One is here. , Two is here.',
                                                               frame=['One is here.', 'Two is here.'])])))

    def test_an_example_is_a_whole_sentence(self):
        for text, whole in (
                ('This sentence has eight words in it, exactly.', True),
                ('This sentence has only the seven words.', False),  # fewer than 8 words
                ('this sentence starts low but has eight words now.', False),
                ('(This sentence starts in a bracket and runs on.', False),
                ('“This sentence starts in a quote and runs on.', True),
                ('3 of the sentences start with a number here.', True),
                ('Is this sentence a question of eight words then?', True),
                ('This sentence ends in a cry of eight words!', True),
                ('This sentence has no stop at its very end', False),
                ('This sentence ends in a bracket after the stop.)', False),
                ('This sentence ends in a quote after the stop.”', False),
                ('This sentence is cut where it points to Fig.', False),
                ('This sentence is cut where it points to fig.', False),  # upper and lower case alike
                ('This sentence is cut where it points to (Eq.', False),
                ('This sentence is cut where it points to Sec.', False),
                ('This sentence is cut where it points to Ref.', False),
                ('This sentence is cut where it points to Tab.', False),
                ('This sentence is cut after a few examples, e.g.', False),
                ('This sentence is cut after it says more, i.e.', False),
                ('This sentence is cut where it points away, cf.', False),
                ('This sentence is cut in a comparison of one vs.', False),
                ('This sentence is cut after the names Roe et al.', False),
                ('This sentence ends in a word that is final.', True),  # an ordinary word, no abbreviation
                ('This sentence ends in a word about a config.', True),
                ('This   sentence\nhas eight words once it is shown.', True)):
            with self.subTest(text):
                self.assertEqual(si.whole_sentence(text), whole)

    def test_an_example_starts_with_an_uppercase_letter_or_an_opening_quote(self):
        """Planner Amendment 3 (b2), first half: the start of a whole sentence as D-047 has it."""
        for text, starts in (
                ('This sentence starts with an uppercase letter here.', True),
                ('Élan is a word that starts this sentence here.', True),
                ('“This sentence starts in a curly quote and runs on.', True),
                ('"This sentence starts in a straight quote and runs on.', True),
                ("'This sentence starts in a single quote and runs on.", True),
                ('‘This sentence starts in a single curly quote here.', True),
                ('«This sentence starts in an angle quote and runs on.', True),
                ('„This sentence starts in a low quote and runs on.', True),
                ('[12] show that this sentence starts with a citation number.', False),
                ('[12], [13] show that this sentence starts with two of them.', False),
                ('3 of the sentences start with a number here.', False),
                ('12 This sentence starts with the number of a footnote.', False),
                ('_This_ sentence starts with the mark of italics here.', False),
                ('this sentence starts low but has eight words now.', False),
                ('(This sentence starts in a bracket and runs on.', False),
                ('”This sentence starts in a closing quote and runs on.', False),
                ('—This sentence starts with a dash and then runs on.', False),
                ('  \n This sentence starts uppercase once it is shown.', True)):
            with self.subTest(text):
                self.assertEqual(si.starts_whole(text), starts)

    def test_a_sentence_cut_at_an_abbreviation(self):
        for text, cut in (('As shown by Roe et al.', True), ('It is seen in Fig.', True), ('It is seen in (Eq.', True),
                          ('See Sec.', True), ('See Ref.', True), ('See Tab.', True), ('Some of them, e.g.', True),
                          ('That is, i.e.', True), ('For more, cf.', True), ('One vs.', True), ('See FIG.', True),
                          ('This one is final.', False), ('It is a config.', False), ('It ends here.', False),
                          ('It ends with et al. and then goes on.', False), ('It is seen in\n Fig.', True)):
            with self.subTest(text):
                self.assertEqual(si.cut_at_abbreviation(text), cut)

    def test_the_second_half_of_a_cut_sentence_is_no_example(self):
        """Planner Amendment 3 (b2), second half, on the sentences of one section in reading order."""
        good = 'This sentence has eight words in it, exactly.'
        cited = '[12] show that this sentence starts with a citation number.'
        frame = ['A method like this was proposed by Roe et al.',  # 0: cut (no example by Amendment 2 already)
                 good,                                               # 1: whole, but the sentence before it is cut
                 good,                                               # 2: the sentence before it is whole
                 'short',                                            # 3: not whole, but not cut at an abbreviation
                 good,                                               # 4: so this one may be an example
                 'This sentence has eight words and ends in Fig.',   # 5: cut
                 cited,                                              # 6: after a cut and no uppercase start
                 cited,                                              # 7: after a whole sentence, no uppercase start
                 good]                                               # 8: after a sentence that only starts badly
        self.assertEqual([si.may_be_example(frame, i) for i in range(len(frame))],
                         [False, False, True, False, True, False, False, False, True])
        self.assertTrue(si.may_be_example([good], 0))  # the first sentence of a section has none before it
        self.assertFalse(si.may_be_example(['See the result in fig.', good], 1))  # upper and lower case alike
        self.assertTrue(si.may_be_example(['This sentence ends in a word that is final.', good], 1))


class Rough(PublicWorld):
    """The invented pool with rough text: by its number (modulo 16) a sentence is short (1), starts low (2) or in
    a bracket (12), has no stop (4), is cut at an abbreviation (5, 6, 8, 9), ends in an ordinary word that looks
    like one (13) or is a question (14); every document has a section in which one unlabelled sentence has a gap."""
    GAPS = {'ax1': 'here , in', 'ax2': 'here ( in', 'pg1': 'here () in', 'pg2': 'here in plain words .'}
    BAD = (1, 2, 4, 5, 6, 8, 9, 12)

    def names(self, doc) -> list:
        return [*super().names(doc), 'gap']

    def sentence(self, i, doc, name) -> str:
        stem = f'Sentence {i} of {doc} {name}'
        if name == 'gap' and i % 4 == 3:  # the last of each four is unlabelled
            return f'{stem} stands {self.GAPS[doc]} plain words.'.replace('words . plain words.', 'words .')
        return {1: f'{stem}.', 2: f'sentence {i} of {doc} {name} stands here in plain words.',
                12: f'({stem} stands here in plain words.', 4: f'{stem} stands here in plain words',
                5: f'{stem} stands here as shown in Fig.', 6: f'{stem} stands here as said by Roe et al.',
                13: f'{stem} stands here and this is final.', 8: f'{stem} stands here in plain words, e.g.',
                9: f'{stem} stands here, as others say (cf.',
                14: f'{stem} stands here in plain words?'}.get(i % 16, super().sentence(i, doc, name))


class PublicAmendment2Tests(Rough):
    def examples(self, data, name):
        return [self.number(x['text']) for s in data['sections'] for p in s['paragraphs'] for x in p['sentences']
                if name in (x.get('role'), *x.get('marks', []))]

    def test_a_section_with_a_gap_is_passed_over_and_counted(self):
        got, data = self.freeze(sections=30, examples=200)
        shown = {s['heading'].split()[-1] for s in data['sections']}
        self.assertEqual(shown, {'s1', 's2', 's3'})  # never a section with a gap, though its labelled sentences are fine
        population = data['frozen']['population']
        self.assertEqual(population['passed_over_for_a_gap'], 4)
        self.assertEqual(population['passed_over_for_a_gap_by_group'], dict(arxiv=2, gutenberg=2))
        self.assertEqual(population['sections_that_fit'], 12)
        self.assertEqual(population['sections_that_fit_by_group'], dict(arxiv=6, gutenberg=6))
        self.assertEqual(population['documents_that_fit_by_group'], dict(arxiv=2, gutenberg=2))
        self.assertEqual((got['sections_that_fit_arxiv'], got['sections_that_fit_gutenberg'],
                          got['documents_that_fit_arxiv'], got['documents_that_fit_gutenberg'],
                          got['passed_over_for_a_gap']), (6, 6, 2, 2, 4))

    def test_only_a_whole_sentence_is_an_example_and_the_others_stay_in_the_text(self):
        got, data = self.freeze(sections=30, examples=200)
        seen = set()
        for c in data['candidates']:
            for i in self.examples(data, c['name']):
                self.assertNotIn(i % 16, self.BAD)
                seen.add(i % 16)
        self.assertLessEqual({13, 14, 0}, seen)  # an ordinary last word and a question are examples
        for s in data['sections']:  # a sentence that is no example is still shown: the section is whole
            self.assertEqual([len(p['sentences']) for p in s['paragraphs']], [4, 4])
        texts = [x['text'] for s in data['sections'] for p in s['paragraphs'] for x in p['sentences']]
        self.assertTrue(any(t.endswith('Fig.') for t in texts) and any(t[0] == '(' for t in texts))
        counts = data['frozen']['candidates']
        self.assertTrue(any(c['in_sections_that_fit'] < c['agreed_in_sections_that_fit'] for c in counts))
        self.assertEqual(got['fewest_eligible_examples'],
                         min(c['in_sections_that_fit'] for c in counts if c['name'] != 'epistemic_certainty'))
        self.assertEqual(got['examples'], sum(c['shown'] for c in counts))
        for c in counts:
            self.assertEqual(c['shown'], len(self.examples(data, c['name'])))

    def test_the_rules_are_in_the_record_of_the_freeze(self):
        _, data = self.freeze()
        for words in ('SECTION', 'EXAMPLE', 'at least 8 words', 'Fig.', 'al.', 'SOURCE'):
            self.assertIn(words, si.AMENDMENT_2)
        self.assertEqual(data['frozen']['amendment_2'], si.AMENDMENT_2)
        self.assertEqual(data['frozen']['rule'], si.PUBLIC_RULE)  # the first rule stands as it was written
        self.assertTrue(si.PUBLIC_RULE.startswith('Written before any text was looked at. SCHEME: the 8 roles'))
        self.assertEqual(hashlib.sha256(si.PUBLIC_RULE.encode()).hexdigest(),
                         'a938f9a523a8a29964039a732ec99003f3bee503287fea28f91fd4a893f72b28')


class Rougher(Rough):
    """The rough pool with what Planner Amendment 3 is about. By its number modulo 32 a sentence starts with a
    citation number (29) or with an opening quote (30); 27, the unlabelled last sentence of a first paragraph, is
    cut at an abbreviation, and 28, the first of the next paragraph, is plain. Modulo 16, 10 is plain and stands
    directly after a sentence cut at an abbreviation (9); 0 opens a section, after the unlabelled last sentence of
    the section before, which is cut where its number is 15 modulo 16. (A section is drawn only if it gives an
    example, so each of these stands in a section that still gives one.)"""

    def sentence(self, i, doc, name) -> str:
        stem = f'Sentence {i} of {doc} {name}'
        if name == 'gap':
            return super().sentence(i, doc, name)
        if i % 16 == 15 or i % 32 == 27:
            return f'{stem} stands here as said by Roe et al.'
        return {29: f'[3] {stem} stands here in plain words.', 30: f'“{stem} stands here in plain words.',
                28: f'{stem} stands here in plain words.'}.get(i % 32, super().sentence(i, doc, name))


class PublicAmendment3Tests(Rougher):
    def examples(self, data, name):
        return [self.number(x['text']) for s in data['sections'] for p in s['paragraphs'] for x in p['sentences']
                if name in (x.get('role'), *x.get('marks', []))]

    def test_an_example_starts_whole_and_does_not_follow_a_cut_sentence(self):
        got, data = self.freeze(sections=30, examples=200)
        seen = {i for c in data['candidates'] for i in self.examples(data, c['name'])}
        self.assertTrue(seen)
        for i in seen:
            self.assertNotEqual(i % 32, 29, i)  # starts with a citation number
            self.assertNotEqual(i % 16, 10, i)  # the second half of a sentence cut at "(cf."
            self.assertNotEqual(i % 32, 28, i)  # the same, where the cut sentence ends the paragraph before
            self.assertTrue(i % 32 == 28 or i % 16 not in self.BAD, i)  # and Amendment 2 holds as before
        self.assertLessEqual({0, 13, 14, 30}, {i % 32 for i in seen})  # a section's first sentence; an opening quote
        texts = [x['text'] for s in data['sections'] for p in s['paragraphs'] for x in p['sentences']]
        for s in data['sections']:  # a sentence that is no example is still shown: the section is whole
            self.assertEqual([len(p['sentences']) for p in s['paragraphs']], [4, 4])
        self.assertTrue(any(t.startswith('[3] ') for t in texts) and any(t.endswith('et al.') for t in texts))

    def test_the_counts_say_what_each_rule_took(self):
        got, data = self.freeze(sections=30, examples=200)
        counts = [c for c in data['frozen']['candidates'] if c['name'] != 'epistemic_certainty']
        for c in counts:
            self.assertLessEqual(c['in_sections_that_fit'], c['whole_in_sections_that_fit'])
            self.assertLessEqual(c['whole_in_sections_that_fit'], c['agreed_in_sections_that_fit'])
            self.assertEqual(c['shown'], c['in_sections_that_fit'])  # every section drawn, every example kept
            self.assertEqual(c['shown'], len(self.examples(data, c['name'])))
        self.assertTrue(any(c['in_sections_that_fit'] < c['whole_in_sections_that_fit'] for c in counts))
        self.assertTrue(any(c['whole_in_sections_that_fit'] < c['agreed_in_sections_that_fit'] for c in counts))
        took = data['frozen']['no_example_by_amendment_3']  # a sentence counts once for each label it carries
        self.assertEqual(set(took), {'start', 'after_a_cut', 'both'})
        self.assertGreater(took['start'], 0)
        self.assertGreater(took['after_a_cut'], 0)
        self.assertEqual(took['both'], 0)
        self.assertEqual(sum(c['whole_in_sections_that_fit'] - c['in_sections_that_fit'] for c in counts),
                         took['start'] + took['after_a_cut'] - took['both'])
        self.assertEqual(got['fewest_eligible_examples'], min(c['in_sections_that_fit'] for c in counts))
        self.assertEqual(got['examples'], sum(c['shown'] for c in counts))

    def test_the_rule_is_in_the_record_of_the_freeze_beside_the_two_before_it(self):
        _, data = self.freeze()
        for words in ('Planner Amendment 3', 'uppercase letter or an opening quotation mark', 'D-047',
                      'the sentence before it in the same section', 'Nothing else changes'):
            self.assertIn(words, si.AMENDMENT_3)
        frozen = data['frozen']
        self.assertEqual(frozen['amendment_3'], si.AMENDMENT_3)
        self.assertEqual((frozen['rule'], frozen['amendment_2']), (si.PUBLIC_RULE, si.AMENDMENT_2))
        self.assertEqual(hashlib.sha256(si.AMENDMENT_2.encode()).hexdigest(),  # as the second freeze holds it
                         '71a8e179adfa0928e103c3e2004bc4b7cc2869d8118fc02b3fe1d23c79b4b048')
        held = json.dumps(frozen)
        for s in data['sections']:
            for p in s['paragraphs']:
                for x in p['sentences']:
                    self.assertNotIn(x['text'], held)


class BestSetTests(unittest.TestCase):
    """The choice of the sections, against a plain enumeration on invented counts. No data."""

    def brute(self, rows, least, most):
        best = None
        for size in range(1, len(rows) + 1):
            for its in itertools.combinations(range(len(rows)), size):
                words = sum(rows[k][1] for k in its)
                if len({rows[k][0] for k in its}) < size or not least <= words <= most:
                    continue
                have = Counter()
                for k in its:
                    have.update(rows[k][2])
                score = (sum(n >= 1 for n in have.values()), sum(n >= 2 for n in have.values()), -words,
                         [k in its for k in range(len(rows))])  # a tie: the earliest section in which they differ
                best = max(best, (score, its)) if best else (score, its)
        return list(best[1]) if best else None

    def test_it_is_the_set_that_a_plain_enumeration_finds(self):
        rng = np.random.default_rng(3)
        for _ in range(60):
            rows = [(f'd{rng.integers(5)}', int(rng.integers(2, 9)) * 10,
                     {x: int(n) for x, n in zip('abcdef', rng.integers(0, 3, 6)) if n}) for _ in range(9)]
            for least, most in ((100, 140), (0, 90), (150, 160)):
                self.assertEqual(si.best_set(rows, least, most), self.brute(rows, least, most))

    def test_labels_then_second_examples_then_fewer_words_then_the_order(self):
        rows = [('a', 50, {'x': 1}), ('b', 50, {'x': 1}), ('c', 60, {'x': 2}), ('d', 90, {'x': 1, 'y': 1})]
        self.assertEqual(si.best_set(rows, 0, 90), [3])
        self.assertEqual(si.best_set(rows, 0, 60), [2])
        self.assertEqual(si.best_set(rows, 0, 50), [0])
        self.assertIsNone(si.best_set(rows, 0, 40))
        self.assertIsNone(si.best_set([('a', 50, {'x': 1}), ('a', 50, {'y': 1})], 100, 100))  # one document


FINAL_CAVEAT = 'LLM-built; no person has checked a label on a sentence'  # two roles are accepted (D-151)
FINAL_RULE_SHA = 'a0d35c98285688ba30fa52b3fa2548863fa66200f47f1c0e1f50730ae006f489'  # as frozen in the first build
FINAL_AMENDMENT_1_SHA = '738b4e01b3a431701b6d6d5cfa7f9d180fbb20b98680fb875e13dbd04bc13b8c'  # as frozen in the second


class FinalWorld(Rougher):
    """An invented copy of what the final short page is made from: MV-127's round 1 with arXiv, Gutenberg and private
    rows, both readers' journals, the wordings and the stored results. Sentence ``n`` has role ``1 + n % 8`` under M
    from Gemma; Qwen differs where ``n % 5 == 0`` and gives none if also ``n % 23 == 0``. Mark ``j`` is a yes of Gemma
    where ``(n + j) % 3 == 0``, of Qwen also only where ``n % 4`` (the candidate: 1 or 2), and Qwen is unsure where
    ``n % 23 == 0``. Under P and C, under N and in every second reading both readers agree on something else, which must
    never be shown."""
    DOCS = (*((f'ax{k}', 'arxiv') for k in range(1, 9)), ('pg1', 'gutenberg'), ('pv1', 'private'))
    GAPS = {doc: 'here , in' for doc, _ in DOCS}
    STEPS = ((240, 330), (0, 240), (0, 160))
    HEADINGS = {'thanks': 'Funding and Acknowledgements'}
    TASKS = {'signposting': 'signposting_or_metadiscourse', 'cites_source:P': 'cites_source',
             'comparative_or_contrastive:P': 'comparative_or_contrastive'}

    def names(self, doc) -> list:
        return ['s1', 's2', 's3', 'gap', 'short', 'thanks'] + ['torn'] * (doc == 'ax2') + ['long'] * (doc == 'ax1')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.out = Path(tmp.name)/'output', Path(tmp.name)/'out'
        rows, n = [], 0
        for doc, source in self.DOCS:
            for name in self.names(doc):
                paragraphs = []
                for k in range(1 if name == 'short' else 2):
                    frame = [self.sentence(n + i, doc, name) for i in range(4)]
                    n += 4
                    paragraphs.append(dict(text=' '.join(frame[:-1] if name == 'torn' else frame), frame=frame))
                if name == 'long':
                    paragraphs.append(dict(text='filler ' * 1300, frame=[]))
                whole = sum(len(p['frame']) for p in paragraphs)
                for stretch in {'s2': ([0, 5], [5, 8]), 's3': ([2, 8],)}.get(name, ([0, whole],)):
                    rows.append(dict(doc=doc, section=name, area=f'{source}_x', use='main', paragraphs=paragraphs,
                                     heading=self.HEADINGS.get(name, f'Heading of {doc} {name}'), stretch=stretch,
                                     source=source))
        self.rows = rows
        self.manifest = [dict(doc_id=doc, source=source, title=f'Title of {doc}', url=f'https://x.invalid/{doc}',
                              abs_url=f'https://x.invalid/abs/{doc}', license='CC BY 4.0')
                         for doc, source in self.DOCS if source != 'private']
        self.kappa = dict.fromkeys((*d132.ROLES, *d132.SEVEN_MARKS, 'scope_or_limitation', own.CANDIDATE), 0.7)
        self.write()
        env = mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease'})
        env.start()
        self.addCleanup(env.stop)

    def codes(self, reader, task, i, again=False):
        """The stored answer of a reader on sentence ``i``."""
        if task in ('P', 'M', 'C'):
            if task != 'M' or again:
                return 1 + (i + 3) % 8
            return 1 + i % 8 if reader == 'gemma' or i % 5 else None if i % 23 == 0 else 1 + (i + 1) % 8
        if task.endswith(':N') or again:
            return 'yes'
        j = MARKS_READ.index(self.TASKS.get(task, task))
        yes = (i + j) % 3 == 0 and (reader == 'gemma' or i % 4 in ((1, 2) if task == own.CANDIDATE else (1, 2, 3)))
        return 'unsure' if reader == 'qwen' and i % 23 == 0 else 'yes' if yes else 'no'

    def journal(self, path, reader, jobs, rows):
        frames = [[s for p in r['paragraphs'] for s in p['frame']] for r in rows]
        d132.write_rows(path, [dict(event='header')] + [dict(j, event='job', status='ok', labels=[
            self.codes(reader, j['task'], self.number(frames[j['row']][i]), j['stage'] == 'again')
            for i in range(*j['chunk'])]) for j in jobs])

    def put(self, name, data):
        path = self.root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())

    def write(self):
        shutil.rmtree(self.root, ignore_errors=True)
        self.put('moves/mv127-r313/round-1.jsonl', d132.row_bytes(self.rows))
        self.put('moves/mv127-r313/arms.json', d132.arms_bytes())
        self.put('moves/mv128-r313/marks.json', own.files()['marks.json'])
        self.put('public-mv127/manifest.json', dict(documents=self.manifest))
        roles = lambda add: dict(pooled=dict(arms=dict(M=dict(roles={
            r: dict(kappa=self.kappa.get((add, r), self.kappa[r]), ci95=[0.51, 0.79]) for r in d132.ROLES}))))
        figure = lambda m, its: self.kappa.get((its, m), self.kappa[m])
        marks = [*d132.SEVEN_MARKS, 'scope_or_limitation']
        self.put('moves/mv127-r313/results-round-1.json', roles('first') | dict(
            certainty=dict(list_agreement=0.987988, shared_answers=333, sentences=338, outcome='word_list'),
            marks=dict(candidates={m: dict(reader_against_reader=dict(kappa=figure(m, 'latest')))
                                   for m in ('cites_source', 'comparative_or_contrastive')})))
        self.put('moves/mv127-r313/results-round-2.json', roles('second') | dict(decision=dict(status='frozen', frozen='M')))
        self.put('moves/mv128-r313/results.json', dict(
            decision=dict(outcome='shown_to_the_operator_as_a_candidate'), scopes=dict(pooled=dict(marks={
                m: dict(kappa=figure(m, 'latest'), sentences=1000, both_yes=200, only_first=150, only_second=20)
                for m in own.marks()}))))
        for name in ('mv67', 'mv78'):
            self.put(f'moves/{name}-r313/run/report.json', dict(marks=[dict(name=m, kappa=figure(m, name)) for m in marks]))
        self.put('public-ood-eval/results.json', dict(teacher_agreement=dict(marks={
            m: dict(kappa=figure(m, 'public')) for m in marks})))
        for reader in d132.READERS:
            for stage in ('round1', 'marks'):
                self.journal(self.root/f'moves/mv127-r313/run/{stage}-{reader}.jsonl', reader,
                             d132.build_jobs(stage, self.rows), self.rows)
            self.journal(self.root/f'moves/mv128-r313/run/main-{reader}.jsonl', reader,
                         own.build_jobs('main', self.rows), self.rows)

    def pinned(self):
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        return mock.patch.object(si, 'FINAL_SHA', {name: digest(self.root/name) for name in si.FINAL_SHA})

    def candidates(self, name='run', **changes):
        with self.pinned():
            got = si.final_candidates(self.out/name, source=self.root, **changes)
        path = self.out/name/si.CANDIDATES
        return got, d132.load_rows(path) if path.exists() else None

    def read(self, name='run', less=()):
        """Both readers' answers to the two new marks; for a mark in ``less`` Qwen says unsure too often."""
        rows = d132.load_rows(self.out/name/si.CANDIDATES)
        for reader in d132.READERS:
            path = self.out/name/'run'/f'two-{reader}.jsonl'
            self.journal(path, reader, two.build_jobs('two', rows), rows)
            if less and reader == 'qwen':
                its = d132.load_rows(path)
                for x in its:
                    if x.get('task') in less:
                        x['labels'] = ['unsure', *x['labels'][1:]]
                path.write_bytes(d132.row_bytes(its))

    def final(self, name='run', less=(), **changes):
        if not (self.out/name/si.CANDIDATES).exists():
            self.candidates(name)
            self.read(name, less)
        with self.pinned():
            got = si.final_freeze(self.out/name, **(dict(seed=7, steps=self.STEPS) | changes), source=self.root)
        path = self.out/name/'freeze.json'
        return got, json.loads(path.read_bytes()) if path.exists() else None

    def examples(self, data, name):
        return [self.number(x['text']) for s in data['sections'] for p in s['paragraphs'] for x in p['sentences']
                if name in (x.get('role'), *x.get('marks', []))]


class FinalCandidatesTests(FinalWorld):
    """Which sections may be shown and are read for the two new marks."""

    def test_only_clean_arxiv_sections_of_sixty_words_or_more_are_taken(self):
        got, rows = self.candidates()
        self.assertEqual({(r['doc'][:2], r['section']) for r in rows}, {('ax', 's1'), ('ax', 's2'), ('ax', 's3')})
        self.assertEqual((got['sections'], got['documents'], got['rows']), (24, 8, 32))
        self.assertEqual(got['passed_over'], dict(too_long=1, sentence_not_in_paragraph=1, gap=8,
                                                  under_60_words=8, side_matter=8, no_licence=0))
        self.assertEqual(si.MIN_SECTION_WORDS, 60)

    def test_a_private_or_gutenberg_row_is_dropped_before_anything_but_its_source_is_read(self):
        self.candidates()
        for name in (si.CANDIDATES, si.CANDIDATES_RECORD):
            held = (self.out/'run'/name).read_text()
            self.assertFalse(re.search(r'pv1|pg1', held), name)
        for r in self.rows:  # whatever else such a row holds, even nothing, the outcome is the same
            if r['source'] != 'arxiv':
                for key in set(r) - {'source', 'stretch'}:
                    del r[key]
        path = self.root/'moves/mv127-r313/round-1.jsonl'
        path.write_bytes(d132.row_bytes(self.rows))
        self.candidates('bare')
        self.assertEqual(*((self.out/name/si.CANDIDATES).read_bytes() for name in ('run', 'bare')))

    def test_a_document_without_a_licence_is_not_taken_and_an_unknown_one_refuses(self):
        self.manifest[0]['license'] = ''
        self.write()
        got, rows = self.candidates()
        self.assertNotIn('ax1', {r['doc'] for r in rows})
        self.assertEqual(got['passed_over']['no_licence'], 3)
        self.manifest.pop(1)
        self.write()
        with self.assertRaisesRegex(Refusal, 'manifest'):
            self.candidates('other')

    def test_a_heading_of_side_matter(self):
        for text in ('Funding', 'Acknowledgments', '7 Acknowledgements', 'Author Contributions', 'Authors’ contributions',
                     'Competing interests', 'Conflict of Interest', 'Data availability', 'Data and code availability',
                     'Availability of data and materials', 'CRediT author contribution statement'):
            self.assertTrue(si.side_matter(text), text)
        for text in ('Data', 'Our contributions', 'Available methods', 'Results', '', None, 'Interest rates'):
            self.assertFalse(si.side_matter(text), text)

    def test_the_jobs_are_round_1s_chunks_of_those_rows_once_for_each_mark(self):
        got, rows = self.candidates()
        jobs = two.build_jobs('two', rows)
        places = {(j['unit'], *j['chunk']): (self.rows[j['row']]['doc'], self.rows[j['row']]['section'])
                  for j in d132.build_jobs('round1', self.rows) if j['stage'] == 'first'}
        for j in jobs:
            r = rows[j['row']]
            self.assertEqual(places[(j['unit'], *j['chunk'])], (r['doc'], r['section']))
        self.assertEqual(Counter(j['task'] for j in jobs), dict.fromkeys(('hedged', 'quantified'), got['jobs'] // 2))
        self.assertEqual({j['stage'] for j in jobs}, {'first'})
        firsts = Counter(j['task'] for j in jobs[::2])
        self.assertLessEqual(abs(firsts['hedged'] - firsts['quantified']), 1)  # the order is balanced
        self.assertEqual(sum(b - a for j in jobs for a, b in [j['chunk']]), 2 * got['sentences_to_read'])

    def test_it_is_made_once_and_a_count_writes_nothing(self):
        counted, rows = self.candidates(count_only=True)
        self.assertIsNone(rows)
        self.assertFalse((self.out/'run').exists())
        self.assertEqual(self.candidates()[0], counted)
        with self.assertRaisesRegex(Refusal, 'exist'):
            self.candidates()

    def test_a_changed_input_refuses(self):
        with self.pinned():
            for name in si.FINAL_SHA:
                path = self.root/name
                data = path.read_bytes()
                path.write_bytes(data + b'\n')
                with self.subTest(name), self.assertRaisesRegex(Refusal, 'pinned'):
                    si.final_candidates(self.out/'run', source=self.root)
                path.write_bytes(data)


class TwoMarksTests(FinalWorld):
    """The one new reading: the present wording, MV-127's prompt, parser and journal, the candidate rows only."""

    class Client:
        def __init__(self):
            self.calls = []

        def probe_model(self, alias):
            return {'max_model_len': 32768}

        def chat(self, alias, prompt, *, max_tokens, timeout):
            self.calls.append(prompt)
            asked = len(_asked(prompt))
            return {'text': '\n'.join(f'{k}: yes' for k in range(1, asked + 1)), 'finish_reason': 'stop', 'cut': False,
                    'seconds': 0.0, 'model': 'qwen3.8-27b' if 'qwen' in alias else alias}

    def ask(self, reader='gemma', model='c2.gemma-26b'):
        client = self.Client()
        return two.read(self.out/'run', reader, model, client=client, pause=0), client.calls

    def test_the_wording_is_the_present_one_word_for_word(self):
        v3 = {m['name']: m for m in build_v3_scheme()['marks']}
        self.assertEqual(two.marks(), {m: v3[m] for m in ('hedged', 'quantified')})

    def test_each_job_sends_the_prompt_of_mv127_on_its_own_row(self):
        _, rows = self.candidates()
        got, calls = self.ask()
        jobs = two.build_jobs('two', rows)
        plain = [{k: v for k, v in r.items() if k != 'units'} for r in rows]
        self.assertEqual(calls, [build_mark_prompt(plain[j['row']], tuple(j['chunk']), two.marks()[j['task']])
                                 for j in jobs])
        self.assertEqual((got['jobs'], got['sentences_unanswered']), (len(jobs), 0))
        self.assertFalse(any('pv1' in c or 'pg1' in c for c in calls))
        self.assertEqual(self.ask()[1], [])  # resumable, and done
        self.assertNotIn('plain words', (self.out/'run'/'run'/'two-gemma.jsonl').read_text())

    def test_it_refuses_another_card_a_changed_row_and_a_missing_freeze(self):
        with self.assertRaisesRegex(SystemExit, 'refused'):
            self.ask()
        self.candidates()
        with self.assertRaisesRegex(SystemExit, 'refused'):
            self.ask(model='c0.gemma-26b')
        path = self.out/'run'/si.CANDIDATES
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(SystemExit, 'differ'):
            self.ask()


class FinalWordingTests(unittest.TestCase):
    """The plain sentences beside the wording that will be frozen. No data."""

    def setUp(self):
        self.wording = {x['name']: x for x in si.final_wording(d132.arms_bytes(), own.files()['marks.json'])}

    def test_eighteen_labels_in_their_order(self):
        kinds = Counter((x['kind'], x.get('place', 'scheme')) for x in self.wording.values())
        self.assertEqual(kinds, {('role', 'scheme'): 8, ('mark', 'scheme'): 8, ('mark', 'candidate'): 1,
                                 ('mark', 'dropped'): 1})
        self.assertEqual(list(si.PLAIN), list(self.wording))
        self.assertEqual(list(self.wording)[-2:], [own.CANDIDATE, 'scope_or_limitation'])

    def test_every_plain_sentence_is_one_sentence_of_at_most_25_words(self):
        for name, text in si.PLAIN.items():
            with self.subTest(name):
                self.assertEqual(rs._plain(text, name), text)
                self.assertNotRegex(text, r'_|\b(boosted|epistemic|kappa)\b')

    def test_the_roles_have_all_of_m_and_nothing_of_the_old_wording(self):
        m = d132.build_arms()['M']['roles']
        for r in m:
            x = self.wording[r['name']]
            self.assertEqual(x['definition'], r['definition'])
            for part in (r['test'], *(b['rule'] for b in r['contrastive_boundaries'])):
                self.assertIn(part, x['test'])
        held = json.dumps(list(self.wording.values()), ensure_ascii=False)
        for clause in d132.DELETED_CLAUSES:
            self.assertNotIn(clause.strip(), held)
        for _, _, rule in d132.TIE_BREAKERS:
            self.assertIn(json.dumps(rule, ensure_ascii=False)[1:-1], held)

    def test_the_marks_have_the_present_wording_and_the_candidate_its_own(self):
        for m in [*d132.seven_marks(), own.OWN_CONCLUSION]:
            x = self.wording[m['name']]
            self.assertEqual(x['definition'], m['definition'])
            for part in (m['test'], m['no'], m.get('threshold_calibration') or '',
                         *(b['rule'] for b in m.get('contrastive_boundaries', []))):
                self.assertIn(part, x['test'])

    def test_the_word_list_is_the_one_in_the_code(self):
        x = self.wording['epistemic_certainty']
        for phrase in ('conclusively', 'undoubtedly', 'unmistakably', 'indisputably', 'irrefutably', 'definitively',
                       'beyond doubt', 'without doubt', 'strongly confirm', 'strongly confirms', 'strongly confirmed',
                       'strongly confirming'):
            self.assertTrue(d132.certainty_hit(f'The seal {phrase} failed.'), phrase)
        for stem in ('show', 'demonstrate', 'establish', 'confirm', 'prove'):
            self.assertTrue(d132.certainty_hit(f'The runs clearly {stem} it.'), stem)
            self.assertIn(stem, x['definition'])
        for word in ('conclusively', 'undoubtedly', 'unmistakably', 'indisputably', 'irrefutably', 'definitively',
                     'beyond doubt', 'without doubt', 'strongly confirm', 'three words'):
            self.assertIn(word, x['definition'])
        self.assertFalse(d132.certainty_hit('The runs do not clearly show it.'))

    def test_the_conditions_that_move_a_sentence_in_or_out_are_in_the_plain_sentence(self):
        for name, words in {
                'describe_method_or_procedure': ('this work', 'adopted', 'never', 'background', 'others’ methods'),
                'report_finding_or_observation': ('this work', 'baseline', 'derived', 'never', 'cited work'),
                'explain_mechanism_or_cause': ('why or how', 'never', 'finding', 'change', 'definition', 'limitation'),
                'provide_background_or_context': ('earlier literature', 'findings', 'setting', 'signposting', 'never',
                                                  'this work’s', 'mechanisms', 'limitations'),
                'state_limitation_or_caveat': ('even if', 'cause', 'background', 'missing data', 'scope'),
                'epistemic_certainty': ('fixed list', 'unless'),
                own.CANDIDATE: ('hedged', 'beyond', 'cited', 'never', 'recommendation', 'method')}.items():
            for word in words:
                self.assertIn(word, si.PLAIN[name], name)
        self.assertNotRegex(si.PLAIN['describe_method_or_procedure'], 'or a cited one')

    def test_background_cannot_be_read_as_all_but_scene_setting(self):
        self.assertEqual(si.PLAIN['provide_background_or_context'],
                         'Gives earlier literature, even its findings, historical or regulatory setting, general '
                         'scene-setting or mere signposting; never this work’s findings or methods, nor mechanisms or '
                         'limitations.')

    def test_hedged_names_a_word_for_the_approximate_and_each_is_in_the_full_wording(self):
        self.assertTrue(si.PLAIN['hedged'].endswith('such as “may”, “likely” or “approximately”.'))
        for word in ('may', 'likely', 'approximately'):
            self.assertIn(f'"{word}"', self.wording['hedged']['definition'])

    def test_how_firm_a_label_is_follows_from_its_figures_alone(self):
        self.assertEqual(si.firmness([0.61, 0.70]), 'Readers agree well enough.')
        self.assertEqual(si.firmness([0.70, 0.599]), 'Weak: readers often disagree.')
        self.assertEqual(si.firmness([0.55, 0.62]), 'Weak in one of two tests.')
        self.assertEqual(si.firmness([0.63, 0.592, 0.598, 0.62]), 'Weak in two of four tests.')


class FinalFreezeTests(FinalWorld):
    def test_an_example_has_both_readers_first_answer_in_the_wording_that_stands(self):
        _, data = self.final()
        for c in data['candidates']:
            its = self.examples(data, c['name'])
            self.assertLessEqual(len(its), 2)
            self.assertEqual(not its, c.get('definition_only', False), c['name'])
            opening = {self.number(s['paragraphs'][0]['sentences'][0]['text']) for s in data['sections']}
            for i in its:
                self.assertTrue(i % 16 not in self.BAD or i % 32 == 28 and i in opening, i)  # 28 is plain (Rougher)
                self.assertTrue(i % 23, c['name'])
                if c['kind'] == 'role':
                    self.assertTrue(i % 5)
                    self.assertEqual(d132.NAMES[1 + i % 8], c['name'])
                else:
                    self.assertTrue(i % 4)
                    self.assertEqual((i + MARKS_READ.index(c['name'])) % 3, 0)
        shown = {c['name'] for c in data['candidates'] if 'definition_only' not in c}
        self.assertTrue({'hedged', 'quantified', own.CANDIDATE} <= shown)

    def test_only_a_sentence_that_was_read_is_an_example_and_a_section_is_shown_whole(self):
        _, data = self.final()
        documents = [s['document'] for s in data['sections']]
        self.assertEqual(len(set(documents)), len(documents))
        for s in data['sections']:
            self.assertEqual([len(p['sentences']) for p in s['paragraphs']], [4, 4])
            self.assertEqual(s['source']['title'], f"Title of {s['document']}")
            self.assertEqual(s['source']['url'], f"https://x.invalid/abs/{s['document']}")
            self.assertEqual(s['source']['licence'], 'CC BY 4.0')
            if s['heading'].endswith('s3'):  # its first two sentences were never read
                self.assertFalse(any({'role', 'marks'} & set(x) for x in s['paragraphs'][0]['sentences'][:2]))

    def test_eighteen_labels_and_sixteen_questions_two_roles_are_accepted(self):
        got, data = self.final()
        view, shows = rs.page_data(data)
        self.assertEqual((got['questions'], len(shows), len(set(shows.values()))), (16, 16, 16))
        self.assertEqual(len(data['candidates'] + data['dropped']), 18)
        settled = {'provide_background_or_context', 'compare_or_contrast'}  # D-151 names these two only
        self.assertEqual({c['name'] for c in data['candidates']} - set(shows.values()), settled)
        self.assertEqual({c['name']: c['accepted'] for c in data['candidates'] if 'accepted' in c},
                         dict.fromkeys(settled, '19 December 2026'))
        items = [a for a in view['annotations'] if a['kind'] == 'decision']
        self.assertEqual({a['title'].removeprefix('Role: ').replace(' ', '_') for a in items}, settled)
        for a in items:
            self.assertEqual((a['options'], a['status'], a['fields']['Decision']),
                             ([], 'decided', 'Accepted on 19 December 2026.'))
        self.assertEqual(sum(a['title'].startswith('Full wording') for a in view['annotations']), 18)
        self.assertEqual(sum(a.get('status') == 'open' for a in view['annotations']), 16)
        by = {shows[a['id']]: a for a in view['annotations'] if a['id'] in shows}
        options = lambda name: [o if isinstance(o, str) else o['label'] for o in by[name]['options']]
        self.assertEqual(options('scope_or_limitation'), ['Leave dropped', 'Keep'])
        self.assertEqual(options(own.CANDIDATE), ['Leave out', 'Add'])
        self.assertEqual(by[own.CANDIDATE]['title'], 'Candidate mark: states own conclusion')
        self.assertEqual(options('hedged')[0], 'Keep')
        for c in data['candidates']:
            self.assertEqual((c['plain'], c.get('question')), (
                si.PLAIN[c['name']], None if c['name'] in settled else
                'Add it?' if c['name'] == own.CANDIDATE else 'Keep it?'))

    def test_the_word_on_backgrounds_examples_stands_only_if_both_point_to_the_paper_itself(self):
        point = ['The construction of Section 2 needs a closed loop.', 'These roles are seen in Sections 6–8.']
        self.assertTrue(si.only_signposting(point))
        self.assertTrue(si.only_signposting(['As shown in Appendix B, it holds.', 'Table 3 lists the older seals.']))
        self.assertFalse(si.only_signposting([point[0], 'Earlier work found that seals fail early.']))
        self.assertFalse(si.only_signposting(point[:1]))  # the sentence speaks of examples
        self.assertFalse(si.only_signposting([]))
        self.assertFalse(si.only_signposting(['This section of pipe is old.', 'The table was set for two people.']))
        self.assertLessEqual(len(si.SIGNPOSTING_ONLY.split()), 15)
        self.assertEqual(si.SIGNPOSTING_ONLY,
                         'Neither example is typical; the role is mainly earlier work and setting.')
        _, data = self.final()
        self.assertFalse([c for c in data['candidates'] if 'aside' in c])
        with mock.patch.object(si, 'only_signposting', lambda texts: True):
            _, data = self.final('pointing')
        self.assertEqual({c['name']: c['aside'] for c in data['candidates'] if 'aside' in c},
                         {'provide_background_or_context': si.SIGNPOSTING_ONLY})

    def test_the_amendment_rides_along_and_changes_no_frozen_rule(self):
        _, data = self.final()
        self.assertEqual(data['frozen']['final_amendment_1'], si.FINAL_AMENDMENT_1)
        for words in ('D-151', '16', 'provide_background_or_context', 'compare_or_contrast'):
            self.assertIn(words, si.FINAL_AMENDMENT_1)
        self.assertEqual(hashlib.sha256(si.FINAL_RULE.encode()).hexdigest(), FINAL_RULE_SHA)
        self.assertEqual(data['frozen']['final_amendment_2'], si.FINAL_AMENDMENT_2)
        for words in ('D-023', 'no example is swapped', 'sections, examples, steps, seed'):
            self.assertIn(words, si.FINAL_AMENDMENT_2)
        self.assertEqual(hashlib.sha256(si.FINAL_AMENDMENT_1.encode()).hexdigest(), FINAL_AMENDMENT_1_SHA)
        self.assertNotIn('0.50', json.dumps([si.FINAL_AMENDMENT_1, si.FINAL_AMENDMENT_2, data['meta'],
                                             data['candidates']]))

    def test_the_words_and_the_figures_on_agreement_come_from_the_stored_results(self):
        self.kappa |= {('second', 'compare_or_contrast'): 0.586, ('first', 'compare_or_contrast'): 0.621,
                       ('first', 'state_limitation_or_caveat'): 0.581, ('second', 'state_limitation_or_caveat'): 0.646,
                       ('latest', 'evaluative'): 0.574, ('mv78', 'cites_source'): 0.5198,
                       ('latest', own.CANDIDATE): 0.6419}
        self.write()
        _, data = self.final()
        by = {c['name']: c for c in data['candidates'] + data['dropped']}
        for name, firm, figures in (
                ('compare_or_contrast', 'Weak: readers often disagree.', ('0.586', '0.621', 'not shown to be real')),
                ('state_limitation_or_caveat', 'Weak in one of two tests.', ('0.646', '0.581', 'not shown to be real')),
                ('define_or_classify', 'Readers agree well enough.', ('0.700', '0.510 to 0.790')),
                ('evaluative', 'Weak: readers often disagree.', ('0.574', '0.700')),
                ('cites_source', 'Weak in one of four tests.', ('0.520',)),
                (own.CANDIDATE, 'Weak on research papers; one reader says yes far more often.',
                 ('0.642', '35 %', '22 %')),
                ('epistemic_certainty', 'A word list, not a trained mark.', ('0.988', '333'))):
            with self.subTest(name):
                self.assertEqual(by[name]['firm'], firm)
                for text in figures:
                    self.assertIn(text, by[name]['note'])
        self.assertNotIn('not shown to be real', by['define_or_classify']['note'])
        self.assertNotIn('firm', by['scope_or_limitation'])
        self.assertIn('0.700', by['scope_or_limitation']['note'])

    def test_the_candidates_figure_on_papers_is_counted_from_the_journals(self):
        _, data = self.final()
        pairs = [(self.codes('gemma', own.CANDIDATE, i), self.codes('qwen', own.CANDIDATE, i))
                 for r in self.rows if r['source'] == 'arxiv'
                 for i in [self.number(s) for p in r['paragraphs'] for s in p['frame']][slice(*r['stretch'])] if i % 23]
        want = si._kappa([a == 'yes' for a, _ in pairs], [b == 'yes' for _, b in pairs])
        self.assertEqual(data['frozen']['candidate_on_papers'], dict(kappa=round(want, 6), sentences=len(pairs)))
        note = next(c['note'] for c in data['candidates'] if c['name'] == own.CANDIDATE)
        self.assertIn(f'{want:.3f}', note)

    def test_a_new_mark_with_too_few_answers_is_shown_by_its_definition_only(self):
        got, data = self.final(less=('hedged',))
        self.assertEqual(self.examples(data, 'hedged'), [])
        self.assertTrue(self.examples(data, 'quantified'))
        self.assertIn('95 %', next(c['note'] for c in data['candidates'] if c['name'] == 'hedged'))
        answered = data['frozen']['new_reading']['answered']
        self.assertLess(answered['hedged']['qwen'], 0.95)
        self.assertGreaterEqual(min(answered['quantified'].values()), 0.95)

    def test_the_first_screen_claims_no_more_than_is_known(self):
        _, data = self.final()
        view, shows = rs.page_data(data)
        self.assertEqual(next(iter(view['meta'].items())), ('Labels', FINAL_CAVEAT))
        self.assertNotIn('confirmed', json.dumps(view['meta']))  # two roles are: they are accepted
        self.assertEqual(view['meta']['Examples'],
                         'two language models, the readers, both gave the sentence this label; some examples fit '
                         'badly, so judge the definition; “Again” marks a second one and asks nothing')
        self.assertRegex(view['meta']['Time'], r'^about \d+ minutes, full wordings not counted$')
        self.assertIn('18 labels', view['subtitle'])
        self.assertIn('2 already accepted; 16 ask one question each', view['subtitle'])
        self.assertNotIn('18 questions', json.dumps(view))
        meta = ' '.join(view['meta'].values())
        self.assertEqual(meta.count('trained'), 1)
        for words in ('earlier wording', 'only after this page', 'not that the label is right'):
            self.assertIn(words, meta)
        seen = ' '.join([view['title'], view['subtitle'], meta, *(b['text'] for b in view['blocks']),
                         *(a['title'] + a.get('body', '') for a in view['annotations'] if a['side'] == 'right')])
        self.assertNotRegex(seen, r'(?i)kappa|\barms?\b|\bMV-?\d|\bD-\d|0\.\d|gemma|qwen|_')
        self.assertNotRegex(json.dumps(view), r'(?i)\b(better|improved) (than the (present|old|earlier)|wording)')

    def test_the_record_holds_rules_hashes_and_counts_and_no_text(self):
        got, data = self.final()
        frozen = data['frozen']
        self.assertEqual((frozen['rule'], frozen['amendment_2'], frozen['amendment_3'], frozen['short_rule'],
                          frozen['final_rule']), (si.PUBLIC_RULE, si.AMENDMENT_2, si.AMENDMENT_3, si.SHORT_RULE, si.FINAL_RULE))
        self.assertEqual(set(si.FINAL_SHA) - set(frozen['inputs']), set())
        self.assertEqual({k for k in frozen['inputs'] if k not in si.FINAL_SHA},
                         {'candidates.jsonl', 'run/two-gemma.jsonl', 'run/two-qwen.jsonl'})
        self.assertEqual(frozen['estimate'], rs.estimate(data))
        self.assertEqual(frozen['estimate'], got['estimate'])
        held = json.dumps(frozen)
        for s in data['sections']:
            for text in (s['heading'], s['document'], *(x['text'] for p in s['paragraphs'] for x in p['sentences'])):
                self.assertNotIn(text, held)

    def test_above_the_limit_the_next_step_is_taken_and_below_the_last_it_refuses(self):
        first, _ = self.final()
        self.assertTrue(240 <= first['text_words'] <= 330)
        with mock.patch.object(rs, 'SHORT_LIMIT', first['estimate']['seconds'] - 0.1):
            got, data = self.final('next')
            self.assertEqual(len(data['frozen']['steps_tried']), 2)
            self.assertLessEqual(got['text_words'], 240)
        with mock.patch.object(rs, 'SHORT_LIMIT', 60), self.assertRaisesRegex(Refusal, 'minutes'):
            self.final('never')
        with self.assertRaisesRegex(Refusal, 'no set'):
            self.final('none', steps=((5000, 6000),))
        self.assertFalse((self.out/'never'/'freeze.json').exists() or (self.out/'none'/'freeze.json').exists())

    def test_the_seed_gives_the_bytes_and_a_count_writes_nothing(self):
        counted, data = self.final(count_only=True)
        self.assertIsNone(data)
        self.assertEqual(self.final()[0], counted)
        self.final('again')
        self.assertEqual(*((self.out/name/'freeze.json').read_bytes() for name in ('run', 'again')))
        with self.assertRaisesRegex(Refusal, 'exists'):
            self.final()

    def test_it_refuses_rows_that_are_not_the_frozen_ones_and_a_round_that_did_not_keep_m(self):
        self.candidates()
        self.read()
        path = self.out/'run'/si.CANDIDATES
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex((Refusal, SystemExit), 'differ'):
            self.final()
        self.put('moves/mv127-r313/results-round-2.json', dict(decision=dict(status='frozen', frozen='P')))
        with self.assertRaisesRegex(Refusal, 'M'):
            self.final('other')

    def test_the_command_has_two_steps_and_prints_counts(self):
        where = ['--out', str(self.out/'run')]
        for wrong in (['--final', 'page', *where], ['--final', 'page', '--public', '--seed', '7', *where],
                      ['--final', 'page', '--seed', '7', '--examples', '2', *where], ['--short', '--seed', '7', *where]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                si.main(wrong)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), self.pinned(), mock.patch.object(si, 'OUTPUT', self.root), \
                mock.patch.object(si, 'SHORT_STEPS', self.STEPS):
            si.main(['--final', 'candidates', *where])
            self.read()
            si.main(['--final', 'page', '--seed', '7', *where])
        one, other = map(json.loads, printed.getvalue().splitlines())
        self.assertEqual((one['sections'], other['questions']), (24, 16))
        self.assertNotIn('plain words', printed.getvalue())

    def test_the_steps_and_the_seed_are_those_of_the_packet(self):
        self.assertEqual(si.SHORT_STEPS, ((1000, 1200), (0, 1000), (0, 800), (0, 600)))
        self.assertEqual(si.SHORT_EXAMPLES, 2)
        for words in ('124015', '60 words', 'M', 'MV-84', 'hedged', 'quantified', '95 %'):
            self.assertIn(words, si.FINAL_RULE)


if __name__ == '__main__':
    unittest.main()
