"""The draft of MV-43's input from an invented result that ``candidate_test.read`` itself wrote: what goes on the page,
what stays off it, where the examples come from. No corpus, no real candidate, no request."""
import contextlib
import hashlib
import io
import json
import unittest
from unittest import mock

from experiments import candidate_test as t
from service import review_placement as rp, review_scheme as rs, scheme_inputs as si
from service.review_calibration import Refusal
from tests import test_candidate_test as invented

M, D = 'M', 'D'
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


if __name__ == '__main__':
    unittest.main()
