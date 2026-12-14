"""MV-57 on invented schemes, invented text and two readers on loopback: no model is asked, no private text opened."""
import contextlib
import copy
import http.server
import io
import json
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest import mock

from experiments import candidate_test as t
from experiments import closed_labelling as c

ROLES, MARKS = ('zorp', 'blick', 'quaff'), ('glim', 'frob')


def example(text, section='s0'):
    return dict(text=text, doc='examples', section=section)


def scheme():
    its = lambda name: dict(name=name, definition=f'Is of the {name} sort.', test=f'Does it {name}?',
                            examples=[example(f'A {name} jar.'), example(f'One more\n {name} jar.')])
    return dict(other='Anything else.', examples_line=True, roles=[its(x) for x in ROLES],
                marks=[its(x) | dict(no='it does not.', yes_line=x == 'frob') for x in MARKS])


def section(doc, name, words, area='pots', use='main'):
    """Two paragraphs; each item of ``words`` is the words of one sentence."""
    texts = [f'Pot {doc}{name}{i} is {w}.' for i, w in enumerate(words)]
    half = len(texts) // 2 or 1
    return dict(doc=doc, section=name, area=area, use=use, heading='Pots',
                paragraphs=[dict(text=' '.join(p), frame=p) for p in (texts[:half], texts[half:]) if p])


def pottery():
    """Eight main sections of six documents in two areas, and one for top-ups, which alone holds more *quaff*."""
    words = ['zorp', 'zorp glim', 'blick', 'blick frob', 'plain', 'zorp', 'blick glim frob']
    its = [section(f'd{i % 6}', f's{i}', words, area=('pots', 'pans')[i % 2]) for i in range(8)]
    its[2] = section('d2', 's2', ['quaff', 'zorp odd', 'blick'], area='pots')
    return its + [section('e0', 's0', ['quaff', 'zorp', 'quaff glim', 'quaff odd', 'quaff'], area='pans', use='top-up')]


GATES = dict(kappa=dict(least=.6), soft=dict(most_without=.1), relabel=dict(share=.1, least=.9, seed=1),
             examples=dict(least=3, documents=2, areas=2, seed=2), folds=dict(number=3, seed=3),
             audit=dict(number=10, seed=4))


class Potter(http.server.BaseHTTPRequestHandler):
    """A reader that looks for the invented words. On a sentence with *odd* the second one says blick."""
    def do_POST(self):
        its, body = self.server, json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        prompt = body['messages'][0]['content']
        its.prompts.append(prompt)
        if its.fails and its.fails.pop(0):
            self.send_response(503)
            self.end_headers()
            return
        reply = json.dumps(dict(model=its.named or body['model'], usage=dict(prompt_tokens=10, completion_tokens=5),
                                choices=[dict(finish_reason='stop', message=dict(content=self.answer(prompt)))]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(reply.encode())

    def answer(self, prompt):
        said = re.findall(r'SENTENCE: (.*)', prompt)
        if self.server.mute and any(self.server.mute in s for s in said):
            return 'I would rather not.'
        question = re.search(r'Question: Does it (\w+)\?', prompt)
        of = lambda s: next((r for r in ROLES if r in s), 'other')
        odd = lambda s: 'blick' if self.server.second and 'odd' in s else of(s)
        return '\n'.join(f'{i}: ' + (('no', 'yes')[question[1] in s] if question else odd(s))
                         for i, s in enumerate(said, 1))

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def potter(second=False):
    with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Potter) as its:
        its.prompts, its.fails, its.mute, its.named, its.second = [], [], None, None, second
        threading.Thread(target=its.serve_forever, daemon=True).start()
        yield its
        its.shutdown()


def reader(port, name, **more):
    return dict(provider='loopback', base_url=f'http://127.0.0.1:{port}/v1', model=name, timeout=10, max_tokens=256,
                roles_a_request=3, marks_a_request=4, tokens_per_byte=1., price=None, cap_usd=None) | more


class Bench(unittest.TestCase):
    """A folder with the three input files and two readers."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.out = Path(folder.name), Path(folder.name)/'out'
        self.a, self.b = (self.enterContext(potter(second)) for second in (False, True))
        self.scheme, self.sections = scheme(), pottery()
        self.config = dict(readers=[reader(s.server_port, n) for s, n in ((self.a, 'clay-1'), (self.b, 'mud-2'))],
                           gates=copy.deepcopy(GATES))

    def call(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            code = c.main([*args, '--out', str(self.out)])
        return code, json.loads(said.getvalue())

    def plan(self):
        for name in ('scheme', 'config'):
            (self.folder/f'{name}.json').write_text(json.dumps(getattr(self, name)))
        (self.folder/'sections.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in self.sections))
        return self.call('plan', '--scheme', str(self.folder/'scheme.json'), '--config', str(self.folder/'config.json'),
                         '--sections', str(self.folder/'sections.jsonl'))

    def refused(self, why, *args):
        with self.assertRaisesRegex(SystemExit, why) as got:
            self.call(*args) if args else self.plan()
        for word in (*ROLES, *MARKS):
            self.assertNotIn(word, str(got.exception))

    def whole(self):
        self.plan()
        self.call('label', 'A')
        self.call('label', 'B')
        _, printed = self.call('report')
        table = [json.loads(x) for x in (self.out/'table.jsonl').read_text().splitlines()]
        return printed, json.loads((self.out/'report.json').read_text()), table

    def events(self, key, event):
        its = [json.loads(x) for x in (self.out/f'requests-{key}.jsonl').read_text().splitlines()]
        return [e for e in its if e['event'] == event]


class InputTests(Bench):
    def test_a_missing_or_blank_field_is_refused(self):
        for kind, fields in (('roles', ('name', 'definition', 'test', 'examples')),
                             ('marks', ('name', 'definition', 'test', 'examples', 'no', 'yes_line'))):
            for field in fields:
                for spoil in (lambda x: x.pop(field), lambda x: x.update({field: ' '})):
                    with self.subTest(kind=kind, field=field):
                        self.scheme = scheme()
                        spoil(self.scheme[kind][1])
                        self.refused(f'{kind} 2.*{field}')
        for field in ('other', 'examples_line', 'roles', 'marks'):
            self.scheme = scheme()
            del self.scheme[field]
            self.refused(field)

    def test_a_category_has_two_or_three_examples_each_with_its_section(self):
        for n in (0, 1, 4):
            self.scheme['roles'][0]['examples'] = [example('A jar.')] * n
            self.refused('2 to 3 examples')
        self.scheme = scheme()
        del self.scheme['marks'][0]['examples'][1]['section']
        self.refused('marks 1: example 2.*section')

    def test_a_doubled_name_is_refused_also_between_roles_and_marks(self):
        for kind, i, name in (('roles', 1, 'ZORP!'), ('marks', 1, 'glim '), ('marks', 0, 'zorp')):
            self.scheme = scheme()
            self.scheme[kind][i]['name'] = name
            self.refused('doubled')
        self.scheme = scheme()
        self.scheme['roles'][0]['name'] = 'Other'
        self.refused('means no role')

    def test_a_reply_length_or_a_price_that_is_not_above_zero_is_refused(self):
        for spoil in (lambda x: x.update(tokens_per_byte=0), lambda x: x.update(price=dict(input_per_million=0, output_per_million=1), cap_usd=1),
                      lambda x: x.update(price=dict(input_per_million=1, output_per_million=0), cap_usd=1)):
            self.config = dict(readers=[reader(1, 'clay-1'), reader(2, 'mud-2')], gates=copy.deepcopy(GATES))
            spoil(self.config['readers'][0])
            self.refused('reader 1')

    def test_one_fold_is_refused(self):
        self.config['gates']['folds']['number'] = 1
        self.refused('folds')

    def test_a_field_that_stands_twice_in_the_scheme_is_refused(self):
        (self.folder/'scheme.json').write_text('{"other": "a", "other": "b"}')
        with self.assertRaisesRegex(SystemExit, 'twice'):
            c._json(self.folder/'scheme.json', 'the scheme')

    def test_an_example_from_a_section_with_spaces_in_its_key_is_still_refused(self):
        self.scheme['marks'][1]['examples'][0] |= dict(doc='d3 ', section=' s3')
        self.refused('marks 2: example 1.*labelled')

    def test_an_example_from_a_section_to_be_labelled_is_refused(self):
        self.scheme['marks'][1]['examples'][0] |= dict(doc='d3', section='s3')
        self.refused('marks 2: example 1.*labelled')

    def test_a_placeholder_of_the_prompt_in_the_scheme_is_refused(self):
        self.scheme['roles'][0]['examples'][0]['text'] = 'A {items} jar.'
        self.refused('placeholder')

    def test_sections_are_checked(self):
        for spoil, why in ((lambda s: s.append(s[0]), 'twice'), (lambda s: s[1].pop('area'), 'area'),
                           (lambda s: s[1].update(use='spare'), 'use'),
                           (lambda s: s[1].update(paragraphs=[]), 'sentence'),
                           (lambda s: [x.update(use='top-up') for x in s], 'main')):
            self.sections = pottery()
            spoil(self.sections)
            self.refused(why)

    def test_every_number_of_a_gate_has_to_be_given(self):
        for gate, fields in GATES.items():
            for field in fields:
                self.config['gates'] = copy.deepcopy(GATES)
                del self.config['gates'][gate][field]
                self.refused(f'{gate}.*{field}')

    def test_readers_are_two_different_ones_and_loopback_means_loopback(self):
        a, b = self.config['readers']
        for its, why in (([a], 'two readers'), ([a, b | dict(model=a['model'])], 'same model'),
                         ([a, b | dict(base_url='http://192.0.2.1/v1')], 'loopback'),
                         ([a, b | dict(base_url=None)], 'loopback'),
                         ([a, b | dict(provider='elsewhere')], 'provider'),
                         ([a, b | dict(price=dict(input_per_million=1., output_per_million=1.))], 'cap'),
                         ([a, dict(b, provider='deepseek', base_url=None)], 'price')):
            self.config['readers'] = its
            self.refused(why)

    def test_a_changed_input_is_refused_after_the_plan(self):
        self.plan()
        self.refused('exists')
        for name in ('scheme.json', 'config.json', 'sections.jsonl'):
            path = self.folder/name
            was = path.read_text()
            path.write_text(was + '\n')
            self.refused('changed', 'label', 'A')
            path.write_text(was)
        self.assertFalse(self.a.prompts)

    def test_a_cloud_reader_gets_nothing_before_the_plan_is_recorded_on_main(self):
        self.config['readers'][0] |= dict(provider='minimax', base_url=None)
        self.plan()
        with mock.patch.object(c, 'Reader', side_effect=AssertionError('built')):
            self.refused('record on main', 'label', 'A')

    def test_a_cloud_reader_takes_the_model_of_the_config_and_leaves_the_trial_client_as_it_is(self):
        before = dict(c.tp.PROVIDERS), dict(t._trial.PROVIDERS)
        with mock.patch.dict('os.environ', MINIMAX_API_KEY='invented'):
            its = c.Reader('A', reader(1, 'some-model') | dict(provider='minimax', base_url=None))
        model, = its.models.values()
        self.assertEqual((model.model_id, model.provider), ('some-model', 'minimax'))
        self.assertEqual((c.tp.PROVIDERS, t._trial.PROVIDERS), before)


class PromptTests(unittest.TestCase):
    VIEW = dict(heading='Pots', paragraphs=[dict(text='Pot one. Loose. Pot two.', frame=['Pot one.', 'Pot two.'])])

    def test_without_an_example_the_prompts_are_mv42s_byte_for_byte(self):
        bare = scheme()
        for x in bare['roles'] + bare['marks']:
            x['examples'] = []
        for line in (True, False):
            its = t.inventory(bare['roles'], bare['other'], line)
            self.assertEqual(c.role_prompt(self.VIEW, (0, 2), bare | dict(examples_line=line)),
                             t.role_prompt(self.VIEW, (0, 2), its))
        for mark in bare['marks']:
            old = dict(mark, source='list 2' if mark['yes_line'] else 'discovery')
            self.assertEqual(c.mark_prompt(self.VIEW, (0, 2), mark),
                             t.mark_prompt([(self.VIEW, 0), (self.VIEW, 1)], old))

    def test_the_examples_are_all_that_is_added(self):
        full, bare = scheme(), scheme()
        for x in bare['roles'] + bare['marks']:
            x['examples'] = []
        block = '\n\nExamples (role name: sentence):\n' + '\n'.join(
            f'- {r}: {text}' for r in ROLES for text in (f'A {r} jar.', f'One more {r} jar.'))
        got = c.role_prompt(self.VIEW, (0, 1), full)
        self.assertEqual(got.count(block), 1)
        self.assertEqual(got.replace(block, ''), c.role_prompt(self.VIEW, (0, 1), bare))
        self.assertLess(got.index(block), got.index('Reply with one line'))
        block = '\n\nExamples of yes:\n- A glim jar.\n- One more glim jar.'
        got = c.mark_prompt(self.VIEW, (0, 1), full['marks'][0])
        self.assertEqual(got.replace(block, ''), c.mark_prompt(self.VIEW, (0, 1), bare['marks'][0]))
        self.assertLess(got.index(block), got.index('Reply with one line'))


class GateTests(unittest.TestCase):
    """Each with a case that holds and one that does not."""
    def labels(self, a, b, yes_a, yes_b):
        n = len(a)
        return c.Labels([f'd{i % 3}' for i in range(n)], [False] * n, dict(A=a, B=b), (1,), {1: dict(A=yes_a, B=yes_b)})

    def test_3_kappa_per_role_and_mark(self):
        a, yes = [1, 1, 0, 0, 1, 0], ['yes', 'no', 'yes', 'no', 'yes', 'no']
        keys = [('role', 1), ('mark', 1)]
        got = c.gate_kappa(self.labels(a, a, yes, yes), keys, [True] * 6, least=.6)
        self.assertEqual((got['holds'], [x['kappa'] for x in got['categories']]), (True, [1., 1.]))
        b = [1, 0, 0, 1, 1, 0]  # 4 of 6 alike, half by chance: kappa 1/3
        got = c.gate_kappa(self.labels(a, b, yes, yes), keys, [True] * 6, least=.6)
        self.assertEqual([x['holds'] for x in got['categories']], [False, True])
        self.assertAlmostEqual(got['categories'][0]['kappa'], 1 / 3)
        self.assertFalse(got['holds'])
        self.assertTrue(c.gate_kappa(self.labels(a, b, yes, yes), keys, [True] * 6, least=.3)['holds'])
        keep = [True, False, True, False, True, True]  # the two on which they differ are no main sentences
        self.assertTrue(c.gate_kappa(self.labels(a, b, yes, yes), keys, keep, least=.6)['holds'])
        never = c.gate_kappa(self.labels([0] * 6, [0] * 6, yes, yes), keys, [True] * 6, least=.6)
        self.assertEqual((never['categories'][0]['kappa'], never['holds']), (None, False))  # no number, so it fails

    def test_4_soft_labels(self):
        self.assertEqual([c.soft_role(*x) for x in (('p', 'p'), ('p', 'q'), ('p', None), (None, None))],
                         [{'p': 1.}, {'p': .5, 'q': .5}, None, None])
        self.assertEqual([c.soft_mark(*x) for x in (('yes', 'yes'), ('yes', 'no'), ('no', 'no'), ('yes', 'unsure'),
                                                    (None, 'no'))], [1., .5, 0., None, None])
        its = dict(roles=[{'p': 1.}, None, {'q': 1.}, {'p': 1.}])
        self.assertTrue(c.gate_soft(its, [True] * 4, most_without=.25)['holds'])
        self.assertFalse(c.gate_soft(its, [True] * 4, most_without=.2)['holds'])
        self.assertTrue(c.gate_soft(its, [True, False, True, True], most_without=0)['holds'])

    def test_6_the_share_given_twice_alike(self):
        pairs = {('A', 'roles'): [(1, 1)] * 9 + [(1, 2)], ('B', 'roles'): [(1, 1)] * 9 + [(1, None)]}
        got = c.gate_relabel(pairs, least=.9)
        self.assertTrue(got['holds'])
        self.assertEqual([(x['compared'], x['identical'], x['unanswered'], x['share']) for x in got['tasks']],
                         [(10, 9, 0, .9), (9, 9, 1, .9)])
        self.assertFalse(c.gate_relabel(pairs, least=.95)['holds'])
        silent = {('A', 'roles'): [(1, 1)] + [(1, None)] * 99}
        self.assertFalse(c.gate_relabel(silent, least=.9)['holds'])
        self.assertFalse(c.gate_relabel({('A', 'roles'): [(None, None)] * 10}, least=0)['tasks'][0]['identical'])
        self.assertFalse(c.gate_relabel({('A', 'roles'): [(None, 1)]}, least=.9)['holds'])

    def test_6_the_sample_is_drawn_by_seed_from_the_main_requests(self):
        pool = list(range(0, 80, 2))
        one = c.drawn(pool, c.part_of(.05, len(pool)), 7, 0)
        self.assertEqual((len(one), one), (2, sorted(one)))
        self.assertEqual(one, c.drawn(pool, 2, 7, 0))
        self.assertNotEqual(one, c.drawn(pool, 2, 8, 0))
        self.assertLessEqual(set(one), set(pool))
        self.assertEqual((c.part_of(.07, 100), c.part_of(.05, 3)), (7, 1))

    def test_7_examples_and_top_ups(self):
        docs, areas = ['d0', 'd1', 'd2', 'e0', 'e0', 'e1'], ['x', 'y', 'x', 'y', 'y', 'x']
        main = [True, True, True, False, False, False]
        bars = dict(documents=2, areas=2, seed=5)
        got, tops = c.gate_examples({'p': [0, 1, 2, 3], 'q': [0, 3, 4, 5]}, docs, areas, main, least=3, **bars)
        p, q = got['categories']
        self.assertEqual((p['examples'], p['documents'], p['areas'], p['topped_up'], p['holds']), (3, 3, 2, 0, True))
        self.assertEqual((q['examples'], q['topped_up'], q['examples_with'], q['holds']), (1, 2, 3, True))
        self.assertEqual((len(tops), set(tops) <= {3, 4, 5}, set(sum(tops.values(), []))), (2, True, {'q'}))
        self.assertTrue(got['holds'])
        for least, more in ((5, {}), (3, dict(documents=4)), (3, dict(areas=3))):
            got, _ = c.gate_examples({'q': [0, 3, 4, 5]}, docs, areas, main, least=least, **bars | more)
            self.assertFalse(got['holds'])

    def test_8_folds_hold_whole_documents(self):
        sizes = dict(d0=30, d1=10, d2=10, d3=10, e0=0)
        its = c.make_folds(sizes, 3, 1)
        self.assertEqual(its, c.make_folds(sizes, 3, 1))
        self.assertTrue(c.gate_folds(its, sizes, number=3)['holds'])
        self.assertFalse(c.gate_folds(c.make_folds(sizes, 5, 1), sizes, number=5)['holds'])  # four have main sentences
        with self.assertRaisesRegex(SystemExit, 'two folds'):
            c.gate_folds([['d0', 'd1'], ['d1', 'd2'], ['d3', 'e0']], sizes, number=3)
        with self.assertRaisesRegex(SystemExit, 'no fold'):
            c.gate_folds([['d0'], ['d1'], ['d2']], sizes, number=3)

    def test_9_the_audit_sample(self):
        got, its = c.gate_audit(list(range(50)), number=10, seed=1)
        self.assertEqual((got['holds'], got['drawn'], len(set(its))), (True, 10, 10))
        self.assertEqual(its, c.gate_audit(list(range(50)), number=10, seed=1)[1])
        got, its = c.gate_audit(list(range(5)), number=10, seed=1)
        self.assertEqual((got['holds'], its), (False, [0, 1, 2, 3, 4]))


class RunTests(Bench):
    def test_from_the_scheme_file_to_the_table_and_the_gates(self):
        printed, report, table = self.whole()
        self.assertEqual(len(table), sum(len(p['frame']) for s in self.sections for p in s['paragraphs']))
        self.assertEqual({k: g['holds'] for k, g in report['gates'].items()}, {
            '3 kappa': True, '4 soft labels': True, '6 relabelled': True, '7 examples': True, '8 folds': True,
            '9 audit sample': True})
        self.assertEqual(printed['gates']['9 audit sample'], dict(holds=True, only='the sample was drawn; nobody has read it'))
        self.assertEqual(report['roles'], [*ROLES, 'other'])
        odd = next(x for x in table if (x['doc'], x['sentence']) == ('d2', 1))
        self.assertEqual(odd['role'], dict(A='zorp', B='blick', soft=dict(zorp=.5, blick=.5)))
        self.assertEqual(odd['marks'], {m: dict(A='no', B='no', soft=0.) for m in MARKS})
        spare = [x for x in table if x['use'] == 'top-up']
        self.assertFalse(any(x['counts'] for x in spare))
        self.assertEqual(sum('quaff' in x['top_up'] for x in spare), 2)  # one in the main text, three asked for
        self.assertTrue(all(x['counts'] and not x['top_up'] for x in table if x['use'] == 'main'))
        share = next(x for x in report['gates']['3 kappa']['categories'] if x['name'] == 'quaff')['share']
        self.assertEqual(share, dict(A=1 / 52, B=1 / 52))  # of the main sentences alone
        folds = {}
        for x in table:
            folds.setdefault(x['doc'], set()).add(x['fold'])
        self.assertEqual({len(f) for f in folds.values()}, {1})
        audit = json.loads((self.out/'audit.json').read_text())['sentences']
        self.assertEqual(len(audit), 10)
        self.assertIn('SENTENCE: Pot ', audit[0]['shown'])
        said = json.dumps(printed)  # what is printed names no category, no document and no text
        for word in (*ROLES, *MARKS, 'Pot', 'd2', 'e0'):
            self.assertNotRegex(said, rf'\b{word}\b')

    def test_no_request_crosses_a_section_and_each_reader_gets_every_sentence_once_a_task(self):
        self.plan()
        self.call('label', 'A')
        self.assertFalse(self.b.prompts or (self.out/'requests-B.jsonl').exists())
        labelled = {e['arm'] for e in self.events('A', 'sent')}
        self.assertEqual(labelled, {f'{s}:{x}' for s in ('label', 'relabel') for x in ('roles', 'mark 1', 'mark 2')})
        n = sum(len(p['frame']) for s in self.sections for p in s['paragraphs'])
        for task in ('roles', 'mark 1', 'mark 2'):
            its = [x for e in self.events('A', 'outcome') if e['arm'] == f'label:{task}' for x in e['labels']]
            self.assertEqual(len(its), n)
        for prompt in self.a.prompts:
            names = {re.match(r'Pot (\w\d)(s\d)', x).groups() for x in re.findall(r'SENTENCE: (.*)', prompt)}
            self.assertEqual(len(names), 1)

    def test_stopped_and_resumed_no_answered_request_is_sent_again(self):
        self.plan()
        self.a.fails = [False] * 7 + [True]
        self.refused('waiting', 'label', 'A')
        self.assertEqual(len(self.events('A', 'reply')), 7)
        self.refused('no outcome', 'report')
        _, got = self.call('label', 'A')
        self.assertEqual((got['complete'], got['lost']), (True, 1))
        self.assertEqual(self.a.prompts[7], self.a.prompts[8])  # the lost one alone goes out twice
        self.assertEqual(got['sent'], got['replies'] + 1)
        self.assertEqual(got['replies'], sum(got['first_requests'].values()))
        before = len(self.a.prompts)
        self.call('label', 'A')
        self.assertEqual(len(self.a.prompts), before)

    def test_a_sentence_one_reader_left_unanswered_is_counted_and_never_filled_in(self):
        self.b.mute = 'Pot d3s30'  # the first request of that section, three sentences, for roles; four for marks
        self.config['gates']['relabel']['share'] = .01
        _, report, table = self.whole()
        its = [x for x in table if x['doc'] == 'd3']
        self.assertEqual([x['role']['B'] for x in its[:4]], [None, None, None, 'blick'])
        self.assertEqual([x['role']['soft'] for x in its[:4]], [None, None, None, dict(blick=1.)])
        self.assertEqual(its[0]['role']['A'], 'zorp')
        self.assertEqual([x['marks']['glim']['soft'] for x in its[:5]], [None] * 4 + [0.])
        self.assertEqual(report['unanswered'], dict(A={x: 0 for x in ('roles', 'mark 1', 'mark 2')},
                                                    B={'roles': 3, 'mark 1': 4, 'mark 2': 4}))
        self.assertEqual(report['gates']['3 kappa']['categories'][0]['sentences'], 52 - 3)

    def test_a_changed_model_field_stops_for_good(self):
        self.plan()
        self.a.named = 'clay-1'
        self.a.fails = [False] * 3 + [True]
        self.refused('waiting', 'label', 'A')
        self.a.named = 'clay-9'
        self.refused('another model', 'label', 'A')
        self.refused('another model', 'label', 'A')
        self.assertEqual(len(self.a.prompts), 5)

    def test_the_spend_cap_stops_before_the_request_that_could_pass_it(self):
        self.config['readers'][0] |= dict(price=dict(input_per_million=1e-9, output_per_million=1000.), cap_usd=.27)
        self.plan()  # at worst 256 tokens out, 0.256 USD; a reply takes 5, 0.005
        code, got = self.call('label', 'A')
        self.assertEqual((code, got['complete'], got['sent']), (2, False, 3))
        self.assertIn('spend cap', got['stop'])
        self.assertAlmostEqual(got['cost_usd'], .015)

    def test_the_gates_that_fail_are_named_and_the_table_is_still_written(self):
        self.config['gates'] = dict(kappa=dict(least=.99), soft=dict(most_without=0.), audit=dict(number=999, seed=4),
                                    relabel=dict(share=.1, least=1., seed=1), folds=dict(number=7, seed=3),
                                    examples=dict(least=9, documents=2, areas=2, seed=2))
        printed, report, table = self.whole()
        self.assertEqual({k for k, g in report['gates'].items() if not g['holds']},
                         {'3 kappa', '7 examples', '8 folds', '9 audit sample'})
        self.assertTrue(table)

    def test_one_section_is_held_at_a_time(self):
        self.plan()
        held, real = [], c.Sections.view

        def view(its, i):
            got = real(its, i)
            held.append(sum(isinstance(x, dict) and 'paragraphs' in x for x in (getattr(its, 'last', (0, 0)))))
            return got
        with mock.patch.object(c.Sections, 'view', view):
            self.call('label', 'A')
        self.assertEqual(set(held), {1})


class RowTests(unittest.TestCase):
    def test_no_category_of_a_scheme_stands_in_the_code(self):
        code = Path(c.__file__).read_text()
        for name in (*t.D090, *t.NO_LINES):
            self.assertNotRegex(code, rf"'{re.escape(name)}'")

    def test_the_row_stands_after_mv46(self):
        rows = re.findall(r'^- \[.\] \*\*(MV-\d+)\*\*', (c.REPO/'docs/todo-09-corpus.md').read_text(), re.M)
        self.assertEqual(rows[rows.index('MV-46') + 1], 'MV-57')


if __name__ == '__main__':
    unittest.main()
