"""The page of MV-43 on invented roles, marks and text: every candidate shown, in the margin only, the text whole and
in order, no document kept away, build and summary. No corpus, no real candidate."""
import contextlib
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from service import review_placement as rp, review_scheme as rs
from service.review_calibration import Refusal

FIXTURE = Path(__file__).parent / 'fixtures/scheme_invented.json'
CLEAN = {'commit': 'c' * 40, 'dirty': False}
TEMPLATE_SHA = rs.TEMPLATE_SHA  # captured before any test patches rs.TEMPLATE_SHA


def scheme():
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def public(data):
    """The invented input as one of public text: no document kept away, every section names its source, and the
    record of the freeze names its inputs."""
    data.update(not_shown=[], public_text=True, frozen={'inputs': {'sections.jsonl': 'a' * 64}})
    for n, section in enumerate(data['sections'], 1):
        section['source'] = {'title': f'Invented work {n}', 'url': f'https://x.invalid/work/{n}',
                             'licence': 'CC BY 4.0', 'note': 'excerpt, converted; formulas dropped'}
    return data


class PageTest(unittest.TestCase):
    def setUp(self):
        self.data = scheme()
        self.view, self.shows = rs.page_data(self.data)

    def refuses(self, pattern, change):
        data = copy.deepcopy(self.data)
        change(data)
        with self.assertRaisesRegex(Refusal, pattern):
            rs.page_data(data)

    def test_each_example_is_highlighted_in_place_in_reading_order(self):
        blocks = {b['id']: b['text'].encode('utf-16-le') for b in self.view['blocks']}
        got = [(self.shows[a['id']], blocks[a['block']][2 * a['start']:2 * a['end']].decode('utf-16-le'))
               for a in self.view['annotations']]
        want = [(name, s['text']) for sec in self.data['sections'] for p in sec['paragraphs'] for s in p['sentences']
                for name in ([s['role']] if 'role' in s else []) + s.get('marks', [])]
        self.assertEqual(got, want)
        self.assertEqual(len(self.shows), 6)

    def test_the_text_is_whole_and_in_order(self):
        self.assertEqual([(b['type'], b['text']) for b in self.view['blocks']],
                         [pair for s in self.data['sections']
                          for pair in [('h2', s['heading']), *(('p', p['text']) for p in s['paragraphs'])]])
        self.assertEqual(len({b['id'] for b in self.view['blocks']}), len(self.view['blocks']))

    def test_the_bubble_holds_name_definition_test_question_and_choices(self):
        first, second = self.view['annotations'][:2]
        self.assertEqual((first['title'], second['title']), ('Role: alpha (1 of 2)',
                                                             'Role: beta (1 of 2)'))
        self.assertEqual(first['body'], 'Definition: The sentence sets the scene for the walk. Test: Could a walker '
                                        'read it before leaving? Question: Is this one role, and is the name right?')
        self.assertIn('on the way. Test: ', second['body'])  # a missing full stop is added
        self.assertEqual(self.view['annotations'][2]['title'], 'Mark: gamma (1 of 2)')
        for a in self.view['annotations']:
            self.assertEqual((a['side'], a['kind'], a['status']), ('right', 'question', 'open'))
            self.assertEqual(a['options'], ['Keep', 'Rename', 'Merge with another', 'Split', 'Drop'])
        self.assertEqual(list(self.view['option_hints']), self.view['annotations'][0]['options'])

    def test_no_candidate_shows_outside_the_margin(self):
        self.assertNotIn('categories', self.view)  # the template prints them in a strip above the text
        rest = json.dumps({k: v for k, v in self.view.items() if k != 'annotations'}, ensure_ascii=False)
        for c in self.data['candidates']:
            for field in ('name', 'definition', 'test', 'question'):
                self.assertNotIn(c[field], rest)

    def test_a_caveat_goes_in_meta_and_may_not_name_a_candidate(self):
        self.assertEqual(self.view['meta']['Examples'], 'invented, to try the page')
        for meta in ({'Note': 'Alpha is weak'}, {'gamma': 'few'}, {'Note': self.data['candidates'][1]['question']}):
            self.refuses('meta', lambda d: d.update(meta=meta))
        self.refuses('meta', lambda d: d.update(meta=['x']))
        self.data['meta'] = {'Note': 'alphabetical'}  # a whole word counts, not a part of one
        rs.page_data(self.data)

    def test_a_candidate_without_an_example_refuses_by_name(self):
        self.refuses('delta', lambda d: d['candidates'].append(dict(d['candidates'][0], name='delta')))

    def test_a_document_not_to_be_shown_refuses(self):
        self.refuses('not to be shown', lambda d: d['sections'][1].update(document='kept-away-2'))
        self.refuses('not to be shown', lambda d: d['sections'][1].update(document=' kept-away-2 '))
        self.refuses('not_shown', lambda d: d.pop('not_shown'))
        self.refuses('not_shown', lambda d: d.update(not_shown=[]))
        self.refuses('not_shown', lambda d: d.update(not_shown=[7]))

    def test_malformed_input_refuses(self):
        sentence = lambda d, n=0: d['sections'][0]['paragraphs'][0]['sentences'][n]
        for pattern, change in (
                ('not a proposed role', lambda d: sentence(d).update(role='omega')),
                ('not a proposed role', lambda d: sentence(d).update(role='gamma')),
                ('not a proposed mark', lambda d: sentence(d).update(marks=['alpha'])),
                ('twice', lambda d: sentence(d).update(marks=['gamma', 'gamma'])),
                ('marks', lambda d: sentence(d).update(marks='gamma')),
                ('mark', lambda d: sentence(d).update(mark='gamma')),  # a misspelt key loses no example
                ('paragraph', lambda d: sentence(d, 1).update(text='Not there.')),
                ('heading', lambda d: d['sections'][0].update(heading=' ')),
                ('test', lambda d: d['candidates'][0].pop('test')),
                ('kind', lambda d: d['candidates'][0].update(kind='move')),
                ('twice', lambda d: d['candidates'][2].update(name='Alpha')),
                ('sections', lambda d: d.update(sections={}))):
            with self.subTest(pattern):
                self.refuses(pattern, change)

    def test_candidate_optional_note_and_fields_appear_in_margin_bubble_only(self):
        data = copy.deepcopy(self.data)
        data['candidates'][0]['note'] = 'Passed after one revision'
        data['candidates'][0]['fields'] = {'Decided on': 'set 2', 'Near the line': 'kappa'}
        view, _ = rs.page_data(data)
        first = view['annotations'][0]
        self.assertIn('Note: Passed after one revision.', first['body'])
        self.assertEqual(first['fields'], {'Decided on': 'set 2', 'Near the line': 'kappa'})
        self.assertNotIn('fields', view['annotations'][1])
        rest = json.dumps({k: v for k, v in view.items() if k != 'annotations'}, ensure_ascii=False)
        self.assertNotIn('Passed after one revision', rest)
        self.refuses('fields', lambda d: d['candidates'][0].update(fields=['bad']))
        self.refuses('note', lambda d: d['candidates'][0].update(note='  '))

    def test_dropped_candidates_render_appendix_and_refuse_malformed(self):
        data = copy.deepcopy(self.data)
        data['dropped'] = [
            {'kind': 'role', 'name': 'delta', 'definition': 'A spare role.', 'test': 'Is it spare?',
             'reason': 'too rare in this order', 'note': 'Missed threshold slightly',
             'fields': {'Decided on': 'set 1', 'Figures': 'κ = 0.674, share = 2.7%'}},
            {'kind': 'mark', 'name': 'epsilon', 'definition': 'A spare mark.', 'test': 'Does it mark?',
             'reason': 'failed on kappa'}]
        view, shows = rs.page_data(data)
        self.assertEqual(view['blocks'][-3], {'id': 'dropped-heading', 'type': 'h2',
                                              'text': 'Candidates dropped by MV-42'})
        self.assertEqual(view['blocks'][-2]['id'], 'dropped-1')
        self.assertIn('delta', view['blocks'][-2]['text'])
        self.assertIn('too rare in this order', view['blocks'][-2]['text'])
        self.assertEqual(view['blocks'][-1]['id'], 'dropped-2')
        dropped_ann = view['annotations'][-2:]
        self.assertEqual([a['id'] for a in dropped_ann], ['d001', 'd002'])
        self.assertEqual(shows['d001'], 'delta')
        self.assertEqual(shows['d002'], 'epsilon')
        self.assertEqual(dropped_ann[0]['title'], 'Dropped role: delta')
        self.assertIn('Definition: A spare role.', dropped_ann[0]['body'])
        self.assertIn('Test: Is it spare?', dropped_ann[0]['body'])
        self.assertIn('Dropped: too rare in this order.', dropped_ann[0]['body'])
        self.assertIn('Note: Missed threshold slightly.', dropped_ann[0]['body'])
        self.assertEqual(dropped_ann[0]['fields'], {'Decided on': 'set 1', 'Figures': 'κ = 0.674, share = 2.7%'})
        self.assertNotIn('fields', dropped_ann[1])
        self.assertEqual([o['label'] for o in dropped_ann[0]['options']], ['Leave dropped', 'Keep'])
        self.assertTrue(all(o['hint'] for o in dropped_ann[0]['options']))
        self.assertIn('Leave dropped', view['option_hints'])
        blocks = {b['id']: b['text'].encode('utf-16-le') for b in view['blocks']}
        for a in dropped_ann:
            self.assertEqual(blocks[a['block']][2 * a['start']:2 * a['end']].decode('utf-16-le'),
                             next(b['text'] for b in view['blocks'] if b['id'] == a['block']))
        for pattern, change in (
                ('dropped', lambda d: d.update(dropped='bad')),
                ('kind', lambda d: d.update(dropped=[{'kind': 'move', 'name': 'x', 'definition': 'a',
                                                      'test': 'b', 'reason': 'c'}])),
                ('reason', lambda d: d.update(dropped=[{'kind': 'role', 'name': 'x', 'definition': 'a',
                                                        'test': 'b'}])),
                ('twice', lambda d: d.update(dropped=[{'kind': 'role', 'name': 'Alpha', 'definition': 'a',
                                                       'test': 'b', 'reason': 'c'}])),
                ('twice', lambda d: d.update(dropped=[{'kind': 'role', 'name': 'x', 'definition': 'a',
                                                       'test': 'b', 'reason': 'c'},
                                                      {'kind': 'mark', 'name': 'X', 'definition': 'a',
                                                       'test': 'b', 'reason': 'c'}])),
                ('meta', lambda d: d.update(meta={'Note': 'delta was dropped'},
                                            dropped=[{'kind': 'role', 'name': 'delta', 'definition': 'a',
                                                      'test': 'b', 'reason': 'c'}]))):
            with self.subTest(pattern):
                self.refuses(pattern, change)


class PublicPageTest(unittest.TestCase):
    """What MV-124's public input needs of the builder; MV-43's input reads as before (the tests above)."""
    ONLY = {'kind': 'mark', 'name': 'delta', 'definition': 'The sentence is sure of itself.',
            'test': 'Is there a word that says so?', 'question': 'Is this worth a mark?',
            'note': 'No example is shown: the ones on file follow an older wording', 'definition_only': True}

    def setUp(self):
        self.data = scheme()

    def refuses(self, pattern, change):
        data = copy.deepcopy(self.data)
        change(data)
        with self.assertRaisesRegex(Refusal, pattern):
            rs.page_data(data)

    def test_public_text_may_have_no_document_to_keep_away(self):
        public(self.data)
        view, shows = rs.page_data(self.data)
        self.assertEqual((len(shows), len(view['blocks'])), (6, len(rs.page_data(scheme())[0]['blocks'])))
        for wrong in ('yes', False, 1):
            self.refuses('public_text', lambda d: d.update(public_text=wrong))
        self.refuses('not_shown', lambda d: d.pop('not_shown'))  # the list itself is still asked for
        self.refuses('not to be shown', lambda d: (d.update(not_shown=['kept-away-2']),  # a list given still holds
                                                   d['sections'][1].update(document='kept-away-2')))

    def test_a_candidate_shown_by_definition_only_stands_after_the_text(self):
        self.data['candidates'].append(dict(self.ONLY))
        view, shows = rs.page_data(self.data)
        self.assertEqual(view['blocks'][-2], {'id': 'only-heading', 'type': 'h2', 'text': 'Shown by definition only'})
        self.assertEqual(view['blocks'][-1], {'id': 'only-1', 'type': 'p',
                                              'text': 'Mark: delta — no example sentence is shown.'})
        last = view['annotations'][-1]
        self.assertEqual((last['id'], shows[last['id']], last['title']), ('q007', 'delta',
                                                                          'Mark: delta (definition only)'))
        self.assertEqual(last['body'], 'Definition: The sentence is sure of itself. Test: Is there a word that says '
                                       'so? Question: Is this worth a mark? Note: No example is shown: the ones on '
                                       'file follow an older wording.')
        self.assertEqual(last['options'], ['Keep', 'Rename', 'Merge with another', 'Split', 'Drop'])
        self.assertEqual((last['block'], last['start'], last['end'], last['side'], last['kind'], last['status']),
                         ('only-1', 0, len(view['blocks'][-1]['text']), 'right', 'question', 'open'))
        self.assertEqual(view['annotations'][0]['title'], 'Role: alpha (1 of 2)')  # the others count as before
        self.assertEqual(len(view['annotations']), 7)

    def test_definition_only_is_explicit_and_never_beside_an_example(self):
        sentence = lambda d: d['sections'][0]['paragraphs'][0]['sentences'][0]
        add = lambda d, **over: d['candidates'].append({**self.ONLY, **over})
        self.refuses('definition_only', lambda d: add(d, definition_only='yes'))
        self.refuses('definition_only', lambda d: add(d, definition_only=False))
        self.refuses('definition_only', lambda d: d['candidates'].append(
            {k: v for k, v in self.ONLY.items() if k != 'note'}))  # the page says why no example stands
        self.refuses('definition only', lambda d: (add(d), sentence(d).update(marks=['delta'])))
        self.refuses('no example sentence for delta', lambda d: d['candidates'].append(
            {k: v for k, v in self.ONLY.items() if k != 'definition_only'}))

    def test_the_dropped_appendix_names_who_dropped_and_stands_last(self):
        self.data['candidates'].append(dict(self.ONLY))
        self.data.update(dropped_by='the last revision of the scheme', dropped=[
            {'kind': 'mark', 'name': 'epsilon', 'definition': 'A spare mark.', 'test': 'Does it mark?',
             'reason': 'the readers did not agree on it'}])
        view, _ = rs.page_data(self.data)
        self.assertEqual([b['id'] for b in view['blocks'][-4:]], ['only-heading', 'only-1', 'dropped-heading',
                                                                  'dropped-1'])
        self.assertEqual(view['blocks'][-2]['text'], 'Candidates dropped by the last revision of the scheme')
        hints = {o['label']: o['hint'] for o in view['annotations'][-1]['options']}
        self.assertEqual(list(hints), ['Leave dropped', 'Keep'])
        self.assertIn('as the last revision of the scheme dropped it', hints['Leave dropped'])
        self.assertEqual(view['option_hints']['Leave dropped'], hints['Leave dropped'])
        self.assertNotIn('MV-42', json.dumps(view, ensure_ascii=False))
        self.refuses('dropped_by', lambda d: d.update(dropped_by=' '))
        self.refuses('dropped_by', lambda d: d.update(dropped_by=7))

    def test_a_section_names_its_source_in_the_left_margin_beside_its_heading(self):
        plain, plain_shows = rs.page_data(scheme())
        view, shows = rs.page_data(public(self.data))
        self.assertEqual(view['blocks'], plain['blocks'])  # nothing is added to the paper
        self.assertEqual(shows, plain_shows)  # a source is no question: it has no place in the key
        left = [a for a in view['annotations'] if a['side'] == 'left']
        self.assertEqual([a for a in view['annotations'] if a['side'] != 'left'], plain['annotations'])
        self.assertEqual(left, [
            {'id': f'src{n:03d}', 'block': f's{n}-heading', 'side': 'left', 'kind': 'source',
             'title': f'Invented work {n}', 'body': 'excerpt, converted; formulas dropped',
             'fields': {'URL': f'https://x.invalid/work/{n}', 'Licence': 'CC BY 4.0'}} for n in (1, 2)])
        self.assertEqual(len({a['id'] for a in view['annotations']}), len(view['annotations']))
        del self.data['sections'][0]['source']['note']  # the words beside the title are the input's to give
        self.assertNotIn('body', rs.page_data(self.data)[0]['annotations'][-2])
        data = scheme()  # an input of MV-43's form may name a source too, and need not
        data['sections'][1]['source'] = {'title': 'A work', 'url': 'http://x.invalid/a', 'licence': 'CC0'}
        self.assertEqual([a['block'] for a in rs.page_data(data)[0]['annotations'] if a['side'] == 'left'],
                         ['s2-heading'])

    def test_public_text_is_checked_from_the_input_itself(self):
        """The claim alone opens nothing: an input of public text says where each section is published and under
        which licence, and which files its freeze was made from."""
        source = lambda d: d['sections'][1]['source']
        for pattern, change in (
                ('section 2.*source', lambda d: d['sections'][1].pop('source')),
                ('frozen.*inputs', lambda d: d.pop('frozen')),
                ('frozen.*inputs', lambda d: d['frozen'].pop('inputs')),
                ('frozen.*inputs', lambda d: d['frozen'].update(inputs={})),
                ('frozen.*inputs', lambda d: d['frozen'].update(inputs=['a' * 64])),
                ('frozen.*inputs', lambda d: d['frozen'].update(inputs={'sections.jsonl': 'a' * 63})),
                ('frozen.*inputs', lambda d: d['frozen'].update(inputs={'sections.jsonl': 'A' * 64})),
                ('frozen.*inputs', lambda d: d['frozen'].update(inputs={' ': 'a' * 64})),
                ('source', lambda d: source(d).pop('licence')),
                ('source', lambda d: source(d).pop('title')),
                ('source', lambda d: source(d).update(author='N. N.')),  # an unknown key loses nothing silently
                ('title', lambda d: source(d).update(title=' ')),
                ('licence', lambda d: source(d).update(licence=7)),
                ('note', lambda d: source(d).update(note='')),
                ('url', lambda d: source(d).update(url='x.invalid/work/2')),
                ('url', lambda d: source(d).update(url='file:///work/private.txt')),
                ('url', lambda d: source(d).update(url='https://x.invalid/a b')),
                ('source', lambda d: d['sections'][1].update(source='https://x.invalid/work/2'))):
            with self.subTest(pattern):
                data = public(scheme())
                change(data)
                with self.assertRaisesRegex(Refusal, pattern):
                    rs.page_data(data)
        self.refuses('url', lambda d: d['sections'][0].update(  # a source is well formed wherever it stands
            source={'title': 'A work', 'url': 'nowhere', 'licence': 'CC0'}))

    def test_an_input_in_the_form_of_mv43_gives_the_page_of_the_base_commit(self):
        """The digest is of this page as the builder of base 0ea716fc made it, before MV-124 touched the builder:
        MV-43's frozen page stays reproducible."""
        self.data['candidates'][0] |= {'note': 'Passed after one revision', 'fields': {'Decided on': 'set 2'}}
        self.data['dropped'] = [{'kind': 'role', 'name': 'delta', 'definition': 'A spare role.',
                                 'test': 'Is it spare?', 'reason': 'too rare in this order',
                                 'fields': {'Decided on': 'set 1'}}]
        made = json.dumps(rs.page_data(self.data), ensure_ascii=False, sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(made).hexdigest(),
                         '42625405602e9b31ff5d1a660054cd185491bd61c8f6d22e20133e69e21897e9')

    def test_the_long_form_of_public_text_gives_the_page_of_the_base_commit(self):
        """The digest is of the builder of base 6c058e25 on an input in the form of MV-124's third build."""
        data = public(self.data)
        data['candidates'].append(dict(self.ONLY))
        data.update(dropped_by='the last revision of the scheme', dropped=[
            {'kind': 'mark', 'name': 'epsilon', 'definition': 'A spare mark.', 'test': 'Does it mark?',
             'reason': 'the readers did not agree on it'}])
        made = json.dumps(rs.page_data(data), ensure_ascii=False, sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(made).hexdigest(), '5b82be05a853d27f4208dcdedc9cc61b9e86e622a12d900e83c13f82b32fa702')

    def test_the_record_of_the_freeze_rides_along_and_is_not_on_the_page(self):
        plain, _ = rs.page_data(scheme())
        self.data['frozen'] = {'rule': 'zzz-the-rule', 'counts': {'alpha': 2}}
        view, _ = rs.page_data(self.data)
        self.assertEqual(view, plain)
        self.refuses('frozen', lambda d: d.update(frozen=['zzz']))


def short(data):
    """The invented input in the short form (D-130): public, one label by definition only, one dropped, one that is
    only proposed, and for each label one plain sentence and a few words on how far two readers agree."""
    public(data)
    data['candidates'].append(dict(PublicPageTest.ONLY))
    data['candidates'].append({'kind': 'mark', 'name': 'zeta_or_zulu', 'definition': 'A mark not yet in the scheme.',
                               'test': 'Is it new?', 'question': 'Add it?', 'proposed': True})
    for c, plain, firm in zip(data['candidates'], (
            'Sets the scene for the walk.', 'Tells what the walker met.', 'Counts something.', 'Is sure of itself.',
            'Says what is dry.'), ('Readers agree well enough.', 'Weak: readers often disagree.',
                                   'Weak in one of two tests.', 'A word list.', 'Weak on walks.'), strict=True):
        c.update(plain=plain, firm=firm)
        c['question'] = c['question'] if 'proposed' in c else 'Keep it?'
    data['sections'][0]['paragraphs'][0]['sentences'][1]['marks'] = ['zeta_or_zulu']
    data['candidates'][1].update(name='beta_or_bravo', fields={'Nearest neighbour': 'alpha'})
    for section in data['sections']:
        for p in section['paragraphs']:
            for s in p['sentences']:
                if s.get('role') == 'beta':
                    s['role'] = 'beta_or_bravo'
    data.update(short=True, dropped=[{
        'kind': 'mark', 'name': 'epsilon_or_echo', 'definition': 'A spare mark, in its full wording.',
        'test': 'Does it mark?', 'reason': 'two readers did not agree on it', 'plain': 'Marks a spare thing.',
        'note': 'Tried five times'}])
    data['meta'] = {'Labels': 'made by a machine'}
    return data


def accepted(data):
    """The short input after the second role was accepted: it has a date and no question."""
    data['candidates'][1]['accepted'] = '19 December 2026'
    del data['candidates'][1]['question']
    return data


class ShortPageTest(unittest.TestCase):
    """D-130: one question for each label, at its first example; the full wording behind a click; a time limit."""

    def setUp(self):
        self.data = short(scheme())
        self.view, self.shows = rs.page_data(self.data)
        self.by = {a['id']: a for a in self.view['annotations']}
        self.texts = {b['id']: b['text'].encode('utf-16-le') for b in self.view['blocks']}

    def at(self, a):
        return self.texts[a['block']][2 * a['start']:2 * a['end']].decode('utf-16-le')

    def refuses(self, pattern, change):
        data = copy.deepcopy(self.data)
        change(data)
        with self.assertRaisesRegex(Refusal, pattern):
            rs.page_data(data)

    def test_each_label_has_one_question_at_its_first_example(self):
        asked = [a for a in self.view['annotations'] if a.get('options')]
        self.assertEqual([(a['id'], a['title'], self.shows[a['id']]) for a in asked], [
            ('q001', 'Role: alpha', 'alpha'), ('q002', 'Candidate mark: zeta or zulu', 'zeta_or_zulu'),
            ('q003', 'Role: beta or bravo', 'beta_or_bravo'), ('q004', 'Mark: gamma', 'gamma'),
            ('q005', 'Mark: delta', 'delta'), ('d001', 'Mark: epsilon or echo', 'epsilon_or_echo')])
        self.assertEqual(set(self.shows), {a['id'] for a in asked})
        self.assertEqual(self.at(asked[0]), 'The path to the mill starts behind the old school and follows the stream.')
        self.assertEqual({(a['side'], a['kind'], a['status']) for a in asked}, {('right', 'question', 'open')})
        self.assertEqual(asked[0]['body'], 'Sets the scene for the walk.')
        self.assertEqual(list(asked[0]['fields'].items()),
                         [('Agreement', 'Readers agree well enough.'), ('Question', 'Keep it?')])
        self.assertEqual(asked[0]['options'], ['Keep', 'Rename', 'Merge with another', 'Split', 'Drop'])
        self.assertEqual((asked[-1]['body'], asked[-1]['fields']),
                         ('Marks a spare thing.', {'Question': 'Leave it dropped?'}))
        self.assertEqual([o['label'] for o in asked[-1]['options']], ['Leave dropped', 'Keep'])

    def test_a_proposed_label_is_named_so_and_has_its_own_two_answers(self):
        got = self.by['q002']
        self.assertEqual((got['body'], got['fields']),
                         ('Says what is dry.', {'Agreement': 'Weak on walks.', 'Question': 'Add it?'}))
        self.assertEqual([o['label'] for o in got['options']], ['Leave out', 'Add'])
        self.assertTrue(all(o['hint'] for o in got['options']))
        self.assertFalse({'choice', 'default', 'selected'} & set(got))  # nothing is chosen beforehand
        self.assertEqual(got['status'], 'open')
        self.refuses('proposed', lambda d: d['candidates'][4].update(proposed='yes'))
        self.refuses('proposed', lambda d: (d.pop('short'), [c.pop('plain') for c in d['candidates'] + d['dropped']],
                                            [c.pop('firm') for c in d['candidates']]))  # the long form has none

    def test_the_words_on_agreement_have_a_line_of_their_own_in_every_bubble_or_in_none(self):
        for ident, name in self.shows.items():
            c = next((c for c in self.data['candidates'] if c['name'] == name), None)
            if c:  # the template shows the body, then each field on a line of its own, then the answers
                self.assertEqual(self.by[ident]['body'], c['plain'])
                self.assertEqual(list(self.by[ident]['fields'].items()),
                                 [('Agreement', c['firm']), ('Question', c['question'])])
        self.refuses('firm', lambda d: d['candidates'][0].pop('firm'))
        self.refuses('firm', lambda d: d['candidates'][0].update(firm='word ' * 12 + 'word.'))
        self.refuses('firm', lambda d: d['candidates'][0].update(firm='Agreed. Or not.'))
        for c in self.data['candidates']:
            c.pop('firm')
        view, _ = rs.page_data(self.data)
        first = next(a for a in view['annotations'] if a['id'] == 'q001')
        self.assertEqual(first['body'], 'Sets the scene for the walk. Keep it?')  # without them as it was
        self.assertNotIn('fields', first)

    def test_a_further_example_shows_the_label_and_asks_nothing(self):
        again = [a for a in self.view['annotations'] if a['id'].startswith('e')]
        self.assertEqual([(a['id'], a['title'], self.at(a)) for a in again], [
            ('e001', 'Again: alpha', 'The lock closes at dusk, and boats wait below it until morning.'),
            ('e002', 'Again: gamma', 'That evening eleven boats were waiting.'),
            ('e003', 'Again: beta or bravo', 'One of them drifted loose and turned slowly in the basin.')])
        for a in again:  # the template gives an item of this kind no status, no answer and no note, and counts none
            self.assertEqual((a['side'], a['kind']), ('right', 'meta'))
            self.assertFalse({'options', 'body', 'status', 'fields'} & set(a))

    def test_an_accepted_label_is_shown_in_full_and_asks_nothing(self):
        before, data = rs.estimate(self.data), accepted(self.data)
        view, shows = rs.page_data(data)
        by = {a['title']: a for a in view['annotations']}
        got = by['Role: beta or bravo']
        self.assertEqual((got['side'], got['kind'], got['status'], got['options']), ('right', 'decision', 'decided', []))
        self.assertEqual(got['body'], 'Tells what the walker met.')
        self.assertEqual(list(got['fields'].items()), [('Agreement', 'Weak: readers often disagree.'),
                                                       ('Decision', 'Accepted on 19 December 2026.')])
        self.assertEqual(self.at(got), self.at(self.by['q003']))  # at its first example, as before
        full = by['Full wording: beta or bravo']
        self.assertEqual((full['body'], full['fields']), next(
            (a['body'], a['fields']) for a in self.view['annotations'] if a['title'] == 'Full wording: beta or bravo'))
        self.assertIn('Again: beta or bravo', by)
        asked = [a for a in view['annotations'] if a['kind'] == 'question']
        self.assertEqual([a['id'] for a in asked], ['q001', 'q002', 'q003', 'q004', 'd001'])
        self.assertEqual(set(shows), {a['id'] for a in asked})
        self.assertNotIn('beta_or_bravo', shows.values())
        self.assertEqual(len({a['id'] for a in view['annotations']}), len(view['annotations']))
        self.assertIn('these 6 labels', view['subtitle'])
        self.assertIn('1 already accepted; 5 ask one question each', view['subtitle'])
        self.assertNotIn('accepted', self.view['subtitle'])
        after = rs.estimate(data)
        self.assertEqual((after['questions'], after['answering_seconds']), (5, 75))
        self.assertEqual(after['words']['answers'], before['words']['answers'] - 7)
        self.assertEqual(after['words']['questions'], before['words']['questions'] - 2)
        self.assertEqual(after['words']['definitions'], before['words']['definitions'] + 5)  # the date; Decision, Question
        self.assertEqual(after['words_behind_a_click'], before['words_behind_a_click'])

    def test_what_an_accepted_label_may_not_have(self):
        accepted(self.data)
        for change in (dict(question='Keep it?'), dict(proposed=True), dict(accepted=True), dict(accepted='last week')):
            with self.subTest(change):
                self.refuses('accepted|question', lambda d: d['candidates'][1].update(change))
        self.refuses('accepted|firm', lambda d: [c.pop('firm') for c in d['candidates']])
        self.refuses('question', lambda d: d['candidates'][0].pop('question'))

    def test_a_word_on_the_examples_follows_the_plain_sentence(self):
        self.data['candidates'][0]['aside'] = 'The examples here are poor; the role is mainly scenery.'
        view, _ = rs.page_data(self.data)
        first = next(a for a in view['annotations'] if a['id'] == 'q001')
        self.assertEqual(first['body'], 'Sets the scene for the walk. The examples here are poor; the role is mainly '
                                        'scenery.')
        self.assertEqual(rs.estimate(self.data)['words']['definitions'],
                         rs.estimate(short(scheme()))['words']['definitions'] + 10)
        self.refuses('15 words', lambda d: d['candidates'][0].update(aside='word ' * 15 + 'word.'))
        self.refuses('one sentence', lambda d: d['candidates'][0].update(aside='Poor. Or not.'))

    def test_the_full_wording_stands_in_the_left_margin_beside_the_question(self):
        full = [a for a in self.view['annotations'] if a['id'].startswith('w')]
        asked = [a for a in self.view['annotations'] if a.get('options')]
        self.assertEqual([(a['block'], a['start'], a['end']) for a in full],
                         [(a['block'], a['start'], a['end']) for a in asked])
        self.assertEqual({(a['side'], a['kind']) for a in full}, {('left', 'meta')})
        self.assertEqual([a['title'] for a in full][:3],
                         ['Full wording: alpha', 'Full wording: zeta or zulu', 'Full wording: beta or bravo'])
        self.assertEqual(full[0]['body'], 'Definition: The sentence sets the scene for the walk. Test: Could a walker '
                                          'read it before leaving?')
        self.assertEqual(full[2]['fields'], {'Name': 'beta_or_bravo', 'Nearest neighbour': 'alpha'})
        self.assertIn('Note: No example is shown', full[4]['body'])
        self.assertEqual(full[5]['body'], 'Definition: A spare mark, in its full wording. Test: Does it mark? '
                                          'Note: Tried five times.')
        shown = json.dumps([self.view['blocks'], self.view['meta'], asked], ensure_ascii=False)
        for c in self.data['candidates'] + self.data['dropped']:
            self.assertNotIn(c['definition'], shown)
            self.assertNotIn(c['test'], shown)

    def test_labels_without_an_example_come_after_the_text_in_the_same_form(self):
        self.assertEqual([(b['type'], b['text']) for b in self.view['blocks'][-4:]], [
            ('h2', 'Shown by definition only'), ('p', 'Mark: delta — no example in this text.'),
            ('h2', 'Dropped from the scheme'), ('p', 'Mark: epsilon or echo — two readers did not agree on it.')])
        self.assertEqual(self.at(self.by['q005']), 'Mark: delta — no example in this text.')

    def test_the_first_screen_says_what_is_asked_and_the_time(self):
        minutes = math.ceil(rs.estimate(self.data)['seconds'] / 60)  # rounded up, never down
        self.assertEqual(list(self.view['meta'].items()),
                         [('Labels', 'made by a machine'), ('Time', f'about {minutes} minutes, full wordings '
                                                                        'not counted')])
        self.assertIn('6 labels', self.view['subtitle'])
        self.assertIn('rough as converted', self.view['subtitle'])
        self.refuses('meta', lambda d: d.update(meta={'Note': 'beta or bravo is weak'}))
        self.refuses('meta', lambda d: d.update(meta={'Time': 'a minute'}))

    def test_the_estimate_counts_every_word_shown_without_a_click_once(self):
        got = rs.estimate(self.data)
        n = lambda *texts: sum(len(t.split()) for t in texts)
        paper = [b for b in self.view['blocks'] if b['type'] == 'p']
        items = self.view['annotations']
        want = {
            'introduction': n(self.view['title'], self.view['subtitle'], *self.view['meta'],
                              *self.view['meta'].values()),
            'text': n(*(b['text'] for b in paper[:-2])),
            'headings': n(*(b['text'] for b in self.view['blocks'] if b['type'] == 'h2'),
                          *(b['text'] for b in paper[-2:])),
            'sources': n(*(x for a in items if a['kind'] == 'source'
                           for x in (a['title'], a['body'], *a['fields'], *a['fields'].values()))),
            'labels': n(*(a['title'] for a in items if a['kind'] != 'source')),
            'definitions': 6 + 5 + 2 + 4 + 4 + 4 + (4 + 4 + 6 + 3 + 3) + (2 * 5 + 1),  # with agreement, line names
            'questions': 4 * 2 + 2 + 3,
            'answers': 4 * 7 + 3 + 3}
        self.assertEqual(got['words'], want)
        self.assertEqual((got['words_shown'], got['questions']), (sum(want.values()), 6))
        self.assertAlmostEqual(got['reading_seconds'], sum(want.values()) * 60 / 200)
        self.assertEqual(got['answering_seconds'], 90)
        self.assertAlmostEqual(got['seconds'], got['reading_seconds'] + 90)
        behind = n(*(x for a in items if a['id'].startswith('w')
                     for x in (a['body'], *a['fields'], *a['fields'].values())))
        self.assertEqual(got['words_behind_a_click'], behind)
        self.assertEqual((rs.WORDS_A_MINUTE, rs.SECONDS_A_QUESTION, rs.SHORT_LIMIT), (200, 15, 13 * 60))

    def test_the_short_form_is_explicit_and_needs_one_plain_sentence_for_each_label(self):
        self.refuses('short', lambda d: d.update(short='yes'))
        self.refuses('plain', lambda d: d.pop('short'))  # the long form has no place for it
        self.refuses('plain', lambda d: d['candidates'][0].pop('plain'))
        self.refuses('plain', lambda d: d['dropped'][0].pop('plain'))
        self.refuses('25 words', lambda d: d['candidates'][0].update(plain='word ' * 25 + 'word.'))
        self.refuses('one sentence', lambda d: d['candidates'][0].update(plain='Sets the scene. Or not.'))
        self.refuses('one sentence', lambda d: d['candidates'][0].update(plain='Sets the scene'))
        self.data['candidates'][0]['plain'] = 'word ' * 24 + 'word.'
        rs.page_data(self.data)


class BuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.out, self.root, template = base / 'out', base / 'root', base / 'index.html'
        self.outside = (b'<!doctype html><script type="application/json" id="review-data">', b'</script><p>end')
        template.write_bytes(self.outside[0] + b'\n{}\n' + self.outside[1])
        self.out.mkdir()
        (self.out / 'freeze.json').write_bytes(FIXTURE.read_bytes())
        for target, name, value in ((rp, 'TEMPLATE', template), (rp, 'code_commit', lambda: CLEAN),
                                    (rs, 'TEMPLATE_SHA', hashlib.sha256(template.read_bytes()).hexdigest())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def built(self):
        got = rs.build(self.out, self.root)
        html = (self.root / f'pages/{rs.PAGE}.html').read_bytes()
        self.assertTrue(html.startswith(self.outside[0]) and html.endswith(self.outside[1]))
        return got, json.loads(html[len(self.outside[0]):-len(self.outside[1])])

    def save(self, doc, answers):
        path = self.root / 'answers.json'
        path.write_text(json.dumps({rs.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'],
                                              'answers': answers}}))
        return path

    def test_pinned_template_sha_is_repaired_doc_review(self):
        self.assertEqual(TEMPLATE_SHA, '1bd688d929a41b214d3b5c0931f26949a980097355dd7015802fd9193a89daa0')

    def test_build_registers_the_page_and_keeps_its_key_private(self):
        got, doc = self.built()
        self.assertEqual((got['candidates'], got['examples'], got['sections']), (3, 6, 2))
        self.assertEqual(json.loads((self.root / 'pages.json').read_text()), {rs.PAGE: rs.TITLE})
        self.assertEqual(len(list(self.out.glob('key-*.json'))), 1)
        self.assertEqual(doc['schema'], 'doc-review/1')
        with self.assertRaisesRegex(Refusal, 'exists'):
            rs.build(self.out, self.root)

    def test_a_refused_build_writes_nothing(self):
        for change in (lambda: rp.TEMPLATE.write_bytes(rp.TEMPLATE.read_bytes() + b'\n'),
                       lambda: (self.out / 'freeze.json').write_text('{'),
                       lambda: (self.out / 'freeze.json').unlink()):
            change()
            with self.assertRaises(Refusal):
                rs.build(self.out, self.root)
            self.assertFalse(self.root.exists() or list(self.out.glob('key-*')))

    def test_summary_prints_counts_only(self):
        _, doc = self.built()
        before = rs.summary(self.out, self.root / 'answers.json')
        self.assertEqual((before['candidates'], before['candidates_answered'], before['complete']), (3, 0, False))
        # alpha, beta, gamma, alpha, gamma, beta
        ids = [a['id'] for a in doc['annotations']]
        path = self.save(doc, {ids[0]: {'choice': 'Rename', 'note': 'private words'}, ids[3]: {'choice': 'Keep'},
                               ids[1]: {'choice': 'Drop'}, ids[2]: {'choice': None, 'note': 'unsure'}})
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            rs.main(['summary', '--out', str(self.out), '--answers', str(path)])
        self.assertEqual(json.loads(printed.getvalue()), {
            'candidates': 3, 'candidates_answered': 2, 'complete': False, 'answered_in_two_ways': 1, 'examples': 6,
            'examples_answered': 3, 'comments': 2,
            'choices': {'Keep': 1, 'Rename': 1, 'Merge with another': 0, 'Split': 0, 'Drop': 1}})
        got = rs.summary(self.out, self.save(doc, {i: {'choice': 'Keep', 'note': ''} for i in ids[:3]}))
        self.assertEqual((got['complete'], got['answered_in_two_ways'], got['comments']), (True, 0, 0))

    def test_summary_refuses_another_build_and_malformed_answers(self):
        _, doc = self.built()
        first = doc['annotations'][0]['id']
        for over, answers in (({'id': rs.PAGE + ':' + 'd' * 64}, {}), ({}, {'x': {'choice': 'Keep'}}),
                              ({}, {first: {'choice': 'Other'}}), ({}, {first: {'choice': None, 'note': 5}})):
            with self.subTest(answers=answers), self.assertRaises(Refusal):
                rs.summary(self.out, self.save({**doc, **over}, answers))

    def test_build_and_summary_count_dropped_candidate_answers(self):
        data = scheme()
        data['dropped'] = [
            {'kind': 'role', 'name': 'delta', 'definition': 'A spare role.', 'test': 'Is it spare?',
             'reason': 'too rare in this order'},
            {'kind': 'mark', 'name': 'epsilon', 'definition': 'A spare mark.', 'test': 'Does it mark?',
             'reason': 'failed on kappa'}]
        (self.out / 'freeze.json').write_text(json.dumps(data), encoding='utf-8')
        got, doc = self.built()
        self.assertEqual((got['candidates'], got['examples'], got['dropped']), (3, 6, 2))
        q_ids = [a['id'] for a in doc['annotations'] if a['id'].startswith('q')]
        d_ids = [a['id'] for a in doc['annotations'] if a['id'].startswith('d')]
        self.assertEqual(len(d_ids), 2)
        path = self.save(doc, {q_ids[0]: {'choice': 'Keep'}, q_ids[1]: {'choice': 'Drop'},
                               q_ids[2]: {'choice': 'Keep'}, d_ids[0]: {'choice': 'Keep', 'note': 'bring back'},
                               d_ids[1]: {'choice': 'Leave dropped'}})
        s = rs.summary(self.out, path)
        self.assertEqual(s['dropped'], 2)
        self.assertEqual(s['dropped_answered'], 2)
        self.assertEqual(s['dropped_choices'], {'Leave dropped': 1, 'Keep': 1})
        self.assertEqual(s['comments'], 1)
        self.assertTrue(s['complete'])
        # Invalid choice for a dropped item must be refused
        with self.assertRaises(Refusal):
            rs.summary(self.out, self.save(doc, {d_ids[0]: {'choice': 'Rename'}}))
        with self.assertRaises(Refusal):
            rs.summary(self.out, self.save(doc, {q_ids[0]: {'choice': 'Leave dropped'}}))


    def test_build_and_summary_count_a_candidate_shown_by_definition_only(self):
        data = public(scheme())
        data['candidates'].append(dict(PublicPageTest.ONLY))
        (self.out / 'freeze.json').write_text(json.dumps(data), encoding='utf-8')
        got, doc = self.built()
        self.assertEqual((got['candidates'], got['examples'], got['definition_only']), (4, 6, 1))
        self.assertEqual(got['sources'], 2)
        self.assertEqual([a['id'] for a in doc['annotations'] if a['side'] == 'left'], ['src001', 'src002'])
        key = json.loads(next(self.out.glob('key-*.json')).read_text(encoding='utf-8'))
        self.assertEqual(key['definition_only'], {'q007': 'delta'})
        before = rs.summary(self.out, self.root / 'answers.json')
        self.assertEqual((before['candidates'], before['examples'], before['definition_only'],
                          before['definition_only_answered'], before['complete']), (4, 6, 1, 0, False))
        ids = [a['id'] for a in doc['annotations']]
        s = rs.summary(self.out, self.save(doc, {i: {'choice': 'Keep'} for i in ids[:3]}))
        self.assertEqual((s['candidates_answered'], s['complete']), (3, False))  # delta is still open
        s = rs.summary(self.out, self.save(doc, {**{i: {'choice': 'Keep'} for i in ids[:3]},
                                                 'q007': {'choice': 'Rename', 'note': 'another name'}}))
        self.assertEqual((s['candidates_answered'], s['complete'], s['examples_answered'],
                          s['definition_only_answered'], s['comments']), (4, True, 3, 1, 1))
        self.assertEqual(s['choices'], {'Keep': 3, 'Rename': 1, 'Merge with another': 0, 'Split': 0, 'Drop': 0})
        with self.assertRaises(Refusal):
            rs.summary(self.out, self.save(doc, {'q007': {'choice': 'Leave dropped'}}))
        with self.assertRaises(Refusal):  # a source takes no answer
            rs.summary(self.out, self.save(doc, {'src001': {'choice': 'Keep'}}))

    def test_a_short_page_is_built_with_its_estimate_and_counted_by_label(self):
        data = short(scheme())
        (self.out / 'freeze.json').write_text(json.dumps(data), encoding='utf-8')
        got, doc = self.built()
        self.assertEqual((got['candidates'], got['examples'], got['definition_only'], got['dropped'],
                          got['questions'], got['sources']), (5, 7, 1, 1, 6, 2))
        self.assertEqual(got['estimate'], rs.estimate(data))
        key = json.loads(next(self.out.glob('key-*.json')).read_text(encoding='utf-8'))
        self.assertEqual(sorted(key['choices']), ['d001', 'q001', 'q002', 'q003', 'q004', 'q005'])
        self.assertEqual((key['proposed'], sorted(key['choices']['q002'])), ({'q002': 'zeta_or_zulu'}, ['Add', 'Leave out']))
        keep = {i: {'choice': 'Keep'} for i in ('q001', 'q003', 'q004', 'q005')} | {'q002': {'choice': 'Add'}}
        s = rs.summary(self.out, self.save(doc, keep))
        self.assertEqual((s['candidates'], s['candidates_answered'], s['complete']), (5, 5, True))
        self.assertEqual((s['questions'], s['questions_answered']), (6, 5))
        self.assertEqual((s['choices']['Keep'], s['proposed_choices']), (4, {'Leave out': 0, 'Add': 1}))
        with self.assertRaises(Refusal):  # a proposed label cannot be answered as one of the scheme
            rs.summary(self.out, self.save(doc, {'q002': {'choice': 'Keep'}}))
        s = rs.summary(self.out, self.save(doc, {**keep, 'd001': {'choice': 'Leave dropped', 'note': 'yes'}}))
        self.assertEqual((s['questions_answered'], s['comments']), (6, 1))
        for ident in ('e001', 'w001', 'src001'):
            with self.assertRaises(Refusal):
                rs.summary(self.out, self.save(doc, {ident: {'choice': 'Keep'}}))

    def test_an_accepted_label_takes_a_note_and_no_answer(self):
        (self.out / 'freeze.json').write_text(json.dumps(accepted(short(scheme()))), encoding='utf-8')
        got, doc = self.built()
        self.assertEqual((got['candidates'], got['accepted'], got['dropped'], got['questions']), (4, 1, 1, 5))
        key = json.loads(next(self.out.glob('key-*.json')).read_text(encoding='utf-8'))
        (ident, name), = key['accepted'].items()
        self.assertEqual((name, key['choices'][ident]), ('beta_or_bravo', {}))
        self.assertNotIn(ident, key['items'])
        answers = {i: {'choice': 'Keep'} for i in ('q001', 'q003', 'q004')} | {
            'q002': {'choice': 'Leave out'}, 'd001': {'choice': 'Leave dropped'}, ident: {'note': 'fine by me'}}
        s = rs.summary(self.out, self.save(doc, answers))
        self.assertEqual((s['questions'], s['questions_answered'], s['candidates'], s['complete']), (5, 5, 4, True))
        self.assertEqual((s['accepted'], s['comments']), (1, 1))
        with self.assertRaises(Refusal):
            rs.summary(self.out, self.save(doc, {ident: {'choice': 'Keep'}}))

    def test_a_short_page_above_the_limit_is_refused_and_nothing_is_written(self):
        data = short(scheme())
        (self.out / 'freeze.json').write_text(json.dumps(data), encoding='utf-8')
        seconds = rs.estimate(data)['seconds']
        with mock.patch.object(rs, 'SHORT_LIMIT', seconds - 0.1), self.assertRaisesRegex(Refusal, 'minutes'):
            rs.build(self.out, self.root)
        self.assertFalse(self.root.exists() or list(self.out.glob('key-*')))
        more = data['sections'][0]['paragraphs'][1]  # the real limit, with a text that is too long for it
        more['text'] = 'word ' * 2600
        (self.out / 'freeze.json').write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(Refusal, '13 minutes'):
            rs.build(self.out, self.root)
        more['text'] = 'word ' * 1500
        (self.out / 'freeze.json').write_text(json.dumps(data), encoding='utf-8')
        self.built()

    def test_a_build_of_mv43s_form_counts_no_source(self):
        got, doc = self.built()
        self.assertNotIn('sources', got)
        self.assertEqual({a['side'] for a in doc['annotations']}, {'right'})

    def test_a_build_refuses_public_text_that_is_only_claimed(self):
        data = scheme()
        data.update(not_shown=[], public_text=True)
        (self.out / 'freeze.json').write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(Refusal, 'source|inputs'):
            rs.build(self.out, self.root)
        self.assertFalse(self.root.exists() or list(self.out.glob('key-*')))


if __name__ == '__main__':
    unittest.main()
