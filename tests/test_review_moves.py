"""The moves page (MV-22, in colour by MV-25) on invented text: section rule, marks, page, build and summary. No
corpus, no label file."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from service import review_moves as rm, review_placement as rp
from service.review_calibration import Refusal

TEMPLATE_SHA = getattr(rm, 'TEMPLATE_SHA', None)  # before a test puts its own in place
CLEAN = {'commit': 'c' * 40, 'dirty': False}
MOVES = {'orient': 'Tells the reader where the text is going.', 'report': 'States a result </script><b>x</b>.'}


def sent(word, n=25):
    return f'The {word} ' + ' '.join(['plain'] * (n - 3)) + ' stone.'


def para(*sentences, extra=''):
    return {'text': ' '.join(sentences) + extra, 'frame': list(sentences)}


def section(doc='d1', paras=None, heading='Old harbour walls'):
    """Invented, 300 words in three paragraphs of four sentences, unless ``paras`` is given."""
    paras = paras or [para(*(sent(f'{a}{b}') for b in 'wxyz')) for a in 'abc']
    return {'key': (doc, doc + '#1'), 'heading': heading, 'paragraphs': paras}


def same(sec, move='orient'):
    return [(move, move)] * sum(len(p['frame']) for p in sec['paragraphs'])


def three():
    return [section(f'd{i}') for i in range(3)]


class SectionRuleTest(unittest.TestCase):
    def failed(self, sec, reports=()):
        return rm.first_failure(sec, set(reports))

    def test_a_good_section_passes(self):
        self.assertIsNone(self.failed(section()))

    def test_a_word_bounds_count_every_paragraph_not_the_heading(self):
        for n, want in ((249, 'a'), (250, None), (600, None), (601, 'a')):
            base = para(sent('a', 100))
            rest = {'text': ' '.join(['loose'] * (n - 100)), 'frame': []}
            self.assertEqual(self.failed(section(paras=[base, rest], heading='many words ' * 50)), want, n)

    def test_b_every_sentence_in_its_own_paragraph_in_order(self):
        a, b = sent('a', 150), sent('b', 150)
        self.assertIsNone(self.failed(section(paras=[para(a, b)])))
        self.assertEqual(self.failed(section(paras=[{'text': f'{a} {b}', 'frame': [b, a]}])), 'b')
        self.assertEqual(self.failed(section(paras=[{'text': a, 'frame': [b]}, {'text': b, 'frame': []}])), 'b')
        # One occurrence cannot serve two sentences: the search starts where the last match ended.
        self.assertEqual(self.failed(section(paras=[{'text': f'{a} {b}', 'frame': [a, a]}])), 'b')
        # Both sides go through show.
        spaced = {'text': a.replace(' plain', '  plain') + ' ' + b, 'frame': [a, b.replace(' ', '\n', 1)]}
        self.assertIsNone(self.failed(section(paras=[spaced])))

    def test_c_paragraphs_with_a_sentence_pass_the_filter_without_the_40_words(self):
        good = para(sent('a', 130), sent('b', 130))
        self.assertIsNone(self.failed(section(paras=[good, para(sent('short', 8))])))
        for bad in ('lower start of it.', 'No end here', '1. A listed line.', 'See www.example.org for it.',
                    'In 1990 1991 1992 came.'):
            self.assertEqual(self.failed(section(paras=[good, para(bad)])), 'c', bad)
            # Without a frame sentence the paragraph is not judged, nor does it spoil the next one.
            context = {'text': bad, 'frame': []}
            self.assertIsNone(self.failed(section(paras=[context, good])), bad)

    def test_c_default_minimum_is_unchanged(self):
        self.assertFalse(rp._eligible_text(sent('a', 39)))
        self.assertTrue(rp._eligible_text(sent('a', 40)))
        self.assertTrue(rp._eligible_text(sent('a', 8), min_words=0))

    def test_d_report_of_op01(self):
        self.assertEqual(self.failed(section('d9'), ['d9']), 'd')

    def test_counts_by_first_failure_in_drawn_order(self):
        short = section('s', [para('lower and short')])  # fails (a) and (c): counted under (a)
        unfit = section('u', [para(sent('a', 130), sent('b', 130)), para('lower start.')])
        lost = section('l', [{'text': sent('a', 260), 'frame': ['Not there.']}])
        drawn = [short, section('x'), section('1'), unfit, section('2'), lost, short, section('3'), short,
                 section('4')]
        got = rm.choose_sections(drawn, {'x'})
        self.assertEqual(got['chosen'], [2, 4, 7])
        self.assertEqual(got['passed_over'], {'a': 2, 'b': 1, 'c': 1, 'd': 1})
        self.assertEqual((got['drawn'], got['meeting']), (10, 4))

    def test_fewer_than_three_refuses(self):
        with self.assertRaisesRegex(Refusal, '2 of 3'):
            rm.choose_sections([section('1'), section('2'), section('3', [para('Tiny.')])], set())


class MarkTest(unittest.TestCase):
    def view(self, sections, labels):
        return rm.page_data(sections, labels, MOVES)

    def notes(self, paras, labels):
        secs = three()
        secs[0] = section('d0', paras)
        data = self.view(secs, [labels, same(secs[1]), same(secs[2])])
        blocks = {b['id']: b['text'] for b in data['view']['blocks']}
        out = []
        for a in data['view']['annotations']:
            if a['side'] == 'left' and a['block'].startswith('s1-'):
                raw = blocks[a['block']].encode('utf-16-le')
                out.append((a['title'], raw[a['start'] * 2:a['end'] * 2].decode('utf-16-le')))
        return out, data

    def test_unsettled_and_unmarked_sentences(self):
        sentences = [sent(w) for w in 'abcdefg']
        labels = [('orient', 'orient'), ('report', 'orient'), (None, 'orient'), ('orient', None),
                  ('other', 'other'), (None, None), ('report', 'other')]
        got, data = self.notes([para(*sentences)], labels)
        self.assertEqual(got, [('orient', sentences[0]), ('orient or report', sentences[1])])
        self.assertEqual(data['counts']['unmarked'], {'differ': 0, 'no answer': 3, 'other': 2})
        self.assertEqual((data['counts']['sentences'], data['counts']['marked'], data['counts']['unsettled']),
                         (31, 25, 1))
        self.assertIn('(1 of the 31 sentences). 5 have no note because a model gave no answer or chose "other".',
                      data['view']['subtitle'])

    def test_unsettled_runs_follow_pair_inventory_order_whitespace_and_paragraph(self):
        sentences = list('ABCDEFG')
        paragraphs = [{'text': 'A B C D [4] E F', 'frame': sentences[:-1]}, para('G')]
        # Inventory order deliberately differs from alphabetical order.
        definitions = {'report': 'Results.', 'orient': 'Orientation.', 'support': 'Evidence.'}
        pairs = [('orient', 'report'), ('report', 'orient'), ('orient', 'support'), ('orient', 'report'),
                 ('orient', 'report'), ('report', 'report'), ('report', 'orient')]
        data = rm.page_data([section(paras=paragraphs)], [pairs], definitions)
        notes = [a for a in data['view']['annotations'] if a['side'] == 'left']
        self.assertEqual([(a['id'], a['block'], a['start'], a['end'], a['title']) for a in notes], [
            ('u01', 's1-p1', 0, 3, 'report or orient'), ('u02', 's1-p1', 4, 5, 'orient or support'),
            ('u03', 's1-p1', 6, 7, 'report or orient'), ('u04', 's1-p1', 12, 13, 'report or orient'),
            ('m01', 's1-p1', 14, 15, 'report'), ('u05', 's1-p2', 0, 1, 'report or orient')])
        self.assertEqual(notes[0]['body'], 'The two models differed here: one chose "report", the other "orient". '
                         'Neither is settled.')
        self.assertEqual((data['counts']['marked'], data['counts']['unsettled'], data['counts']['highlights']),
                         (1, 6, 6))

    def test_runs_join_across_whitespace_only(self):
        a, b, c, d = (sent(w) for w in 'abcd')
        o, r = ('orient', 'orient'), ('report', 'report')
        self.assertEqual(self.notes([para(a, b, c)], [o, o, r])[0], [('orient', f'{a} {b}'), ('report', c)])
        self.assertEqual(self.notes([{'text': f'{a} [4] {b}', 'frame': [a, b]}], [o, o])[0],
                         [('orient', a), ('orient', b)])
        self.assertEqual(self.notes([para(a), para(b)], [o, o])[0], [('orient', a), ('orient', b)])
        self.assertEqual(self.notes([para(a, b, c)], [o, ('orient', 'report'), o])[0], [('orient', a), ('orient or report', b), ('orient', c)])

    def test_offsets_are_utf16_units(self):
        a, b = 'The \U0001d465 is so.', sent('b')
        got, data = self.notes([para(a, b)], [('report', 'orient'), ('orient', 'orient')])
        self.assertEqual(got, [('orient or report', a), ('orient', b)])
        note = next(x for x in data['view']['annotations'] if x['id'] == 'm01')
        self.assertEqual(note['start'], len(a) + 2)

    def test_words_the_models_were_not_asked_about_are_stated(self):
        a, b = sent('a'), sent('b')
        _, data = self.notes([{'text': f'Two words {a} [4] - {b}', 'frame': [a, b]},
                              {'text': 'A loose line.', 'frame': []}],
                             same(section(paras=[para(a, b)])))
        self.assertEqual(data['counts']['words_not_asked'], 6)
        self.assertTrue(data['view']['subtitle'].endswith(
            'sentences). Another 6 words have no note because the models were not asked about them. '
            'Each note is explained where it first appears.'))

    def test_whole_text_once_and_in_order(self):
        secs = three()
        secs[1]['paragraphs'].insert(1, {'text': 'A  loose\nline, 5 &', 'frame': []})
        view = self.view(secs, [same(s) for s in secs])['view']
        want = [t for s in secs for t in (s['heading'], *(rp.show(p['text']) for p in s['paragraphs']))]
        self.assertEqual([b['text'] for b in view['blocks']], want)
        self.assertEqual([b['type'] for b in view['blocks']].count('h2'), 3)
        self.assertEqual(len({b['id'] for b in view['blocks']}), len(want))

    def test_wording(self):
        secs = three()
        view = self.view(secs, [same(s, 'report') for s in secs])['view']
        questions = [a for a in view['annotations'] if a['side'] == 'right']
        heads = [b['id'] for b in view['blocks'] if b['type'] == 'h2']
        self.assertEqual([q['block'] for q in questions], heads)
        for q in questions:
            self.assertEqual(q['kind'], 'question')
            self.assertEqual(q['title'], 'Do the notes on the highlighted sentences say what those sentences do in '
                                         'this section?')
            self.assertEqual(q['body'], 'If a note seems wrong or unclear, say which one in the text field.')
            self.assertEqual(q['options'], ['Yes, mostly', 'Partly', 'No, mostly not', 'Cannot tell'])
            self.assertFalse({'start', 'end', 'quote'} & set(q))
        notes = [a for a in view['annotations'] if a['side'] == 'left']
        self.assertEqual({(a['kind'], a['title']) for a in notes}, {('move', 'report')})
        self.assertEqual([a.get('body') for a in notes], [MOVES['report']] + [None] * (len(notes) - 1))
        self.assertEqual(view['subtitle'],
                         'Three sections from three documents; the rest of each is left out, and the text is rough as '
                         'converted. Two language models made the notes and nobody has checked them. Where the two '
                         'models chose different notes, the sentence is marked as unsettled and names both '
                         '(0 of the 36 sentences). Each note is explained where it first appears.')
        self.assertEqual(len({a['id'] for a in view['annotations']}), len(view['annotations']))

    def test_refuses_no_heading_wrong_length_and_unknown_move(self):
        secs = three()
        labels = [same(s) for s in secs]
        for bad_labels in ([labels[0][:-1], *labels[1:]], [same(secs[0], 'sing'), *labels[1:]]):
            with self.assertRaises(Refusal):
                self.view(secs, bad_labels)
        secs[0]['heading'] = None
        with self.assertRaises(Refusal):
            self.view(secs, labels)


class ColourTest(unittest.TestCase):
    """MV-25: one category per move, and nothing else of MV-22's document changed."""
    # The eight of the inventory, in its order; the definitions are invented.
    EIGHT = {name: f'What {name} does.' for name in ('apparatus', 'orient', 'describe', 'explain', 'report', 'support',
                                                     'qualify', 'conclude')}
    # sha256 of the document MV-22's builder made of ``mixed()``, taken at main 7d0fa91 before ``categories`` existed.
    OLD = '45708a6915b890021f064256ba636f0204f90284474b2d10543fb129ae887056'
    # The same of ``repeated()``, taken at main a8bee55 before MV-30 left any explanation out.
    MV29 = '5ea55300673263508a6c5a23fe6062a615d734c81ac038a37863479e78124229'

    def mixed(self):
        """Joined and split runs, every reason for no note, astral text, loose words and a paragraph without notes."""
        a, b, c, d = 'The \U0001d465 is so.', sent('b'), sent('c'), sent('d')
        secs = [section('d0', [para(a, b, c, d), {'text': f'Loose [4] {a} - {b}', 'frame': [a, b]}]), section('d1'),
                section('d2', [para(a, b, c), {'text': 'A loose line.', 'frame': []}])]
        pair = lambda move: (move, move)
        return secs, [[pair('orient'), pair('orient'), ('report', 'orient'), pair('report'), pair('qualify'),
                       pair('qualify')],
                      [pair('describe')] * 5 + [pair('explain')] * 6 + [(None, 'report')],
                      [pair('other'), pair('conclude'), pair('apparatus')]]

    def view(self):
        return rm.page_data(*self.mixed(), self.EIGHT)['view']

    def test_all_moves_are_categories_in_the_inventorys_order(self):
        self.assertEqual(self.view().get('categories'), [
            {'key': 'apparatus', 'label': 'Apparatus'}, {'key': 'orient', 'label': 'Orient'},
            {'key': 'describe', 'label': 'Describe'}, {'key': 'explain', 'label': 'Explain'},
            {'key': 'report', 'label': 'Report'}, {'key': 'support', 'label': 'Support'},
            {'key': 'qualify', 'label': 'Qualify'}, {'key': 'conclude', 'label': 'Conclude'},
            {'key': 'unsettled', 'label': 'Unsettled', 'color': '#BBBBBB'}])

    def test_each_note_has_its_move_as_category_and_a_question_none(self):
        notes = self.view()['annotations']
        self.assertEqual({a['side'] for a in notes}, {'left', 'right'})
        for a in notes:
            if a['id'].startswith('u'):
                self.assertEqual((a['side'], a['kind'], a['category']), ('left', 'move', 'unsettled'))
            elif a['side'] == 'left':
                self.assertEqual(a.get('category'), a['title'])
            else:
                self.assertNotIn('category', a)

    def with_bodies(self, view):
        """The document with the explanations MV-30 leaves out put back, each key where MV-29 had it."""
        for i, a in enumerate(view['annotations']):
            if a['side'] == 'left' and 'body' not in a:
                one, _, other = a['title'].partition(' or ')
                body = (f'The two models differed here: one chose "{one}", the other "{other}". Neither is settled.'
                        if other else self.EIGHT[one])
                category = a.pop('category')
                view['annotations'][i] = {**a, 'body': body, 'category': category}
        return view

    def repeated(self):
        """``mixed()`` with unsettled notes of three pairs and settled moves that return in a later section."""
        secs, labels = self.mixed()
        labels[1][2] = ('explain', 'describe')
        labels[2] = [('report', 'orient'), ('orient', 'orient'), ('qualify', 'conclude')]
        return rm.page_data(secs, labels, self.EIGHT)['view']

    def test_only_the_first_note_of_a_category_is_explained(self):
        notes = [a for a in self.repeated()['annotations'] if a['side'] == 'left']
        self.assertEqual([(a['id'], a['category'], 'body' in a) for a in notes], [
            ('m01', 'orient', True), ('u01', 'unsettled', True), ('m02', 'report', True), ('m03', 'qualify', True),
            ('m04', 'qualify', False), ('m05', 'describe', True), ('u02', 'unsettled', False),
            ('m06', 'describe', False), ('m07', 'describe', False), ('m08', 'explain', True),
            ('m09', 'explain', False), ('u03', 'unsettled', False), ('m10', 'orient', False),
            ('u04', 'unsettled', False)])
        self.assertEqual(notes[0]['body'], self.EIGHT['orient'])
        self.assertEqual(notes[1]['body'], 'The two models differed here: one chose "orient", the other "report". '
                                           'Neither is settled.')

    def test_with_bodies_back_and_the_last_sentence_removed_it_is_the_mv29_document(self):
        view = self.with_bodies(self.repeated())
        last = ' Each note is explained where it first appears.'
        self.assertTrue(view['subtitle'].endswith(
            ' 1 have no note because a model gave no answer or chose "other". Another 5 words have no note because '
            'the models were not asked about them.' + last))
        view['subtitle'] = view['subtitle'].removesuffix(last)
        self.assertEqual(hashlib.sha256(json.dumps(view, ensure_ascii=False).encode()).hexdigest(), self.MV29)

    def test_only_unsettled_notes_category_and_subtitle_differ_from_mv25(self):
        view = self.with_bodies(self.view())
        view['annotations'] = [a for a in view['annotations'] if a.get('category') != 'unsettled']
        self.assertEqual(view['categories'].pop()['key'], 'unsettled')
        del view['subtitle']
        # The same invented document without its subtitle, built at cec1743 before MV-29.
        self.assertEqual(hashlib.sha256(json.dumps(view, ensure_ascii=False).encode()).hexdigest(),
                         '88489320bbd48197e3682ba8302860652438f0cddfaa399261ea80dc7295b4e3')

    def test_less_the_new_fields_and_subtitle_it_is_the_mv22_document(self):
        view = self.with_bodies(self.view())
        view['annotations'] = [a for a in view['annotations'] if a.get('category') != 'unsettled']
        view['subtitle'] = ('Three sections from three documents; the rest of each is left out, and the text is '
                            'rough as converted. Two language models made the notes and nobody has checked them. '
                            '3 of the 21 sentences they were asked about have no note because the models differed, '
                            'gave no answer or chose "other". Another 5 words have no note because the models '
                            'were not asked about them.')
        view.pop('categories', None)
        for a in view['annotations']:
            a.pop('category', None)
        self.assertEqual(hashlib.sha256(json.dumps(view, ensure_ascii=False).encode()).hexdigest(), self.OLD)


class LabelTest(unittest.TestCase):
    def setUp(self):
        job = lambda k, a, b: SimpleNamespace(section=k, chunk=(a, b))
        self.keys = [('d1', 'x'), ('d2', 'y')]
        self.plan = SimpleNamespace(
            jobs={'L': [job(self.keys[0], 0, 2), job(self.keys[0], 2, 3), job(self.keys[1], 0, 1)],
                  'D': [job(self.keys[0], 0, 3), job(self.keys[1], 0, 1)]},
            rows=[{'section': k, 'pos': p} for k, n in zip(self.keys, (3, 1)) for p in range(n)])
        out = lambda arm, i, labels: {'event': 'outcome', 'arm': arm, 'job': i, 'labels': labels}
        self.events = [{'event': 'sent', 'arm': 'L', 'job': 0}, out('L', 0, ['orient', 'report']),
                       out('L', 1, ['other']), out('L', 2, [None]), out('D', 0, ['orient', 'orient', 'other']),
                       out('D', 1, ['report']), out('M', 0, ['orient'])]

    def test_pairs_by_section_and_position(self):
        got = rm.label_pairs(self.plan, self.events)
        self.assertEqual(got[self.keys[0]], [('orient', 'orient'), ('report', 'orient'), ('other', 'other')])
        self.assertEqual(got[self.keys[1]], [(None, 'report')])
        self.assertEqual(rm.agreement(got), (3, 2))

    def test_missing_doubled_or_short_outcome_refuses(self):
        for events in (self.events[:-2], self.events + [self.events[1]],
                       [dict(e, labels=e['labels'][:1]) if 'labels' in e else e for e in self.events]):
            with self.assertRaises(Refusal):
                rm.label_pairs(self.plan, events)


class BuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.out, self.root, template = base / 'out', base / 'root', base / 'index.html'
        template.write_bytes(b'<!doctype html><script type="application/json" id="review-data">\n{}\n</script>')
        self.sections = three()
        self.sections[0]['heading'] = 'Walls </script><img src=x> & more'
        self.loaded = {'sections': self.sections, 'plan': None, 'digest': 'f' * 64, 'inventory': MOVES}
        self.pairs = {s['key']: same(s, 'report') for s in self.sections}
        for index in range(14):
            self.pairs[self.sections[index // 12]['key']][index % 12] = ('report', 'orient')
        self.labels = mock.Mock(return_value=self.pairs)
        for target, name, value in ((rp, 'TEMPLATE', template), (rp, 'code_commit', lambda: CLEAN),
                                    (rm, 'load_sections', lambda: self.loaded), (rm, 'load_labels', self.labels),
                                    (rm, 'op01_reports', lambda: (set(), {})),
                                    (rm, 'TEMPLATE_SHA', hashlib.sha256(template.read_bytes()).hexdigest())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def built(self):
        rm.freeze(self.out)
        got = rm.build(self.out, self.root)
        html = (self.root / 'pages/moves-r313.html').read_text()
        blob = html.split('id="review-data">')[1].split('</script>')[0]
        return got, blob, json.loads(blob)

    def save(self, doc, answers, **over):
        path = self.root / 'answers.json'
        path.write_text(json.dumps({rm.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'],
                                              'answers': answers, **over}}))
        return path

    def test_freeze_chooses_without_labels_and_once(self):
        self.labels.side_effect = AssertionError('labels loaded')
        rm.freeze(self.out)
        frozen = json.loads((self.out / 'freeze.json').read_text())
        self.assertEqual([s['drawn'] for s in frozen['sections']], [0, 1, 2])
        self.assertEqual(frozen['wording']['subtitle'],
                         'Three sections from three documents; the rest of each is left out, and the text is rough as '
                         'converted. Two language models made the notes and nobody has checked them. Where the two '
                         'models chose different notes, the sentence is marked as unsettled and names both '
                         '({split} of the {sentences} sentences). {unmarked} have no note because a model gave no '
                         'answer or chose "other". Another {words} words have no note because the models were not '
                         'asked about them. Each note is explained where it first appears.')
        with self.assertRaises(Refusal):
            rm.freeze(self.out)

    def test_freeze_with_too_few_writes_nothing(self):
        self.sections.pop()
        with self.assertRaises(Refusal):
            rm.freeze(self.out)
        self.assertFalse((self.out / 'freeze.json').exists())

    def test_build_needs_the_freeze_and_the_same_choice_before_labels(self):
        with self.assertRaises(Refusal):
            rm.build(self.out, self.root)
        rm.freeze(self.out)
        self.sections.insert(0, section('new'))
        with self.assertRaisesRegex(Refusal, 'differ'):
            rm.build(self.out, self.root)
        self.labels.assert_not_called()

    def test_build_refuses_another_template_before_labels_and_writes_nothing(self):
        rm.freeze(self.out)
        rp.TEMPLATE.write_bytes(rp.TEMPLATE.read_bytes() + b'\n')
        with self.assertRaisesRegex(Refusal, 'template'):
            rm.build(self.out, self.root)
        self.labels.assert_not_called()
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])
        self.assertFalse((self.root / 'pages').exists())

    def test_the_template_is_the_rows(self):
        self.assertEqual(TEMPLATE_SHA, 'e15c64a161c6d3d623393fa2db67d345b4680faec23ed6bbc04022f3db7467d7')

    def test_build_counts_and_hostile_text_stays_text(self):
        got, blob, doc = self.built()
        self.assertNotIn('<', blob)
        self.assertEqual(doc['blocks'][0]['text'], self.sections[0]['heading'])
        self.assertEqual([a['body'] for a in doc['annotations'] if a.get('category') == 'report' and 'body' in a],
                         [MOVES['report']])
        self.assertEqual((got['sentences'], got['marked'], got['highlights'], got['questions']), (36, 22, 10, 3))
        self.assertEqual(got['passed_over'], {'a': 0, 'b': 0, 'c': 0, 'd': 0})
        with self.assertRaisesRegex(Refusal, 'exists'):
            rm.build(self.out, self.root)

    def test_build_requires_fourteen_unsettled_sentences_and_no_unmarked(self):
        rm.freeze(self.out)
        pairs = self.pairs[self.sections[1]['key']]
        for position, pair in [(1, ('report', 'report')), (2, ('orient', 'report')), (2, ('report', None))]:
            with self.subTest(position=position, pair=pair):
                original = pairs[position]
                pairs[position] = pair
                with self.assertRaisesRegex(Refusal, 'unsettled|unmarked'):
                    rm.build(self.out, self.root)
                pairs[position] = original
                self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])
                self.assertFalse((self.root / 'pages').exists())

    def test_build_refuses_if_a_labelled_sentence_loses_its_highlight(self):
        rm.freeze(self.out)
        runs = rm._runs

        def omit_agreed(text, spans, moves):
            return [run for run in runs(text, spans, moves) if run[2] != 'report']

        with mock.patch.object(rm, '_runs', omit_agreed), self.assertRaisesRegex(Refusal, 'coverage'):
            rm.build(self.out, self.root)
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])

    def test_build_refuses_a_dirty_checkout(self):
        rm.freeze(self.out)
        with mock.patch.object(rp, 'code_commit', lambda: dict(CLEAN, dirty=True)), self.assertRaises(Refusal):
            rm.build(self.out, self.root)

    def test_summary_gives_choices_and_text_as_given(self):
        _, _, doc = self.built()
        path = self.save(doc, {'q1': {'choice': 'Partly', 'note': ' as  typed\n'},
                               'q3': {'choice': None, 'note': ''}})
        self.assertEqual(rm.summary(self.out, path), {'basis': 'one reader, three sections', 'answers': [
            {'section': 1, 'choice': 'Partly', 'text': ' as  typed\n'}, {'section': 2, 'choice': None, 'text': ''},
            {'section': 3, 'choice': None, 'text': ''}]})

    def test_summary_before_any_answer(self):
        self.built()
        got = rm.summary(self.out, self.root / 'answers.json')
        self.assertEqual([a['choice'] for a in got['answers']], [None] * 3)

    def test_summary_refuses_other_builds_and_unknown_items(self):
        _, _, doc = self.built()
        ok = {'q1': {'choice': 'Partly', 'note': ''}}
        for answers, over in ((ok, {'doc_id': rm.PAGE + ':' + 'd' * 64}), (ok, {'doc_id': None}),
                              (ok, {'schema': 'other/1'}), ({'q4': ok['q1']}, {}), ({'m01': ok['q1']}, {}),
                              ({'q1': {'choice': 'Maybe'}}, {}), ({'q1': {'choice': None, 'note': 5}}, {}),
                              ({'q1': 'Partly'}, {})):
            with self.subTest(answers=answers, over=over), self.assertRaises(Refusal):
                rm.summary(self.out, self.save(doc, answers, **over))


if __name__ == '__main__':
    unittest.main()
