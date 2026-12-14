"""The blind page of MV-33 step 1 on invented text: the section rule, the page without any model's answer, build and
summary. No corpus, no label file."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from service import review_moves as rm, review_moves_gold as rg, review_placement as rp
from service.review_calibration import Refusal

TEMPLATE_SHA = getattr(rg, 'TEMPLATE_SHA', None)  # before a test puts its own in place
CLEAN = {'commit': 'c' * 40, 'dirty': False}
ALLOWED = {'id', 'side', 'kind', 'block', 'start', 'end', 'title', 'body', 'options', 'status'}
# The eight names of the inventory, in its order (not the alphabet's); the definitions are invented.
EIGHT = {name: f'What  {name} </script> does.' for name in ('apparatus', 'orient', 'describe', 'explain', 'report',
                                                            'support', 'qualify', 'conclude')}


def sent(word, n=12):
    return f'The {word} ' + ' '.join(['plain'] * (n - 3)) + ' stone.'


def para(*sentences):
    return {'text': ' '.join(sentences), 'frame': list(sentences)}


def section(doc, n=20, heading='Old harbour walls'):
    """``n`` invented sentences, five to a paragraph."""
    words = [sent(f'w{i}') for i in range(n)]
    return {'key': (doc, doc + '#1'), 'heading': heading,
            'paragraphs': [para(*words[i:i + 5]) for i in range(0, n, 5)]}


SIZES = (15, 35, 15, 25, 14, 32, 16, 18)  # the row's shape: eight sections, 170 sentences; seven reach 152


def drawn():
    """40 sections: three shown before, three failing (b), 26 failing (c), eight that pass, the last after the rest."""
    lost = [dict(section(f'b{i}'), paragraphs=[{'text': sent('a'), 'frame': ['Not there.']}]) for i in range(3)]
    unfit = [dict(section(f'c{i}'), paragraphs=[para('lower start of it.')]) for i in range(26)]
    good = [section(f'g{i}', n) for i, n in enumerate(SIZES)]
    shown = [section(f's{i}') for i in range(3)]
    return [*shown, *lost, *unfit[:20], *good[:6], *unfit[20:24], good[6], *unfit[24:], good[7]]


SHOWN = {(f's{i}', f's{i}#1') for i in range(3)}


class SectionRuleTest(unittest.TestCase):
    def test_first_condition_failed(self):
        a, b = sent('a'), sent('b')
        fails = lambda sec, shown=(), reports=(): rg.first_failure(sec, set(shown), set(reports))
        good = section('d')
        self.assertIsNone(fails(good))
        self.assertEqual(fails(good, shown=[good['key']], reports=['d']), 'shown')
        self.assertEqual(fails(dict(good, paragraphs=[{'text': f'{a} {b}', 'frame': [b, a]}])), 'b')
        self.assertEqual(fails(dict(good, paragraphs=[para('no capital here.')])), 'c')
        self.assertEqual(fails(good, reports=['d']), 'd')

    def test_any_length_and_otherwise_mv22s_conditions(self):
        short = dict(section('d'), paragraphs=[para('A short one.')])
        self.assertEqual(rm.first_failure(short, set()), 'a')
        self.assertIsNone(rg.first_failure(short, set(), set()))
        self.assertIsNone(rg.first_failure(section('d', 80), set(), set()))
        for paras in ([para(sent('a', 300))], [{'text': sent('a', 300), 'frame': ['Gone.']}],
                      [para('1. A listed ' + 'line ' * 300 + 'ends.')],
                      [{'text': 'loose, unfit', 'frame': []}, para(sent('a', 300))]):
            for reports in (set(), {'d'}):
                sec = dict(section('d'), paragraphs=paras)
                self.assertEqual(rg.first_failure(sec, set(), reports), rm.first_failure(sec, reports))

    def test_whole_sections_in_drawn_order_until_150(self):
        got = rg.choose_sections(drawn(), SHOWN, set())
        self.assertEqual(got['chosen'], [26, 27, 28, 29, 30, 31, 36])
        self.assertEqual(got['sentences'], 152)
        self.assertEqual((got['drawn'], got['meeting'], got['meeting_documents'], got['meeting_sentences']),
                         (40, 8, 8, 170))
        self.assertEqual(got['failed'], {'shown': 3, 'b': 3, 'c': 26, 'd': 0})
        self.assertEqual(got['passed_over'], {'shown': 3, 'b': 3, 'c': 24, 'd': 0})
        rg.check_counts(got)

    def test_stops_at_exactly_150(self):
        got = rg.choose_sections([section('a', 100), section('b', 50), section('c', 10)], set(), set())
        self.assertEqual((got['chosen'], got['sentences']), ([0, 1], 150))

    def test_under_100_sentences_refuses_and_100_do_not(self):
        with self.assertRaisesRegex(Refusal, '99'):
            rg.choose_sections([section('a', 60), section('b', 39)], set(), set())
        self.assertEqual(rg.choose_sections([section('a', 60), section('b', 40)], set(), set())['sentences'], 100)

    def test_other_counts_stop(self):
        got = rg.choose_sections(drawn(), SHOWN, set())
        for name in ('drawn', 'meeting', 'meeting_documents', 'meeting_sentences', 'sentences'):
            with self.subTest(name), self.assertRaises(Refusal):
                rg.check_counts(dict(got, **{name: got[name] + 1}))
        with self.assertRaises(Refusal):
            rg.check_counts(dict(got, chosen=got['chosen'][:-1]))


class PageTest(unittest.TestCase):
    def setUp(self):
        self.sections = [section('d1', 7, 'Walls  </script><b>x</b>'), section('d2', 6)]
        self.sections[0]['paragraphs'].insert(1, {'text': 'A  loose\nline, 5 &', 'frame': []})
        astral = 'The \U0001d465 is so.'
        self.sections[1]['paragraphs'][0] = {'text': f'[4]  {astral} - {sent("z")}', 'frame': [astral, sent('z')]}
        self.view = rg.page_data(self.sections, EIGHT)

    def test_the_page_function_takes_no_label(self):
        self.assertEqual(list(inspect.signature(rg.page_data).parameters), ['sections', 'definitions'])

    def test_no_field_a_model_answer_could_stand_in(self):
        self.assertEqual(set(self.view), {'schema', 'title', 'subtitle', 'meta', 'option_hints', 'blocks',
                                          'annotations'})
        for a in self.view['annotations']:
            self.assertLessEqual(set(a), ALLOWED)
            self.assertEqual((a['side'], a['kind']), ('right', 'question'))
        for b in self.view['blocks']:
            self.assertEqual(set(b), {'id', 'type', 'text'})

    def test_all_items_are_alike_but_for_place_and_number(self):
        rest = [{k: v for k, v in a.items() if k not in ('id', 'block', 'start', 'end', 'title')}
                for a in self.view['annotations']]
        self.assertTrue(all(r == rest[0] for r in rest))

    def test_a_smuggled_key_or_category_refuses(self):
        rg.check_blind(self.view)
        item = self.view['annotations'][0]
        for bad in (dict(self.view, categories=[]),
                    dict(self.view, option_hints={'report': 'a model said so'}), dict(self.view, labels=[]),
                    dict(self.view, annotations=[dict(item, category='report')]),
                    dict(self.view, annotations=[dict(item, fields={'L': 'report'})]),
                    dict(self.view, annotations=[dict(item, side='left')])):
            with self.assertRaises(Refusal):
                rg.check_blind(bad)

    def test_the_wording(self):
        items = self.view['annotations']
        self.assertEqual([a['title'] for a in items], [f'Sentence {k} of 10' for k in range(1, 11)])
        for a in items:
            self.assertEqual(a['body'], 'What does this sentence do here?')
            self.assertEqual(a['options'], ['apparatus', 'orient', 'describe', 'explain', 'report', 'support',
                                            'qualify', 'conclude', 'none of these'])
        self.assertEqual(self.view['subtitle'],
                         'Sections from different documents; the rest of each is left out, and the text is rough as '
                         'converted. No model\'s answer is shown; the models\' answers will be compared with yours '
                         'afterwards.')
        self.assertEqual(list(self.view['meta'].values()),
                         ['the eight moves are defined after the last section',
                          'about 150 sentences take about 45 to 60 minutes and can be done in two sittings'])

    def test_every_option_has_one_short_hint_and_no_bubble_holds_it(self):
        hints = self.view['option_hints']
        for a in self.view['annotations']:
            self.assertEqual(a['options'], list(hints))
            self.assertFalse([h for h in hints.values() if h in a['body']])
        self.assertTrue(all(0 < len(h) <= 100 and '\n' not in h for h in hints.values()))

    def test_every_frame_sentence_is_one_highlight_in_reading_order(self):
        blocks = {b['id']: b['text'].encode('utf-16-le') for b in self.view['blocks']}
        got = [blocks[a['block']][2 * a['start']:2 * a['end']].decode('utf-16-le') for a in self.view['annotations']]
        self.assertEqual(got, [rp.show(t) for s in self.sections for p in s['paragraphs'] for t in p['frame']])
        ids = [a['id'] for a in self.view['annotations']]
        self.assertEqual(len(set(ids)), len(ids))

    def test_whole_text_in_order_then_the_definitions(self):
        blocks = self.view['blocks']
        text = [(t, rp.show(x)) for s in self.sections
                for t, x in [('h2', s['heading']), *(('p', p['text']) for p in s['paragraphs'])]]
        self.assertEqual([(b['type'], b['text']) for b in blocks],
                         [*text, ('h2', 'The eight moves'), *(('p', f'{m}: {d}') for m, d in EIGHT.items())])
        self.assertEqual(len({b['id'] for b in blocks}), len(blocks))

    def test_refuses_no_heading_a_lost_sentence_and_another_inventory(self):
        no_heading = [dict(self.sections[0], heading=None)]
        lost = [dict(self.sections[0], paragraphs=[{'text': 'A.', 'frame': ['B.']}])]
        for sections, moves in ((no_heading, EIGHT), (lost, EIGHT), (self.sections, dict(list(EIGHT.items())[:7]))):
            with self.assertRaises(Refusal):
                rg.page_data(sections, moves)

    def test_a_title_replaces_the_heading_and_the_heading_stays_as_a_line(self):
        titled = rg.page_data([dict(self.sections[0], title='STAGE  9'), self.sections[1]], EIGHT)
        self.assertEqual(titled['annotations'], self.view['annotations'])
        old = self.view['blocks']
        self.assertEqual(titled['blocks'], [{'id': 's1-heading', 'type': 'h2', 'text': 'STAGE 9'},
                                            {'id': 's1-cut', 'type': 'p', 'text': old[0]['text']}, *old[1:]])


class BlindCodeTest(unittest.TestCase):
    def test_the_module_names_no_label_source(self):
        tree = ast.parse(Path(rg.__file__).read_text(encoding='utf-8'))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        self.assertFalse(names & {'load_labels', 'label_pairs', 'agreement', '_events', '_confirmed', '_stage_setup',
                                  'check_pinned', 'REQUESTS_SHA'})
        taken = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == 'service.review_moves'
                 for a in n.names}
        self.assertEqual(taken, {'op01_reports', 'section_words', 'sentence_spans'})  # the template pin is its own
        self.assertNotIn('review_moves', names)
        prose = {id(n.body[0].value) for n in ast.walk(tree)
                 if isinstance(n, (ast.Module, ast.FunctionDef)) and ast.get_docstring(n, False)}
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                   and id(n) not in prose]
        for word in ('requests.jsonl', 'results', 'labels', 'journal', 'mv09', 'mv31', 'mv32'):
            self.assertFalse([s for s in strings if word in s], word)

    def test_no_function_takes_a_label_argument(self):
        for name, function in inspect.getmembers(rg, inspect.isfunction):
            if function.__module__ == rg.__name__:
                self.assertFalse([p for p in inspect.signature(function).parameters if 'label' in p], name)


class LoadTest(unittest.TestCase):
    """The loader reads MV-20's freeze, if it is the confirmed one, and only the pinned text inputs."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.freeze = self.base / 'freeze.json'
        self.freeze.write_text(json.dumps({'main': [['d2', 'y'], ['d1', 'x']]}))
        (self.base / 'inventory.json').write_text(json.dumps(
            {'moves': [{'name': m, 'definition': d} for m, d in EIGHT.items()]}))
        self.sha = hashlib.sha256(self.freeze.read_bytes()).hexdigest()
        self.checked = []
        row = lambda d, s, i: {'doc_id': d, 'section_key': s, 'sentence_id': i, 'paragraph': 0,
                               'paragraph_size_frame': 1, 'source_section_index': 0}
        rows = [row('d1', 'x', 'a'), row('d1', 'other', 'b'), row('d2', 'y', 'c')]
        views = lambda root, record, secs, keys: self.assertEqual(set(secs), set(keys)) or {
            k: {'heading': k[1], 'paragraphs': []} for k in keys}

        record = {'inputs': {n: {'path': n, 'sha256': n[0] * 64} for n in rg.INPUTS}}

        def check(record, root, names):
            self.checked += names
            return {n: self.base / f'{n}.json' for n in names}
        for target, name, value in (
                (rg.mt, 'OUT', self.base), (rg.mz, 'check_inputs', check), (rg.mz, 'section_views', views),
                (rg.mz, 'read_membership', lambda path: iter(rows)), (rg.mz, 'load_record', lambda *a: record),
                (rg.preregistration, 'require_confirmed', lambda gate: {'freeze_sha256': self.sha})):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_drawn_order_and_only_the_text_inputs(self):
        got = rg.load_sections()
        self.assertEqual([s['key'] for s in got['sections']], [('d2', 'y'), ('d1', 'x')])
        self.assertEqual(got['inventory'], EIGHT)
        self.assertEqual(sorted(self.checked), ['converted_sources', 'frame.jsonl', 'inventory', 'membership'])

    def test_another_digest_refuses(self):
        self.freeze.write_text(self.freeze.read_text() + ' ')
        with self.assertRaisesRegex(Refusal, 'freeze'):
            rg.load_sections()
        self.assertEqual(self.checked, [])


class BuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.out, self.root, template = base / 'out', base / 'root', base / 'index.html'
        self.outside = (b'<!doctype html><script type="application/json" id="review-data">', b'</script><p>end')
        template.write_bytes(self.outside[0] + b'\n{}\n' + self.outside[1])
        self.loaded = {'sections': drawn(), 'inventory': EIGHT, 'inputs_sha256': {'mv20 freeze': 'f' * 64}}
        self.op01 = {'op01 out': 'a' * 64}
        blocked = mock.Mock(side_effect=AssertionError('labels opened'))
        for target, name, value in ((rp, 'TEMPLATE', template), (rp, 'code_commit', lambda: CLEAN),
                                    (rg, 'load_sections', lambda: self.loaded),
                                    (rg, 'shown_sections', lambda: (SHOWN, {'mv22 freeze': 'b' * 64})),
                                    (rg, 'op01_reports', lambda: (set(), self.op01)),
                                    (rg, 'TEMPLATE_SHA', hashlib.sha256(template.read_bytes()).hexdigest()),
                                    (rm, 'load_labels', blocked), (rm, 'label_pairs', blocked),
                                    (rm.mt, '_events', blocked)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def built(self):
        rg.freeze(self.out)
        got = rg.build(self.out, self.root)
        html = (self.root / 'pages/moves-gold-r313.html').read_bytes()
        self.assertTrue(html.startswith(self.outside[0]) and html.endswith(self.outside[1]))
        return got, json.loads(html[len(self.outside[0]):-len(self.outside[1])])

    def save(self, doc, answers, **over):
        path = self.root / 'answers.json'
        path.write_text(json.dumps({rg.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'],
                                              'answers': answers, **over}}))
        return path

    def test_titles_change_the_headings_only(self):
        _, plain = self.built()
        (self.out / 'titles.json').write_text(json.dumps({'2': 'STAGE 9'}))
        self.root = self.root.with_name('root2')
        rg.build(self.out, self.root)
        html = (self.root / 'pages/moves-gold-r313.html').read_bytes()
        doc = json.loads(html[len(self.outside[0]):-len(self.outside[1])])
        self.assertEqual(doc['annotations'], plain['annotations'])
        changed = [b for b in doc['blocks'] if b not in plain['blocks']]
        self.assertEqual([(b['id'], b['text']) for b in changed],
                         [('s2-heading', 'STAGE 9'), ('s2-cut', 'Old harbour walls')])
        self.assertNotEqual(doc['page_sha256'], plain['page_sha256'])

    def test_titles_for_no_section_or_no_text_refuse(self):
        rg.freeze(self.out)
        for titles in ({'8': 'x'}, {'0': 'x'}, {'1': ' '}, {'1': 3}, ['x']):
            (self.out / 'titles.json').write_text(json.dumps(titles))
            with self.assertRaisesRegex(Refusal, 'titles'):
                rg.build(self.out, self.root)
        self.assertFalse((self.root / 'pages').exists())

    def test_freeze_writes_the_sections_once(self):
        rg.freeze(self.out)
        frozen = json.loads((self.out / 'freeze.json').read_text())
        self.assertEqual([s['sentences'] for s in frozen['sections']], list(SIZES[:7]))
        self.assertEqual(frozen['passed_over'], {'shown': 3, 'b': 3, 'c': 24, 'd': 0})
        self.assertEqual((frozen['sentences'], frozen['code']), (152, CLEAN))
        with self.assertRaises(Refusal):
            rg.freeze(self.out)

    def test_freeze_with_other_counts_or_a_dirty_checkout_writes_nothing(self):
        with mock.patch.object(rp, 'code_commit', lambda: dict(CLEAN, dirty=True)), self.assertRaises(Refusal):
            rg.freeze(self.out)
        self.loaded['sections'].append(section('extra'))
        with self.assertRaises(Refusal):
            rg.freeze(self.out)
        self.assertFalse((self.out / 'freeze.json').exists())

    def test_build_refuses_without_or_with_another_freeze(self):
        with self.assertRaises(Refusal):
            rg.build(self.out, self.root)
        rg.freeze(self.out)
        changes = (lambda: self.loaded['inputs_sha256'].update({'mv20 freeze': 'e' * 64}),
                   lambda: self.op01.update({'op01 out': 'e' * 64}),
                   lambda: self.loaded['sections'][26]['paragraphs'].insert(1, {'text': 'New.', 'frame': []}))
        for change in changes:
            kept = json.dumps([self.loaded['inputs_sha256'], self.op01])
            change()
            with self.assertRaisesRegex(Refusal, 'differ'):
                rg.build(self.out, self.root)
            inputs, op01 = json.loads(kept)
            self.loaded['inputs_sha256'].update(inputs)
            self.op01.update(op01)
        self.assertFalse((self.root / 'pages').exists())

    def test_build_refuses_another_template_and_a_dirty_checkout(self):
        rg.freeze(self.out)
        with mock.patch.object(rp, 'code_commit', lambda: dict(CLEAN, dirty=True)), self.assertRaises(Refusal):
            rg.build(self.out, self.root)
        rp.TEMPLATE.write_bytes(rp.TEMPLATE.read_bytes() + b'\n')
        with self.assertRaisesRegex(Refusal, 'template'):
            rg.build(self.out, self.root)
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])

    def test_the_template_pin_is_the_modules_own_and_mv22s_stays(self):
        self.assertEqual(TEMPLATE_SHA, '4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6')
        self.assertEqual(rm.TEMPLATE_SHA, 'e15c64a161c6d3d623393fa2db67d345b4680faec23ed6bbc04022f3db7467d7')

    def test_a_template_mv22_accepts_is_refused_here(self):
        rg.freeze(self.out)
        rp.TEMPLATE.write_bytes(rp.TEMPLATE.read_bytes() + b'\n')
        with mock.patch.object(rm, 'TEMPLATE_SHA', hashlib.sha256(rp.TEMPLATE.read_bytes()).hexdigest()), \
                self.assertRaisesRegex(Refusal, 'template'):
            rg.build(self.out, self.root)
        self.assertFalse((self.root / 'pages').exists())

    def test_build_registers_the_blind_page_and_keeps_the_key_private(self):
        got, doc = self.built()
        self.assertEqual((got['sentences'], got['sections'], len(doc['annotations'])), (152, 7, 152))
        self.assertNotIn('categories', doc)
        self.assertEqual(json.loads((self.root / 'pages.json').read_text()), {rg.PAGE: rg.TITLE})
        key = json.loads(next(self.out.glob('key-*.json')).read_text())
        self.assertEqual(list(key['items']), [a['id'] for a in doc['annotations']])
        # Each item leads back to the drawn section and the sentence's place in it.
        texts = {i: [t for p in s['paragraphs'] for t in p['frame']] for i, s in enumerate(self.loaded['sections'])}
        blocks = {b['id']: b['text'] for b in doc['blocks']}
        for a in doc['annotations']:
            index, pos = key['items'][a['id']]
            self.assertEqual(blocks[a['block']][a['start']:a['end']], texts[index][pos])
        with self.assertRaisesRegex(Refusal, 'exists'):
            rg.build(self.out, self.root)

    def test_summary_counts_none_of_these_as_answered(self):
        _, doc = self.built()
        ids = [a['id'] for a in doc['annotations']]
        path = self.save(doc, {ids[0]: {'choice': 'none of these', 'note': ''}, ids[1]: {'choice': 'orient'},
                               ids[2]: {'choice': None, 'note': 'unsure'}, ids[15]: {'choice': 'report'}})
        got = rg.summary(self.out, path)
        self.assertEqual((got['answered'], got['sentences'], got['complete'], got['notes']), (3, 152, False, 1))
        self.assertEqual([s['answered'] for s in got['sections']], [2, 1, 0, 0, 0, 0, 0])
        self.assertEqual([s['sentences'] for s in got['sections']], list(SIZES[:7]))
        got = rg.summary(self.out, self.save(doc, {i: {'choice': 'none of these'} for i in ids}))
        self.assertEqual((got['answered'], got['complete']), (152, True))

    def test_summary_before_any_answer(self):
        self.built()
        self.assertEqual(rg.summary(self.out, self.root / 'answers.json')['answered'], 0)

    def test_summary_refuses_another_build_and_unknown_items(self):
        _, doc = self.built()
        first = doc['annotations'][0]['id']
        ok = {first: {'choice': 'orient', 'note': ''}}
        for answers, over in ((ok, {'doc_id': rg.PAGE + ':' + 'd' * 64}), (ok, {'doc_id': None}),
                              ({'x': ok[first]}, {}), ({first: {'choice': 'other'}}, {}),
                              ({first: {'choice': None, 'note': 5}}, {})):
            with self.subTest(answers=answers, over=over), self.assertRaises(Refusal):
                rg.summary(self.out, self.save(doc, answers, **over))


if __name__ == '__main__':
    unittest.main()
