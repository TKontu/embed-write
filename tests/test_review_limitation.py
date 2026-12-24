"""The page of MV-139 on invented text: which sentences qualify, the draw, the page that gives nothing away, the time, the
freeze, the build and the report. No corpus, no real answer, no shared template."""
import contextlib
import hashlib
import http.client
import io
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import random
import tempfile
import threading
import unittest
from unittest import mock

from experiments import d162_limitation_mark as d162
from service import review_limitation as rl, review_placement as rp, review_server
from service.review_calibration import Refusal

CLEAN = {'commit': 'c' * 40, 'dirty': False}
TEMPLATE_SHA = rl.TEMPLATE_SHA  # captured before any test patches rl.TEMPLATE_SHA
OUTSIDE = (b'<!doctype html><script type="application/json" id="review-data">', b'</script><p>end')
WORDS = ('amber basil cedar delta ember fjord grove heath islet jetty knoll larch marsh north ocean plain quarry ridge '
         'slope tarn').split()
FAULT = 'Earlier studies of the {0} ignore the {1} and the {2} of the valley.'


def plain(rng, n=9):
    return 'The ' + ' '.join(rng.choice(WORDS) for _ in range(n)) + '.'


def invented(documents=24, sections=3, paragraphs=3, sentences=4, faults=True):
    """(rows of the sample, the answers of the two readers in the order of the sentences, the manifest)."""
    rng, rows, said, entries = random.Random(5), [], {'gemma': [], 'qwen': []}, []
    for d in range(documents):
        source = 'gutenberg' if d % 4 == 3 else 'arxiv'
        entries.append({'doc_id': f'doc-{d:02d}', 'source': source, 'title': f'Invented work {WORDS[d % 20]} {d}',
                        'url': f'https://x.invalid/{d}', 'license': 'CC BY 4.0'})
        for s in range(sections):
            paras = []
            for p in range(paragraphs):
                frame = [plain(rng) for _ in range(sentences)]
                if faults and p == 0:
                    frame[1] = FAULT.format(*rng.sample(WORDS, 3))
                paras.append({'text': ' '.join(frame), 'frame': frame})
                for k in range(sentences):
                    a, b = [('yes', 'no'), ('yes', 'yes'), ('no', 'no'), ('no', 'yes')][(k + p + s + d) % 4]
                    said['gemma'].append(a)
                    said['qwen'].append(b)
            rows.append({'doc': f'doc-{d:02d}', 'section': f's{s}', 'area': 'invented', 'use': 'main', 'source': source,
                         'heading': f'Part {WORDS[(d + s) % 20]}', 'paragraphs': paras,
                         'stretch': [0, paragraphs * sentences]})
    return rows, said, {'documents': entries}


class PoolTest(unittest.TestCase):
    def one(self, *frame, text=None, stretch=None, answers=None, **entry):
        row = {'doc': 'd', 'section': 's', 'source': 'arxiv', 'heading': 'Part', 'stretch': stretch or [0, len(frame)],
               'paragraphs': [{'text': text or ' '.join(frame), 'frame': list(frame)}]}
        n = row['stretch'][1] - row['stretch'][0]
        said = answers or {'gemma': ['yes'] * n, 'qwen': ['no'] * n}
        manifest = {'documents': [{'doc_id': 'd', 'title': 'T', 'url': 'https://x.invalid/1', 'license': 'CC BY 4.0', **entry}]}
        return rl.pool([row], said, manifest)[0]

    def test_only_whole_sentences_of_8_to_45_words_qualify(self):
        eight, seven = 'The old gate by the river stood open.', 'The old gate by there stood open.'
        long = 'The ' + 'old ' * 43 + 'gate.'
        self.assertEqual([rp.words(t) for t in (eight, seven, long)], [8, 7, 45])
        self.assertEqual(len(self.one(eight)), 1)
        self.assertEqual(len(self.one('“' + eight)), 1)
        self.assertEqual(len(self.one(long)), 1)
        for bad in (seven, long.replace('gate.', 'iron gate.'), eight[0].lower() + eight[1:], '(' + eight, '3' + eight[3:],
                    eight[:-1], 'The old gate by the river stood open, see Fig.'):
            with self.subTest(bad):
                self.assertEqual(self.one(bad), [])

    def test_a_sentence_after_an_abbreviation_does_not_qualify(self):
        cut, rest = 'It is drawn in Fig.', 'Seven gates by the river stood open then.'
        self.assertEqual(len(self.one(rest)), 1)
        self.assertEqual(self.one(cut, rest), [])

    def test_the_paragraph_has_at_most_180_words_and_holds_the_sentence(self):
        s = 'The old gate by the river stood open.'
        more = lambda n: [s, 'It ' + 'fell ' * (n - 10) + 'down.']
        self.assertEqual(rp.words(' '.join(more(180))), 180)
        self.assertEqual([i['sentence'] for i in self.one(*more(180))], [s])
        self.assertEqual(self.one(*more(181)), [])
        self.assertEqual(self.one(s, text='Something else stands here.'), [])

    def test_the_document_has_title_address_and_licence(self):
        s = 'The old gate by the river stood open.'
        for lack in ({'title': ' '}, {'url': ''}, {'url': 'ftp://x'}, {'license': None}):
            with self.subTest(lack):
                self.assertEqual(self.one(s, **lack), [])

    def test_a_section_that_lost_something_in_the_conversion_gives_no_sentence(self):
        good, bad = 'The old gate by the river stood open.', 'The value of , is low in the valley.'
        self.assertEqual(len(self.one(good, 'The new gate by the river stood open.')), 2)
        self.assertEqual(self.one(good, bad), [])

    def test_a_garbled_heading_marks_its_sentences_as_rough(self):
        rows, said, manifest = invented()
        rows[0]['heading'] = 'The _odd_ part'
        got = rl.pool(rows, said, manifest)[0]
        self.assertEqual({i['place'][0] for i in got if i['rough']}, {0})
        self.assertTrue(all(i['rough'] for i in got if i['place'][0] == 0))

    def test_each_answer_belongs_to_its_own_sentence(self):
        rows, said, manifest = invented()
        want = {(n, j): (said['gemma'][n * 12 + j], said['qwen'][n * 12 + j]) for n in range(len(rows)) for j in range(12)}
        for i in rl.pool(rows, said, manifest)[0]:
            self.assertEqual(tuple(i['answers'].values()), want[i['place'][0], i['place'][2]])

    def test_a_section_left_out_shifts_no_answer_and_a_gap_anywhere_in_it_counts(self):
        rows, said, manifest = invented()
        want = {(n, j): (said['gemma'][n * 12 + j], said['qwen'][n * 12 + j]) for n in range(len(rows)) for j in range(12)}
        last = rows[0]['paragraphs'][-1]
        last['frame'][-1] = 'The value of , is low in the valley.'
        last['text'], rows[0]['stretch'] = ' '.join(last['frame']), [0, 8]
        for answers in said.values():
            del answers[8:12]
        got = rl.pool(rows, said, manifest)[0]
        self.assertNotIn(0, {i['place'][0] for i in got})
        for i in got:
            self.assertEqual(tuple(i['answers'].values()), want[i['place'][0], i['place'][2]])

    def test_a_garbled_paragraph_is_marked_as_rough(self):
        self.assertTrue(self.one('The _old_ gate by the river stood open.')[0]['rough'])
        self.assertFalse(self.one('The old gate by the river stood open.')[0]['rough'])

    def test_the_group_is_read_from_both_first_answers_and_the_stretch(self):
        s = ['The old gate by the river stood open.', 'The new gate by the river stood open.',
             'The red gate by the river stood open.', 'The big gate by the river stood open.',
             'The low gate by the river stood open.']
        got = self.one(*s, stretch=[1, 5], answers={'gemma': ['yes', 'no', 'no', None], 'qwen': ['yes', 'no', 'yes', 'no']})
        self.assertEqual([(i['sentence'], i['group']) for i in got], [(s[1], 'both'), (s[2], 'neither'), (s[3], 'differ')])
        with self.assertRaisesRegex(Refusal, 'answers'):
            self.one(*s, answers={'gemma': ['yes'], 'qwen': ['no']})


class CriticismTest(unittest.TestCase):
    def test_a_pointer_to_others_together_with_a_fault(self):
        for text in ('Earlier studies ignore the effect of rain on the path.',
                     'The approach of Lund et al. fails when the river is high.',
                     'This account [12] is incomplete for the northern slope.',
                     'The older survey (Berg and Holm, 2019) overlooks the marsh.',
                     'Holm argues for a bridge, but his reasoning is flawed.',
                     'Dr. Berg was mistaken about the age of the gate.',
                     'Existing methods cannot separate fog from smoke.',
                     'Most writers on the valley have neglected the mill.'):
            with self.subTest(text):
                self.assertTrue(rl.is_criticism(text))

    def test_a_fault_alone_or_a_pointer_alone_is_none(self):
        for text in ('Our sensor failed twice in the cold week.', 'Earlier studies describe the path in detail.',
                     'The survey (Berg and Holm, 2019) covers the marsh.', 'It argues poorly for the bridge, and we agree.',
                     'The old gate by the river stood open.', 'The bridge failed in 1921 and was mended.'):
            with self.subTest(text):
                self.assertFalse(rl.is_criticism(text))


class DrawTest(unittest.TestCase):
    def setUp(self):
        self.items, self.counts = rl.pool(*invented())

    def test_the_counts_of_the_groups_the_limits_and_both_kinds_of_text(self):
        for size, want in ((30, (18, 6, 6)), (25, (15, 5, 5))):
            got = rl.draw(self.items, size)
            self.assertEqual(tuple(sum(i['group'] == g for i in got) for g in ('differ', 'both', 'neither')), want)
            docs, paras = [i['doc'] for i in got], [i['place'][:2] for i in got]
            self.assertLessEqual(max(map(docs.count, docs)), 2)
            self.assertEqual(len(set(map(tuple, paras))), size)
            self.assertEqual({i['source'] for i in got}, {'arxiv', 'gutenberg'})
            self.assertGreaterEqual(sum(i['criticism'] for i in got), 6)

    def test_the_order_is_by_document_seeded_and_reads_on(self):
        got = rl.draw(self.items, 30)
        docs = [i['doc'] for i in got]
        runs = [d for k, d in enumerate(docs) if not k or docs[k - 1] != d]
        self.assertEqual(len(runs), len(set(docs)))
        self.assertNotEqual(runs, sorted(runs))
        for d in runs:
            places = [i['place'] for i in got if i['doc'] == d]
            self.assertEqual(places, sorted(places))

    def test_the_order_of_the_input_and_of_the_groups_changes_nothing(self):
        shuffled = list(self.items)
        random.Random(1).shuffle(shuffled)
        self.assertEqual(rl.draw(shuffled, 30), rl.draw(self.items, 30))
        # the documents chosen decide the order; what the readers said does not
        chosen = rl.draw(self.items, 30)
        swapped = [dict(i, group='both', criticism=False) for i in reversed(chosen)]
        self.assertEqual([i['place'] for i in rl.in_page_order(swapped)], [i['place'] for i in chosen])

    def test_too_few_criticism_cases_are_taken_all_and_never_filled(self):
        rows, said, manifest = invented(faults=False)
        for row in (rows[0], rows[30]):
            frame = row['paragraphs'][1]['frame']
            frame[2] = FAULT.format('amber', 'basil', 'cedar')
            row['paragraphs'][1]['text'] = ' '.join(frame)
        items, counts = rl.pool(rows, said, manifest)
        self.assertEqual(sum(counts['criticism'].values()), 2)
        self.assertEqual(sum(i['criticism'] for i in rl.draw(items, 30)), 2)

    def test_a_group_that_cannot_be_filled_refuses(self):
        few = [i for i in self.items if i['group'] != 'both'] + [i for i in self.items if i['group'] == 'both'][:4]
        with self.assertRaisesRegex(Refusal, 'cannot be filled'):
            rl.draw(few, 30)
        with self.assertRaisesRegex(Refusal, 'cannot be filled'):
            rl.draw([i for i in self.items if i['source'] == 'arxiv'], 30)


class PageTest(unittest.TestCase):
    def setUp(self):
        self.chosen = rl.draw(rl.pool(*invented())[0], 30)
        self.view = rl.page_view([rl.shown(i) for i in self.chosen])

    def test_each_sentence_is_highlighted_in_its_paragraph_under_its_heading(self):
        blocks = {b['id']: b for b in self.view['blocks']}
        asked = [a for a in self.view['annotations'] if a['side'] == 'right']
        self.assertEqual(len(asked), 31)
        order = [b['id'] for b in self.view['blocks']]
        self.assertEqual([order.index(a['block']) for a in asked], sorted(order.index(a['block']) for a in asked))
        for a, i in zip(asked, self.chosen):
            block = blocks[a['block']]
            self.assertEqual(block['text'], i['paragraph'])
            raw = block['text'].encode('utf-16-le')
            self.assertEqual(raw[2 * a['start']:2 * a['end']].decode('utf-16-le'), i['sentence'])
            heads = [b for b in self.view['blocks'][:order.index(a['block'])] if b['type'] == 'h2']
            self.assertEqual(heads[-1]['text'], i['heading'])

    def test_every_question_is_the_same_and_nothing_is_preselected(self):
        *asked, last = [a for a in self.view['annotations'] if a['side'] == 'right']
        for a in asked:
            self.assertEqual({k: v for k, v in a.items() if k not in ('id', 'block', 'start', 'end')},
                             {'side': 'right', 'kind': 'question', 'status': 'open',
                              'title': 'Does this sentence state a limitation?', 'options': ['Yes', 'No', 'Not sure']})
        self.assertEqual((last['id'], last['title'], last['options'], last['status']),
                         ('general', 'Does criticism of other people’s work count as a limitation?', ['Yes', 'No', 'Not sure'],
                          'open'))
        self.assertEqual(self.view['blocks'][-1]['id'], last['block'])

    def test_the_source_stands_left_of_each_heading_and_rough_text_is_marked(self):
        left = [a for a in self.view['annotations'] if a['side'] == 'left']
        self.assertEqual([a['block'] for a in left],
                         [b['id'] for b in self.view['blocks'] if b['type'] == 'h2'][:-1])
        self.assertEqual(left[0]['title'], self.chosen[0]['title'])
        self.assertEqual(left[0]['fields'], {'Address': self.chosen[0]['url'], 'Licence': 'CC BY 4.0'})
        self.assertFalse(any('body' in a for a in left))
        for text, rough in (('The value of , is low.', True), ('A sum \\alpha here.', True), ('An _odd_ word.', True),
                            ('The value is low.', False), ('It cost $5 then.', False)):
            self.assertEqual(rl.is_rough(text), rough, text)
        one = rl.shown(dict(self.chosen[0], rough=True))
        self.assertIn('rough', rl.page_view([one])['annotations'][-1]['body'].lower())

    def test_each_source_is_the_one_of_its_sentence(self):
        left = {a['block']: a for a in self.view['annotations'] if a['side'] == 'left'}
        heads = [b['id'] for b in self.view['blocks'] if b['type'] == 'h2']
        order, at = [b['id'] for b in self.view['blocks']], {f'p{n:02d}': i for n, i in enumerate(self.chosen, 1)}
        for block, i in at.items():
            head = [h for h in heads if order.index(h) < order.index(block)][-1]
            self.assertEqual((left[head]['title'], left[head]['fields']),
                             (i['title'], {'Address': i['url'], 'Licence': i['licence']}))

    def test_the_first_lines_say_what_to_read_the_time_and_that_no_definition_is_given(self):
        text = ' '.join([self.view['subtitle'], *self.view['meta'].values()])
        for needed in ('Only the highlighted sentences need reading', 'No definition', 'minutes', 'rough'):
            self.assertIn(needed, text)

    def test_the_time_counts_sentences_questions_and_the_first_lines(self):
        took = rl.estimate(self.view)
        words = sum(rp.words(i['sentence']) for i in self.chosen)
        self.assertEqual(took['words']['sentences'], words)
        self.assertEqual(took['words']['questions'], 30 * 6 + 10)
        self.assertEqual(took['questions'], 31)
        self.assertEqual(took['seconds'], round(sum(took['words'].values()) * 60 / 200 + 31 * 8, 1))
        self.assertIn(f'about {-(-took["seconds"] // 60):.0f} minutes for the highlighted sentences;', self.view['meta']['Time'])


class NothingGivenAwayTest(unittest.TestCase):
    def setUp(self):
        self.chosen = rl.draw(rl.pool(*invented())[0], 30)
        self.view = rl.page_view([rl.shown(i) for i in self.chosen])

    def html(self, view=None):
        template = OUTSIDE[0] + b'{}' + OUTSIDE[1]
        return rp.render_doc_review(rl.PAGE, view or self.view, template)[0]

    def test_the_page_is_the_same_whatever_the_readers_said(self):
        other = [dict(i, group='neither', criticism=not i['criticism'], answers={'gemma': 'no', 'qwen': 'no'})
                 for i in self.chosen]
        self.assertEqual(self.html(rl.page_view([rl.shown(i) for i in other])), self.html())
        self.assertFalse({'group', 'criticism', 'answers', 'doc', 'place', 'source'} & set(rl.shown(self.chosen[0])))

    def test_the_built_page_passes_and_holds_no_telling_word(self):
        self.assertEqual(rl.give_aways(self.html()), [])
        page = self.html().casefold()  # the invented text holds none of these either
        for word in ('gemma', 'qwen', 'reader', 'model', 'differ', 'disagree', 'disput', 'neither', 'both', 'group', 'sample',
                     'chosen', 'drawn', 'seed', 'mv-1', 'doc-0', 'key-'):
            self.assertNotIn(word, page)
        self.assertEqual(page.count('criticism'), 1)

    def test_each_way_of_giving_the_choice_away_is_found(self):
        def changed(change):
            view = json.loads(json.dumps(self.view))
            change(view)
            return rl.give_aways(self.html(view))
        first = lambda v: next(a for a in v['annotations'] if a['side'] == 'right')
        block = lambda v: v['blocks'][1]
        source = lambda v: next(a for a in v['annotations'] if a['side'] == 'left')
        for name, change in {
                'a word in the subtitle': lambda v: v.update(subtitle=v['subtitle'] + ' The two models disagree here.'),
                'a word in meta': lambda v: v['meta'].update(Text='disputed sentences'),
                'criticism above the text': lambda v: v['meta'].update(Text='some criticism of others'),
                'a field of the page': lambda v: v.update(categories=[]),
                'a field of a question': lambda v: first(v).update(category='a'),
                'a body at one question': lambda v: first(v).update(body='Look twice.'),
                'another kind': lambda v: first(v).update(kind='issue'),
                'a preselected answer': lambda v: first(v).update(status='decided'),
                'another order of the answers': lambda v: first(v).update(options=['No', 'Yes', 'Not sure']),
                'a telling id': lambda v: first(v).update(id='differ-01'),
                'ids out of order': lambda v: first(v).update(id='q31'),
                'a telling block id': lambda v: block(v).update(id='both-1'),
                'a field of a block': lambda v: block(v).update(group='x'),
                'a field of a source': lambda v: source(v)['fields'].update(Kind='x'),
                'a body at a source': lambda v: source(v).update(body='One of six.')}.items():
            with self.subTest(name):
                self.assertNotEqual(changed(change), [])


class CommandTest(unittest.TestCase):
    """freeze, verify-freeze, build and report on the stored forms, with MV-136's own job list."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.output, self.out, self.root = self.base / 'output', self.base / 'out', self.base / 'root'
        self.template = self.base / 'index.html'
        self.template.write_bytes(OUTSIDE[0] + b'\n{}\n' + OUTSIDE[1])
        rows, said, manifest = invented()
        mark = self.output / 'moves/mv136-r313'
        (mark / 'run').mkdir(parents=True)
        (self.output / 'public-mv136').mkdir()
        (mark / 'sample.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (self.output / 'public-mv136/manifest.json').write_text(json.dumps(manifest))
        start = [0]
        for r in rows:
            start.append(start[-1] + r['stretch'][1])
        for who, answers in said.items():
            lines = [{'event': 'header', 'reader': who}]
            for job in d162.build_jobs('mark', rows):
                a, b = (start[job['row']] + k for k in job['chunk'])
                # the second answers of the tenth that was read twice differ; they must not count
                labels = answers[a:b] if job['stage'] == 'first' else ['unsure'] * (b - a)
                lines.append({**job, 'event': 'job', 'status': 'ok', 'labels': labels})
            (mark / f'run/mark-{who}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in lines))
        pins = {n: hashlib.sha256((self.output / n).read_bytes()).hexdigest() for n in rl.INPUTS}
        for target, name, value in ((rl, 'OUTPUT', self.output), (rl, 'INPUTS', pins), (rl, 'TEMPLATE', self.template),
                                    (rl, 'TEMPLATE_SHA', hashlib.sha256(self.template.read_bytes()).hexdigest()),
                                    (rp, 'code_commit', lambda: CLEAN)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def built(self):
        rl.freeze(self.out)
        got = rl.build(self.out, self.root)
        html = (self.root / f'pages/{rl.PAGE}.html').read_text(encoding='utf-8')
        return got, html, json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])

    def save(self, doc, answers):
        path = self.root / 'answers.json'
        path.write_text(json.dumps({rl.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'], 'answers': answers}}))
        return path

    def test_pinned_template_sha_is_repaired_doc_review(self):
        self.assertEqual(TEMPLATE_SHA, '1bd688d929a41b214d3b5c0931f26949a980097355dd7015802fd9193a89daa0')

    def test_two_freezes_and_two_builds_are_the_same_bytes(self):
        got, html, _ = self.built()
        other = self.base / 'out-2'
        rl.freeze(other)
        for name in ('freeze.json', rl.TEMPLATE_COPY):
            self.assertEqual((other / name).read_bytes(), (self.out / name).read_bytes())
        rl.build(other, self.base / 'root-2')
        self.assertEqual((self.base / f'root-2/pages/{rl.PAGE}.html').read_text(encoding='utf-8'), html)
        self.assertEqual([p.read_bytes() for p in other.glob('key-*')], [p.read_bytes() for p in self.out.glob('key-*')])
        self.assertEqual((got['sentences'], got['questions']), (30, 31))
        self.assertEqual(rl.verify_freeze(self.out)['ok'], True)
        with self.assertRaisesRegex(Refusal, 'once'):
            rl.freeze(self.out)

    def test_what_is_printed_holds_counts_and_no_text(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            rl.main(['freeze', '--out', str(self.out)])
            rl.main(['verify-freeze', '--out', str(self.out)])
            rl.main(['build', '--out', str(self.out), '--root', str(self.root)])
            rl.main(['report', '--out', str(self.out), '--answers', str(self.root / 'answers.json')])
        frozen = json.loads((self.out / 'freeze.json').read_text(encoding='utf-8'))
        for item in frozen['chosen']:
            for text in (item['sentence'], item['title'], item['url'], item['doc']):
                self.assertNotIn(text, printed.getvalue())

    def test_a_changed_input_template_code_or_freeze_refuses(self):
        rl.freeze(self.out)
        path = self.out / 'freeze.json'
        good = path.read_bytes()
        path.write_bytes(good.replace(b'"group": "both"', b'"group": "neither"', 1))
        with self.assertRaisesRegex(Refusal, 'differs'):
            rl.verify_freeze(self.out)
        path.write_bytes(good)
        with mock.patch.object(rl, '_code_sha', lambda: 'd' * 64):
            for call in (lambda: rl.verify_freeze(self.out), lambda: rl.build(self.out, self.root),
                         lambda: rl.report(self.out, self.root / 'answers.json')):
                with self.assertRaisesRegex(Refusal, 'changed since the freeze'):
                    call()
        copy = self.out / rl.TEMPLATE_COPY
        copy.write_bytes(copy.read_bytes() + b'\n')
        with self.assertRaisesRegex(Refusal, 'template'):
            rl.build(self.out, self.root)
        self.assertFalse(self.root.exists() or list(self.out.glob('key-*')))
        sample = self.output / 'moves/mv136-r313/sample.jsonl'
        sample.write_bytes(sample.read_bytes() + b'\n')
        with self.assertRaisesRegex(Refusal, 'not the pinned'):
            rl.freeze(self.base / 'out-3')

    def test_the_key_keeps_the_order_of_the_page_and_a_page_that_tells_is_refused(self):
        rl.freeze(self.out)
        with mock.patch.object(rl, 'give_aways', lambda html: ['a word']), self.assertRaisesRegex(Refusal, 'gives the choice'):
            rl.build(self.out, self.root)
        self.assertFalse(self.root.exists() or list(self.out.glob('key-*')))
        rl.build(self.out, self.root)
        key = json.loads(next(self.out.glob('key-*.json')).read_text(encoding='utf-8'))
        frozen = json.loads((self.out / 'freeze.json').read_text(encoding='utf-8'))
        self.assertEqual([x['place'] for x in key['items'].values()], [x['place'] for x in frozen['chosen']])

    def test_the_build_uses_the_copy_and_not_the_shared_template(self):
        rl.freeze(self.out)
        self.template.unlink()
        rl.build(self.out, self.root)

    def test_a_page_above_ten_minutes_is_made_shorter_or_refused(self):
        seconds = rl.freeze(self.out)['estimate']['seconds']
        with mock.patch.object(rl, 'LIMIT', seconds - 1):
            self.assertEqual(rl.freeze(self.base / 'out-4')['sentences'], 25)
            with self.assertRaisesRegex(Refusal, 'minutes'):
                rl.build(self.out, self.root)
        with mock.patch.object(rl, 'LIMIT', 60), self.assertRaisesRegex(Refusal, 'minutes'):
            rl.freeze(self.base / 'out-5')
        self.assertFalse(self.root.exists())

    def test_the_key_lies_where_the_page_server_cannot_serve_it(self):
        rl.freeze(self.out)
        for root in (self.out, self.out.parent):
            with self.subTest(root=root), self.assertRaisesRegex(Refusal, 'inside the review root'):
                rl.build(self.out, root)
        root = self.out / 'preview-root'  # beside the key, as the lane builds it
        rl.build(self.out, root)
        key = next(self.out.glob('key-*.json'))
        server = ThreadingHTTPServer(('127.0.0.1', 0), review_server._make_handler(root))
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join()))

        def get(path):
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            conn.request('GET', path)
            reply = conn.getresponse()
            body = reply.read()
            conn.close()
            return reply.status, body
        self.assertEqual(get(f'/p/{rl.PAGE}')[0], 200)
        for name in (key.name, 'freeze.json', key.stem):
            for path in (f'/{name}', f'/../{name}', f'/p/{name}', f'/p/../{name}', f'/p/../../{name}', f'/p/%2e%2e/{name}',
                         f'/api/answers/{name}', f'/api/answer/../{name}'):
                status, body = get(path)
                self.assertEqual(status, 404, path)
                self.assertNotIn(b'group', body)

    def test_the_report_counts_what_was_fixed_and_no_more(self):
        _, _, doc = self.built()
        key = json.loads(next(self.out.glob('key-*.json')).read_text(encoding='utf-8'))
        empty = rl.report(self.out, self.root / 'answers.json')
        self.assertEqual(empty['operator'], {'yes': 0, 'no': 0, 'not_sure': 0, 'unanswered': 30})
        self.assertEqual(empty['general_question'], 'unanswered')
        ids = list(key['items'])
        self.assertEqual(ids, [a['id'] for a in doc['annotations'] if a['side'] == 'right'][:-1])
        # the operator says yes to every sentence of Gemma's yes, is not sure of one and leaves one out
        answers = {i: {'choice': key['items'][i]['answers']['gemma'].capitalize()} for i in ids}
        answers[ids[0]] = {'choice': 'Not sure', 'note': 'private words'}
        del answers[ids[1]]
        got = rl.report(self.out, self.save(doc, {**answers, 'general': {'choice': 'No', 'note': ' '}}))
        self.assertEqual(got['basis'], 'one person, a chosen sample')
        self.assertEqual((got['operator']['not_sure'], got['operator']['unanswered'], got['notes']), (1, 1, 1))
        gemma, qwen = got['readers']['gemma'], got['readers']['qwen']
        self.assertEqual((gemma['all']['same'], gemma['all']['of']), (28, 28))
        left = [key['items'][i] for i in ids[2:]]
        same = sum(x['answers']['gemma'] == x['answers']['qwen'] for x in left)
        self.assertEqual((qwen['all']['same'], qwen['all']['of']), (same, 28))
        for who in (gemma, qwen):
            for part in who.values():
                self.assertEqual(sum(part['counts'].values()), part['of'])
                self.assertEqual(part['counts']['both yes'] + part['counts']['both no'], part['same'])
            self.assertEqual(sum(who[g]['of'] for g in rl.GROUPS), 28)
        self.assertEqual(qwen['differ']['same'], 0)
        self.assertEqual(sum(g['not_sure'] for g in got['groups'].values()), 1)
        self.assertEqual(sum(g['unanswered'] for g in got['groups'].values()), 1)
        self.assertEqual(got['general_question'], 'no')
        self.assertNotIn('criticism_cases', got)
        self.assertEqual(sum(got['found_by_the_word_rule_for_criticism'].values()),
                         sum(x['criticism'] for x in key['items'].values()))
        text = json.dumps(got).casefold()
        for word in ('kappa', 'percent', '%', 'rate', 'share', 'private words'):
            self.assertNotIn(word, text)
        self.assertNotRegex(text, r'\d\.\d')

    def test_the_report_refuses_without_the_freeze_and_for_another_build(self):
        _, _, doc = self.built()
        path = self.save(dict(doc, id=f'{rl.PAGE}:' + 'd' * 64), {})
        with self.assertRaises(Refusal):
            rl.report(self.out, path)
        for bad in ({'zz': {'choice': 'Yes'}}, {'q01': {'choice': 'Maybe'}}, {'q01': {'choice': 'Yes', 'note': 5}}):
            with self.subTest(bad), self.assertRaises(Refusal):
                rl.report(self.out, self.save(doc, bad))
        path = self.save(doc, {'q01': {'choice': 'Yes'}})
        freeze = self.out / 'freeze.json'
        freeze.write_bytes(freeze.read_bytes() + b'\n')
        with self.assertRaisesRegex(Refusal, 'another freeze'):
            rl.report(self.out, path)
        freeze.unlink()
        with self.assertRaisesRegex(Refusal, 'freeze'):
            rl.report(self.out, path)


if __name__ == '__main__':
    unittest.main()
