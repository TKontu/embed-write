"""EP-46 flag page: synthetic data only; no network, no corpus."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments import epistemic_critic2 as ec2
from service import review_flags as rf
from service.review_calibration import Refusal


class FakeModel:
    """Says grounds not given for even rows' marked text, given for multiples of 3, else not a claim."""
    model_id = 'fake'

    def __call__(self, prompt, temperature=0):
        line = next(l for l in prompt.splitlines() if l.startswith('[') and '] >>> ' in l)
        n = int(line.split('Sentence number ')[1].split('.')[0])
        if n % 2 == 0:
            return '{"claim": true, "grounds": []}'
        if n % 3 == 0:
            return '{"claim": true, "grounds": ["self"]}'
        return '{"claim": false, "grounds": []}'


def corpus(root, docs=6, units=160):
    root = Path(root)
    (root / 'converted' / 'area').mkdir(parents=True)
    with (root / 'frame.jsonl').open('w') as fh:
        for d in range(docs):
            doc = f'area/doc{d}.md'
            (root / 'converted' / doc).write_text(f'# Synthetic title {d}\n\ntext\n')
            for u in range(units):
                fh.write(json.dumps({'doc_id': doc, 'text': f'Sentence number {u}. It may suggest a result.',
                                     'context': {'heading': f'Part {u // 20}'}}) + '\n')
    return root


class FlagPageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.corpus = corpus(base / 'corpus')
        self.out, self.root = base / 'out', base / 'root'
        rf.freeze(self.out, self.corpus, avoid=())

    def tearDown(self):
        self.tmp.cleanup()

    def labelled(self):
        got = rf.label(self.out, self.corpus, models={rf.PROVIDER: FakeModel()}, workers=1)
        self.assertEqual(got['chosen_position'], 0)
        return got

    def test_frozen_prompt_hash(self):
        self.assertEqual(ec2._sha(ec2.PROMPT), rf.PROMPT_SHA256)
        frozen = json.loads((self.out / 'freeze.json').read_text())
        self.assertEqual(frozen['prompt_sha256'], rf.PROMPT_SHA256)
        with self.assertRaises(Refusal):
            rf.freeze(self.out, self.corpus, avoid=())

    def test_order_is_training_half_only(self):
        sp = rf.split(self.corpus)
        frozen = json.loads((self.out / 'freeze.json').read_text())
        self.assertTrue(set(frozen['documents']['order']) <= set(sp.train_ids))
        self.assertFalse(set(frozen['documents']['order']) & set(sp.test_ids))
        self.assertEqual(frozen['documents']['mapped'], 6)

    def test_held_out_document_refused(self):
        held = sorted(rf.split(self.corpus).test_ids)[0]
        with self.assertRaises(Refusal):
            rf.label(self.out, self.corpus, document=held, models={rf.PROVIDER: FakeModel()}, workers=1)
        self.labelled()
        with self.assertRaises(Refusal):
            rf.build(self.out, self.corpus, self.root, document=held)

    def test_avoided_documents_go_last(self):
        sp = rf.split(self.corpus)
        first = rf.order(self.corpus)['order'][0]
        again = rf.order(self.corpus, avoid={first})['order']
        self.assertEqual(again[-1], first)
        self.assertEqual(len(again), len(sp.train_ids))

    def test_label_uses_neighbourhood_and_counts(self):
        got = self.labelled()
        self.assertEqual(got['tried'][0]['units'], 160)
        self.assertEqual(got['tried'][0]['labels']['grounds_not_given'], 80)
        self.assertEqual(got['calls'], 160)
        again = rf.label(self.out, self.corpus, models={rf.PROVIDER: FakeModel()}, workers=1)
        self.assertEqual(again['calls'], 160)  # resumable, no new calls

    def test_page_and_keys_do_not_reveal_key(self):
        self.labelled()
        got = rf.build(self.out, self.corpus, self.root)
        self.assertEqual((got['flags'], got['controls']), (20, 10))
        html = (self.root / 'pages' / f'{rf.PAGE}.html').read_text()
        key = json.loads((self.out / f'key-{rf.PAGE}.json').read_text())
        data = json.loads(html.split('const initial=', 1)[1].split(';\n', 1)[0])
        for word in ('grounds_given', 'grounds_not_given', 'not_a_claim', '"kind"', '"control"', '"flag"', '"row"',
                     '"label"', 'deepseek'):
            self.assertNotIn(word, html)
        self.assertEqual([i['id'] for i in data['items']], [f'i{k:02d}' for k in range(1, 31)])
        self.assertEqual({tuple(sorted(i)) for i in data['items']}, {('at', 'heading', 'id', 'units')})
        self.assertEqual(sorted(key['items']), [i['id'] for i in data['items']])
        kinds = [key['items'][i['id']]['kind'] for i in data['items']]
        self.assertNotEqual(kinds, sorted(kinds))  # shuffled, not grouped
        self.assertNotIn('flags-r313/', str(list(self.root.rglob('*'))).replace(str(self.root), ''))
        self.assertFalse(list(self.root.rglob('key*')))
        self.assertTrue(all(u['marks'] for i in data['items'] for u in i['units']))
        self.assertLessEqual(len(data['intro']), 6)
        self.assertEqual(data['title'], '')  # no --title: no document line
        self.assertNotIn('Synthetic title', html)
        self.assertNotIn('amend', html)
        self.assertNotIn('EP-46', html)  # no internal row id on the page
        with self.assertRaises(Refusal):  # answers exist: new page name needed
            (self.root / 'answers.json').write_text(json.dumps({rf.PAGE: {'marks': {}}}))
            rf.build(self.out, self.corpus, self.root)

    def test_summary_arithmetic_and_readings(self):
        key = {f'f{i}': 'flag' for i in range(20)} | {f'c{i}': 'control' for i in range(10)}
        marks = {f'f{i}': 'useful' for i in range(12)} | {f'f{i}': 'unsure' for i in range(12, 14)}
        marks |= {f'f{i}': 'not useful' for i in range(14, 18)}
        marks |= {f'c{i}': 'useful' for i in range(2)} | {f'c{i}': 'not useful' for i in range(2, 9)}
        got = rf.tally(marks, key)
        self.assertEqual(got['answered'], {'flag': 18, 'control': 9})
        self.assertEqual(got['precision'], round(12 / 18, 4))
        self.assertEqual(got['control_rate'], round(2 / 9, 4))
        self.assertEqual(got['lift'], round(12 / 18 - 2 / 9, 4))
        self.assertEqual(got['unsure_flags'], 2)
        self.assertEqual(got['reading'], 'KEEP')
        low = marks | {f'f{i}': 'not useful' for i in range(4)}  # precision 8/18 < 0.5
        self.assertEqual(rf.tally(low, key)['reading'], 'KILL')
        flat = marks | {f'c{i}': 'useful' for i in range(5)}  # control 5/9, lift 0.11 < 0.2
        self.assertEqual(rf.tally(flat, key)['reading'], 'KILL')
        few = {k: v for k, v in marks.items() if k not in ('f14', 'f15', 'f16')}  # 15 flags answered
        self.assertEqual(rf.tally(few, key)['reading'], 'not decided')
        self.assertEqual(rf.tally({}, key)['reading'], 'not decided')
        with self.assertRaises(Refusal):
            rf.tally({'zz': 'useful'}, key)
        self.assertEqual(rf.reading(0.5, 0.2, 16, 8), 'KEEP')
        self.assertEqual(rf.reading(0.49, 0.5, 16, 8), 'KILL')
        self.assertEqual(rf.reading(0.9, 0.5, 16, 7), 'not decided')

    def test_summary_reads_saved_answers(self):
        self.labelled()
        rf.build(self.out, self.corpus, self.root)
        key = json.loads((self.out / f'key-{rf.PAGE}.json').read_text())
        marks = {i: ('useful' if v['kind'] == 'flag' else 'not useful') for i, v in key['items'].items()}
        answers = self.root / 'answers.json'
        answers.write_text(json.dumps({rf.PAGE: {'version': 1, 'page_sha256': key['page_sha256'], 'marks': marks,
                                                 'notes': {'i01': 'x'}}}))
        got = rf.summary(self.out, answers)
        self.assertEqual((got['precision'], got['control_rate'], got['reading']), (1.0, 0.0, 'KEEP'))
        self.assertEqual(got['notes_written'], 1)
        answers.write_text(json.dumps({rf.PAGE: {'page_sha256': 'other', 'marks': marks}}))
        with self.assertRaises(Refusal):
            rf.summary(self.out, answers)

    def test_frozen_wording_question_choices_unchanged(self):
        frozen = json.loads((self.out / 'freeze.json').read_text())
        self.assertEqual((rf.WORDING, rf.QUESTION, list(rf.CHOICES)),
                         (frozen['wording'], frozen['question'], frozen['choices']))
        self.labelled()
        rf.build(self.out, self.corpus, self.root, title='A given title')
        html = (self.root / 'pages' / f'{rf.PAGE}.html').read_text()
        data = json.loads(html.split('const initial=', 1)[1].split(';\n', 1)[0])
        self.assertEqual((data['wording'], data['question'], data['choices']),
                         (frozen['wording'], frozen['question'], frozen['choices']))
        self.assertEqual(data['title'], 'A given title')
        self.assertLessEqual(len(data['intro']), 6)
        text = ' '.join(data['intro'])
        for need in ('Useful =', 'Not useful =', 'unsure', '30 items', 'about 20 minutes', 'Highlighted words',
                     'boxed', 'share a passage'):
            self.assertIn(need, text)

    def test_page_hash_covers_title_and_intro(self):
        units = [{'row': r, 'text': f'Sentence {r}. It may hold.', 'heading': 'Part'} for r in range(5)]
        chosen = [(2, 'flag')]
        a = rf.page_data('p', 'One', units, chosen)['page_sha256']
        self.assertNotEqual(a, rf.page_data('p', 'Two', units, chosen)['page_sha256'])
        old = rf.INTRO
        try:
            rf.INTRO = old[:-1]
            self.assertNotEqual(a, rf.page_data('p', 'One', units, chosen)['page_sha256'])
        finally:
            rf.INTRO = old

    def test_amendment_keeps_other_picks(self):
        self.labelled()
        rf.build(self.out, self.corpus, self.root, page='before')
        before = json.loads((self.out / 'key-before.json').read_text())
        self.assertIsNone(before['amend_sha256'])
        gone = {k: v for k, v in before['items'].items()}
        drop = [v['row'] for v in gone.values() if v['kind'] == 'control'][0]
        (self.out / 'amend.json').write_text(json.dumps([{'row': drop, 'reason': 'unit truncated in the frame'}]))
        got = rf.build(self.out, self.corpus, self.root, page='after')
        after = json.loads((self.out / 'key-after.json').read_text())
        old = {(v['row'], v['kind']) for v in before['items'].values()}
        new = {(v['row'], v['kind']) for v in after['items'].values()}
        self.assertEqual(old - new, {(drop, 'control')})
        self.assertEqual(len(new - old), 1)
        self.assertEqual(next(iter(new - old))[1], 'control')
        self.assertEqual(after['amend_sha256'], rf.ec.file_sha(self.out / 'amend.json'))
        self.assertEqual((got['flags'], got['controls'], got['amended']), (20, 10, 1))
        html = (self.root / 'pages' / 'after.html').read_text()
        for word in ('"kind"', '"control"', '"row"', 'truncated', 'amend'):
            self.assertNotIn(word, html)
        (self.out / 'amend.json').write_text(json.dumps([{'row': 'x'}]))
        with self.assertRaises(Refusal):
            rf.build(self.out, self.corpus, self.root, page='bad')


class DisplayCleaningTest(unittest.TestCase):
    def test_math_as_plain_text(self):
        self.assertEqual(rf.clean_unit(r'at about $\mathrm { \bf ~ T } _ { 0 } + 4 2$ s.')[0], 'at about T0 + 42 s.')
        self.assertEqual(rf.clean_unit(r'from $\mathbf { X } _ { \mathbf { a } } + 1 5$ on')[0], 'from Xa + 15 on')
        self.assertEqual(rf.clean_unit(r'unclosed $\mathtt { Y _ { 1 } } + 7 .')[0], 'unclosed Y1 + 7 .')
        self.assertEqual(rf.clean_unit('no math here.'), ('no math here.', set()))

    def test_leading_debris_and_list_markers(self):
        for raw in ('∴3) The thing held.', ') The thing held.', ':-The thing held.', 'b) The thing held.',
                    '• The thing held.'):
            self.assertEqual(rf.clean_unit(raw), ('The thing held.', {'debris'}), raw)
        for keep in ('0.5 units later it held.', '"Quoted" it held.', '(Aside) it held.', '12 items held.'):
            self.assertEqual(rf.clean_unit(keep)[0], keep)

    def test_heading_rules(self):
        self.assertEqual(rf.clean_heading('. 3.2 SOME PART'), ('3.2 SOME PART', {'heading_punct'}))
        self.assertEqual(rf.clean_heading('A running header page 12'), (None, {'header'}))
        self.assertEqual(rf.clean_heading('2. Results'), ('2. Results', set()))
        units = [{'row': 0, 'text': 'a', 'heading': '1. Real'}, {'row': 1, 'text': 'b', 'heading': 'Doc page 3'}]
        self.assertEqual(rf.display_heading(units, 1), ('1. Real', {'header'}))
        self.assertEqual(rf.display_heading(units[1:], 0), ('', {'header'}))

    def test_abbreviation_join_and_highlights_on_shown_text(self):
        units = [{'row': r, 'text': t, 'heading': 'H'} for r, t in enumerate(
            ['It ran for approx.', '9 hours after start.', 'This may suggest wear.', 'It ends e.g.',
             'here and now.', 'Last one.'])]
        index = {u['row']: k for k, u in enumerate(units)}
        texts, at, heading, rules = rf.display_item(units, index, [0, 1, 2, 3], 2)
        self.assertEqual(texts, ['It ran for approx. 9 hours after start.', 'This may suggest wear.',
                                 'It ends e.g. here and now.'])
        self.assertEqual((at, heading, rules), (1, 'H', {'joined'}))
        texts, at, _, _ = rf.display_item(units, index, [1, 2], 1)  # orphan first unit gets its start back
        self.assertEqual((texts[0], at), ('It ran for approx. 9 hours after start.', 1))
        units[4]['text'] = 'Here a new sentence.'  # not a continuation: the frame lost it; never glued
        texts, _, _, rules = rf.display_item(units, index, [2, 3, 4], 1)
        self.assertEqual((texts[1:], rules), (['It ends e.g.', 'Here a new sentence.'], set()))
        data = rf.page_data('p', '', units, [(2, 'flag')])
        for u in data['items'][0]['units']:
            self.assertEqual(u['marks'], rf.highlights(u['text']))


if __name__ == '__main__':
    unittest.main()
