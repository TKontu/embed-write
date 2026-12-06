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
        self.assertIn('Synthetic title', data['title'])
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


if __name__ == '__main__':
    unittest.main()
