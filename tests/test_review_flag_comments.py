"""FL-02 comment page: synthetic text and a fake provider only; no network, no corpus."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from experiments import trial_provider as tp
from service import review_flags as rf
from service import review_template
from service.review_calibration import Refusal

try:
    from service import review_flag_comments as fc
except ImportError:  # tests are committed before the module (FL-02 order)
    fc = None

DOC = 'area/doc0.md'
ROWS = [5 + 6 * k for k in range(30)]  # neighbourhoods of 3 each side overlap: passages merge
KINDS = ['flag' if k % 3 else 'control' for k in range(30)]  # 20 flags, 10 controls


def make_corpus(root):
    root = Path(root)
    (root / 'converted' / 'area').mkdir(parents=True)
    (root / 'converted' / DOC).write_text('# Synthetic\n')
    with (root / 'frame.jsonl').open('w') as fh:
        for u in range(200):
            text = f'Synthetic sentence {u} may hold.' if u != 40 else 'It ran for approx.'
            if u == 41:
                text = '9 hours after start.'
            fh.write(json.dumps({'doc_id': DOC, 'text': text, 'context': {'heading': f'Part {u // 50}'}}) + '\n')
    return root


def make_key(out, corpus, title='Synthetic title'):
    order = [7, 3, 22, 0, 15, 9, 28, 1, 11, 19, 4, 25, 13, 6, 17, 2, 29, 10, 21, 8, 14, 27, 5, 18, 12, 24, 16, 26,
             20, 23]  # shuffled ids, as the c page has them
    chosen = [(ROWS[k], KINDS[k]) for k in order]
    units = rf.units_of(corpus, DOC)
    sha = rf.page_data('c', title, units, chosen)['page_sha256']
    key = {'page': 'c', 'document': DOC, 'page_sha256': sha,
           'items': {f'i{k + 1:02d}': {'kind': kind, 'row': row} for k, (row, kind) in enumerate(chosen)}}
    path = Path(out) / 'key-c.json'
    path.write_text(json.dumps(key))
    return path, sha


class FakeModel:
    """Replies with a fixed comment; ``script`` maps a call number to a reply or an exception."""
    model_id = 'fake'

    def __init__(self, script=None):
        self.prompts, self.script = [], dict(script or {})

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.prompts.append(prompt)
        got = self.script.get(len(self.prompts))
        if isinstance(got, Exception):
            raise got
        if got is not None:
            return got
        return json.dumps({'comment': 'The reasoning for this is stated in the next sentence.',
                           'grounds': 'given' if len(self.prompts) % 2 else 'not given'})


class CommentPageTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(fc, 'service.review_flag_comments not written yet')
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.corpus = make_corpus(base / 'corpus')
        (base / 'src').mkdir()
        self.key, self.sha = make_key(base / 'src', self.corpus)
        self.out, self.root = base / 'out', base / 'root'
        self.args = dict(key_path=self.key, corpus=self.corpus, title='Synthetic title', expect=self.sha)

    def tearDown(self):
        self.tmp.cleanup()

    def frozen(self):
        return fc.freeze(self.out, **self.args)

    def test_prompt_holds_neither_kind_nor_verdict_and_is_alike(self):
        for word in ('flag', 'control', 'critic', 'verdict', 'kind'):
            self.assertNotIn(word, fc.PROMPT.lower())
        self.frozen()
        model = FakeModel()
        fc.comment(self.out, model=model, **self.args)
        self.assertEqual(len(model.prompts), 30)
        head, tail = fc.PROMPT.split('{passage}')
        for p in model.prompts:  # same text around every passage
            self.assertTrue(p.startswith(head) and p.endswith(tail))
            mid = p[len(head):len(p) - len(tail)]
            self.assertEqual((mid.count('>>>'), mid.count('<<<')), (1, 1))
            for word in ('flag', 'control', 'grounds_not_given', 'grounds_given', 'i01', 'i30'):
                self.assertNotIn(word, p)
        self.assertEqual(json.loads((self.out / 'freeze.json').read_text())['prompt_sha256'], fc._sha(fc.PROMPT))

    def test_freeze_records_and_second_freeze_refuses(self):
        got = self.frozen()
        self.assertEqual(len(got['items']), 30)
        self.assertEqual(got['model'], tp.PROVIDERS['deepseek'][2])
        self.assertEqual(got['module_sha256'], rf.ec.file_sha(Path(fc.__file__)))
        self.assertEqual(got['temperature'], 0)
        with self.assertRaises(Refusal):
            self.frozen()

    def test_wrong_source_page_refuses(self):
        with self.assertRaises(Refusal):
            fc.freeze(self.out, **{**self.args, 'expect': '0' * 64})
        with self.assertRaises(Refusal):
            fc.freeze(self.out, **{**self.args, 'title': 'Other'})

    def test_changed_prompt_refuses(self):
        self.frozen()
        old = fc.PROMPT
        try:
            fc.PROMPT = old + ' '
            with self.assertRaises(Refusal):
                fc.comment(self.out, model=FakeModel(), **self.args)
        finally:
            fc.PROMPT = old

    def test_no_comment_without_freeze(self):
        with self.assertRaises(Refusal):
            fc.comment(self.out, model=FakeModel(), **self.args)

    def test_failed_attempts(self):
        self.assertEqual(fc.parse_reply('{"comment": "Fine as it is.", "grounds": "given"}'),
                         ('Fine as it is.', 'given'))
        self.assertEqual(fc.parse_reply('```json\n{"comment": "See e.g. Table 2 here.", "grounds": "not given"}\n```'),
                         ('See e.g. Table 2 here.', 'not given'))
        for bad in ('not json', '{"comment": "One. Two here.", "grounds": "given"}',
                    json.dumps({'comment': 'x' * 241, 'grounds': 'given'}), '{"comment": "Ok.", "grounds": "maybe"}',
                    '{"comment": "", "grounds": "given"}', '[1]'):
            with self.assertRaises(fc.BadReply, msg=bad):
                fc.parse_reply(bad)
        self.frozen()
        two = '{"comment": "First sentence. Second sentence.", "grounds": "given"}'
        model = FakeModel({1: 'nope', 2: two, 4: two, 5: two, 6: two})
        got = fc.comment(self.out, model=model, **self.args)
        log = [json.loads(l) for l in (self.out / 'comments.jsonl').read_text().splitlines()]
        first, second = log[0], log[1]
        self.assertEqual((first['event'], first['attempts']), ('comment', 3))
        self.assertEqual((second['event'], second['attempts']), ('failed', 3))
        self.assertNotIn('comment', second)
        self.assertEqual((got['comments'], got['failed']), (29, 1))
        with self.assertRaises(Refusal):  # an item with no comment stops the build
            fc.build(self.out, root=self.root, **self.args)
        self.assertFalse((self.root / 'pages').exists())

    def test_connection_error_stops_and_log_continues(self):
        self.frozen()
        model = FakeModel({5: tp.TrialProviderError('deepseek trial request failed')})
        with self.assertRaises(Refusal):
            fc.comment(self.out, model=model, **self.args)
        log = [json.loads(l) for l in (self.out / 'comments.jsonl').read_text().splitlines()]
        self.assertEqual(sum(r['event'] == 'comment' for r in log), 4)
        self.assertTrue(all('id' not in r for r in log if r['event'] == 'stopped'))
        again = FakeModel()
        got = fc.comment(self.out, model=again, **self.args)
        self.assertEqual(len(again.prompts), 26)  # re-asks nothing that has a comment
        self.assertEqual(got['comments'], 30)
        third = FakeModel()
        fc.comment(self.out, model=third, **self.args)
        self.assertEqual(third.prompts, [])
        ids = [r['id'] for r in (json.loads(l) for l in (self.out / 'comments.jsonl').read_text().splitlines())
               if r['event'] == 'comment']
        self.assertEqual(len(ids), len(set(ids)))

    def built(self):
        self.frozen()
        fc.comment(self.out, model=FakeModel(), **self.args)
        got = fc.build(self.out, root=self.root, **self.args)
        html = (self.root / 'pages' / f'{fc.PAGE}.html').read_text()
        page = review_template.data_of(html)
        frozen, key, units, items = fc.check_frozen(self.out, self.key, self.corpus, 'Synthetic title', self.sha)
        data = fc.page_data(fc.PAGE, 'Synthetic title', units, items,
                            {i: r['comment'] for i, r in fc.comments_of(self.out).items()})
        self.assertEqual(page, fc.doc_review(data))  # the page shows exactly page_data, as doc-review/1
        return got, html, data

    def test_page_data_blind_and_identical(self):
        got, html, data = self.built()
        self.assertEqual((got['items'], got['flags'], got['controls']), (30, 20, 10))
        self.assertEqual(data['top'], 'Each bubble is an LLM\'s comment on the highlighted sentence. Is it useful to you '
                                      'as writer or reviewer?')
        self.assertEqual(fc.TOP, data['top'])
        self.assertEqual(data['reviewer'], 'Reviewer (LLM)')
        self.assertEqual(data['choices'], ['useful', 'not useful', 'unsure'])
        self.assertEqual({tuple(sorted(i)) for i in data['items']}, {('comment', 'id')})
        self.assertEqual(len(data['items']), 30)
        sentences = [s for b in data['blocks'] for s in b['sentences']]
        self.assertEqual({tuple(sorted(b)) for b in data['blocks']}, {('gap', 'heading', 'sentences')})
        self.assertEqual({tuple(sorted(s)) for s in sentences}, {('item', 'text')})
        targets = [s['item'] for s in sentences if s['item']]
        self.assertEqual(sorted(targets), sorted(i['id'] for i in data['items']))
        self.assertEqual(targets, [i['id'] for i in data['items']])  # cards in document order
        key = json.loads((self.out / f'key-{fc.PAGE}.json').read_text())
        src = json.loads(self.key.read_text())
        self.assertEqual(key['items'], src['items'])
        rows = [int(m.group(1)) if (m := re.search(r'sentence (\d+)', s['text'])) else 40  # 40-41 joined
                for s in sentences if s['item']]
        self.assertEqual(rows, sorted(rows))  # document order
        self.assertEqual(len(sentences), len({s['text'] for s in sentences}))  # overlapping passages merged
        self.assertIn('It ran for approx. 9 hours after start.', [s['text'] for s in sentences])
        for word in ('"kind"', '"row"', '"grounds"', 'not given', 'flag', 'control', 'critic', 'verdict', 'deepseek',
                     'FL-02', 'EP-46'):
            self.assertNotIn(word, json.dumps({k: v for k, v in data.items() if k != 'page'}))  # page id is given
        for word in ('"row"', '"grounds"', 'not given', 'deepseek', 'innerHTML', 'flag', 'control'):
            self.assertNotIn(word, json.dumps(review_template.data_of(html)).replace(fc.PAGE, ''))
        for word in ('"row"', '"grounds"', 'not given', 'deepseek', 'innerHTML'):
            self.assertNotIn(word, html)
        self.assertEqual({a['kind'] for a in review_template.data_of(html)['annotations']}, {'question'})
        self.assertTrue(any(b['gap'] for b in data['blocks']))
        self.assertFalse(list(self.root.rglob('key*')))
        with self.assertRaises(Refusal):  # saved answers: a new page name
            (self.root / 'answers.json').write_text(json.dumps({fc.PAGE: {'marks': {}}}))
            fc.build(self.out, root=self.root, **self.args)

    def test_page_text_equals_display_cleaning(self):
        _, _, data = self.built()
        units = rf.units_of(self.corpus, DOC)
        src = json.loads(self.key.read_text())
        shown = {s['text'] for b in data['blocks'] for s in b['sentences']}
        old = rf.page_data('c', 'Synthetic title', units, [(v['row'], v['kind']) for v in src['items'].values()])
        expected = {u['text'] for i in old['items'] for u in i['units']}
        self.assertEqual(shown, expected)

    def test_summary_equals_review_flags(self):
        self.built()
        key = json.loads((self.out / f'key-{fc.PAGE}.json').read_text())
        ids = sorted(key['items'])
        marks = {i: ('useful' if k % 2 else 'unsure') for k, i in enumerate(ids[:27])}
        answers = self.root / 'answers.json'
        answers.write_text(json.dumps({fc.PAGE: {'version': 1, 'page_sha256': key['page_sha256'], 'marks': marks,
                                                 'notes': {}}, 'c': {'marks': {ids[0]: 'useful'}}}))
        got = fc.summary(self.out, answers, c_page='c')
        want = rf.tally(marks, {i: v['kind'] for i, v in key['items'].items()})
        for k, v in want.items():
            self.assertEqual(got[k], v)
        self.assertEqual(got['reading'], rf.reading(want['precision'], want['lift'], want['answered']['flag'],
                                                    want['answered']['control']))
        self.assertEqual(got['beside']['c_page_marks'], 1)
        b = got['beside']
        self.assertEqual(b['comments'], 30)
        self.assertEqual(b['grounds_agree']['flag'] + b['grounds_disagree']['flag'], 20)
        self.assertEqual(b['grounds_agree']['control'] + b['grounds_disagree']['control'], 10)
        self.assertEqual(b['calls'], 30)


if __name__ == '__main__':
    unittest.main()


class DocReviewPageTest(unittest.TestCase):
    """The doc-review/1 page: valid data, anchors on the target sentences, the stored answer shape unchanged."""
    DATA = {'page': 'p1', 'page_sha256': 'ab' * 32, 'title': 'T', 'top': fc.TOP if fc else '', 'reviewer': 'R',
            'choices': ['useful', 'not useful', 'unsure'],
            'blocks': [{'heading': 'H', 'gap': False, 'sentences': [{'text': 'One.', 'item': ''},
                                                                    {'text': 'Two </script> & <b>.', 'item': 'i01'}]},
                       {'heading': '', 'gap': True, 'sentences': [{'text': 'Three.', 'item': 'i02'}]}],
            'items': [{'id': 'i01', 'comment': 'C1'}, {'id': 'i02', 'comment': 'C2'}]}

    def test_anchors_ids_and_sha(self):
        page = fc.doc_review(self.DATA)
        self.assertEqual((page['schema'], page['id'], page['options']), ('doc-review/1', 'p1', self.DATA['choices']))
        self.assertEqual(page['embed_write'], {'page_sha256': 'ab' * 32})
        blocks = {b['id']: b for b in page['blocks']}
        self.assertEqual([a['id'] for a in page['annotations']], ['i01', 'i02'])  # answer keys = item ids
        for a, want in zip(page['annotations'], ('Two </script> & <b>.', 'Three.')):
            self.assertEqual(blocks[a['block']]['text'][a['start']:a['end']], want)
        self.assertEqual([b['type'] for b in page['blocks']], ['h2', 'p', 'caption', 'p'])

    def test_filled_page_is_one_valid_block_and_keeps_template(self):
        html = fc.render_page(self.DATA)
        self.assertEqual(review_template.data_of(html), fc.doc_review(self.DATA))
        tpl = (review_template.TEMPLATES / 'doc-review.html').read_text()
        self.assertEqual(html.count('</script>'), tpl.count('</script>') + 1)  # data cannot close its block; +adapter
        self.assertIn("'/api/answer/'+m[2]", html)
        self.assertIn('{version:1,page_sha256:E.page_sha256,marks:marks,notes:notes}', html)
        tpl = (review_template.TEMPLATES / 'doc-review.html').read_text()
        self.assertTrue(html.endswith(tpl[tpl.index('</script>', tpl.index('type="application/json" id="review-data"')) + 9:]))

    def test_vendored_template_is_verbatim(self):
        import hashlib
        for name, sha in review_template.VENDORED.items():
            got = hashlib.sha256((review_template.TEMPLATES / f'{name}.html').read_bytes()).hexdigest()
            self.assertEqual(got, sha, name)

    def test_negative_control_other_template_refused(self):
        with self.assertRaises(KeyError):
            review_template.fill('no-such-template', {})
