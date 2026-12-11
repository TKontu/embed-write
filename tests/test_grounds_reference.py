"""FL-03 reference-aware grounds comment: invented passages and a fake provider only; no network, no corpus."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_critic2 as e2
from experiments import trial_provider as tp
from service.review_calibration import Refusal

try:
    from experiments import grounds_reference as gr
except ImportError:  # tests are committed before the module (FL-03 order)
    gr = None

OPEN = 'Rests on an external source: check the reference'
NG, GG = 'grounds_not_given', 'grounds_given'


def make_inputs(root, n_docs=40, per_doc=3, ep46_doc=None):
    """An invented sample: per document ``per_doc`` items of each kind plus one not_a_claim."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    items, labels, units = [], [], []
    row = 0
    for d in range(n_docs):
        units.append({'doc': d, 'doc_id': f'area/doc{d}.md'})
        for kind in [NG] * per_doc + [GG] * per_doc + ['not_a_claim']:
            row += 7
            item = f'u{row}'
            items.append({'item': item, 'row': row, 'doc': d, 'units': [f'Invented context {row}.',
                          f'Invented claim {row} holds.', f'Invented follow-up {row}.'], 'at': 1})
            labels.append({'event': 'reply', 'item': item, 'provider': 'deepseek', 'condition': 'full',
                           'prompt_sha256': e2._sha(e2.PROMPT), 'parsed': {'label': kind}})
            labels.append({'event': 'reply', 'item': item, 'provider': 'minimax', 'condition': 'full',
                           'prompt_sha256': e2._sha(e2.PROMPT), 'parsed': {'label': NG}})
    for name, rows in (('sample.jsonl', items), ('labels.jsonl', labels), ('units.jsonl', units)):
        (root / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (root / 'chosen.json').write_text(json.dumps({'document': ep46_doc or 'area/other.md'}))
    return {'sample': root / 'sample.jsonl', 'labels': root / 'labels.jsonl', 'chosen': root / 'chosen.json',
            'units': root / 'units.jsonl', 'prompts': gr.PROMPTS_FILE if gr else None}


class FakeModel:
    """Replies by item; ``script`` maps a call number to a reply or an exception."""
    model_id = 'fake'

    def __init__(self, reply, script=None):
        self.prompts, self.reply, self.script = [], reply, dict(script or {})

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.prompts.append(prompt)
        got = self.script.get(len(self.prompts))
        if isinstance(got, Exception):
            raise got
        return got if got is not None else self.reply(prompt)


def comment_reply(prompt):
    return json.dumps({'grounds': 'given', 'comment': 'The support is in the sentence before it.'})


def judge_reply(prompt):
    return json.dumps({'source': False})


@unittest.skipIf(gr is None, 'experiments.grounds_reference not built yet')
class GroundsReferenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = make_inputs(self.root / 'in')
        self.out = self.root / 'out'

    def tearDown(self):
        self.tmp.cleanup()

    def freeze(self, **kw):
        return gr.freeze(self.out, **{**self.paths, **kw})

    # --- prompts and draw ---

    def test_prompts_hashes_checked_against_the_file(self):
        prompts = gr.load_prompts()
        self.assertEqual(hashlib.sha256(prompts['comment_prompt'].encode()).hexdigest(), gr.COMMENT_SHA256)
        self.assertEqual(hashlib.sha256(prompts['judge_prompt'].encode()).hexdigest(), gr.JUDGE_SHA256)
        bad = self.root / 'prompts.json'
        data = json.loads(Path(gr.PROMPTS_FILE).read_text())
        data['comment_prompt'] += ' '
        bad.write_text(json.dumps(data))
        with self.assertRaises(Refusal):
            gr.load_prompts(bad)

    def test_draw_is_seeded_and_capped_per_document(self):
        items = gr.load_items(self.paths['sample'], self.paths['labels'])
        chosen = gr.draw(items)
        self.assertEqual(chosen, gr.draw(items))
        for kind in (NG, GG):
            got = [c for c in chosen if c['kind'] == kind]
            self.assertEqual(len(got), 30)
            docs = [c['doc'] for c in got]
            self.assertLessEqual(max(docs.count(d) for d in set(docs)), 2)
        # the walk follows default_rng([7309, k]).permutation over the integer-sorted ids
        pool = sorted((i for i in items if i['kind'] == NG), key=lambda i: int(i['item'][1:]))
        first = pool[int(np.random.default_rng([7309, 1]).permutation(len(pool))[0])]
        self.assertIn(first['item'], {c['item'] for c in chosen})
        self.assertEqual(len(chosen), 60)

    def test_draw_refuses_fewer_than_30(self):
        paths = make_inputs(self.root / 'small', n_docs=10)
        with self.assertRaises(Refusal):
            gr.draw(gr.load_items(paths['sample'], paths['labels']))

    def test_ep46_document_in_sample_refuses(self):
        paths = make_inputs(self.root / 'ep46', ep46_doc='area/doc3.md')
        with self.assertRaises(Refusal):
            gr.freeze(self.root / 'o46', **{**paths, 'prompts': gr.PROMPTS_FILE})

    def test_comment_prompt_holds_neither_label_nor_kind(self):
        self.freeze()
        model = FakeModel(comment_reply)
        gr.comment(self.out, model=model, **self.paths)
        self.assertEqual(len(model.prompts), 60)
        template = gr.load_prompts()['comment_prompt']
        head, tail = template.split('{passage}')
        for p in model.prompts:
            self.assertTrue(p.startswith(head) and p.endswith(tail))
            for word in ('grounds_given', 'grounds_not_given', 'not_a_claim', 'critic', 'kind'):
                self.assertNotIn(word, p[len(head):len(p) - len(tail)])
            self.assertIn('>>> Invented claim', p)

    # --- failed attempts ---

    def run_one_comment(self, reply):
        self.freeze()
        model = FakeModel(comment_reply, {1: reply, 2: reply, 3: reply})
        gr.comment(self.out, model=model, **self.paths)
        return [r for r in gr.read_log(self.out / 'comment.jsonl') if r['event'] == 'failed']

    def test_failed_attempt_rules(self):
        long = 'A' + 'b' * 240 + '.'
        cases = {
            'not json': 'no object here',
            'wrong shape': json.dumps({'grounds': 'maybe', 'comment': 'One sentence.'}),
            'more than one sentence': json.dumps({'grounds': 'given', 'comment': 'One here. Two there.'}),
            'over length': json.dumps({'grounds': 'given', 'comment': long}),
            'no opening': json.dumps({'grounds': 'source', 'comment': 'See the cited report.'}),
        }
        for phrase, reply in cases.items():
            with self.subTest(phrase):
                self.out = self.root / phrase.replace(' ', '-')
                failed = self.run_one_comment(reply)
                self.assertEqual(len(failed), 1)
                self.assertEqual(failed[0]['failures'], [phrase] * 3)
                self.assertNotIn(reply, json.dumps(failed))

    def test_source_with_opening_and_fence_parses(self):
        text = f'{OPEN} named in the prior report.'
        self.assertEqual(gr.parse_comment('```json\n' + json.dumps({'grounds': 'source', 'comment': text}) + '\n```'),
                         (text, 'source'))
        self.assertEqual(gr.parse_judge('{"source": true}'), True)
        for bad in ('{"source": "yes"}', '[true]', 'true'):
            with self.assertRaises(gr.BadReply):
                gr.parse_judge(bad)

    def test_retry_then_success_counts_calls(self):
        self.freeze()
        model = FakeModel(comment_reply, {1: 'garbage'})
        got = gr.comment(self.out, model=model, **self.paths)
        self.assertEqual(got['calls'], 61)
        self.assertEqual(got['answered'], 60)
        first = next(r for r in gr.read_log(self.out / 'comment.jsonl') if r['event'] == 'comment')
        self.assertEqual((first['attempts'], first['failures']), (2, ['not json']))

    # --- freeze, refusal, resume ---

    def test_no_call_before_freeze(self):
        with self.assertRaises(Refusal):
            gr.comment(self.out, model=FakeModel(comment_reply), **self.paths)

    def test_second_freeze_refuses(self):
        self.freeze()
        with self.assertRaises(Refusal):
            self.freeze()

    def test_changed_prompt_refuses(self):
        self.freeze()
        data = json.loads(Path(gr.PROMPTS_FILE).read_text())
        data['judge_prompt'] = data['judge_prompt'].replace('Question', 'Ask')
        bad = self.root / 'p.json'
        bad.write_text(json.dumps(data))
        with self.assertRaises(Refusal):
            gr.judge(self.out, model=FakeModel(judge_reply), **{**self.paths, 'prompts': bad})

    def test_changed_input_refuses(self):
        self.freeze()
        with self.paths['labels'].open('a') as fh:
            fh.write('\n')
        with self.assertRaises(Refusal):
            gr.comment(self.out, model=FakeModel(comment_reply), **self.paths)

    def test_log_continues_and_reasks_nothing(self):
        self.freeze()
        err = tp.TrialProviderError('deepseek trial request failed')
        model = FakeModel(comment_reply, {5: err})
        with self.assertRaises(Refusal):
            gr.comment(self.out, model=model, **self.paths)
        log = gr.read_log(self.out / 'comment.jsonl')
        self.assertEqual(sum(r['event'] == 'comment' for r in log), 4)
        self.assertEqual(log[-1]['event'], 'stopped')
        second = FakeModel(comment_reply)
        got = gr.comment(self.out, model=second, **self.paths)
        self.assertEqual(len(second.prompts), 56)
        self.assertEqual(got['answered'], 60)
        self.assertEqual(got['calls'], 61)
        third = FakeModel(comment_reply)
        gr.comment(self.out, model=third, **self.paths)
        self.assertEqual(third.prompts, [])

    def test_cap_ends_the_pass_without_raising(self):
        self.freeze()
        always_bad = FakeModel(lambda p: 'garbage')
        got = gr.comment(self.out, model=always_bad, **self.paths, cap=10)
        self.assertEqual(got['calls'], 10)
        self.assertTrue(got['cap_reached'])

    def test_cap_is_shared_across_both_logs(self):
        self.freeze()
        gr.comment(self.out, model=FakeModel(comment_reply), **self.paths, cap=70)
        got = gr.judge(self.out, model=FakeModel(judge_reply), **self.paths, cap=70)
        self.assertEqual(got['answered'], 10)
        self.assertTrue(got['cap_reached'])

    def test_judge_never_sees_the_comment(self):
        self.freeze()
        gr.comment(self.out, model=FakeModel(lambda p: json.dumps(
            {'grounds': 'given', 'comment': 'Zebra marker support is stated.'})), **self.paths)
        model = FakeModel(judge_reply)
        gr.judge(self.out, model=model, **self.paths)
        self.assertEqual(len(model.prompts), 60)
        self.assertFalse(any('Zebra' in p or 'grounds_' in p for p in model.prompts))

    # --- readings ---

    def built(self, n, comm, judg, kinds=None, docs=None):
        """Built answers for ``read_figures``: items 0..n-1."""
        kinds = kinds or [NG if k % 2 else GG for k in range(n)]
        docs = docs or [k // 2 for k in range(n)]
        items = [{'item': f'u{k}', 'kind': kinds[k], 'doc': docs[k]} for k in range(n)]
        comments = {f'u{k}': {'grounds': g, 'comment': 'x' * (10 + k)} for k, g in enumerate(comm) if g}
        judges = {f'u{k}': {'source': s} for k, s in enumerate(judg) if s is not None}
        return gr.figures(items, comments, judges, draws=200)

    def test_reading_too_few_answered(self):
        got = self.built(60, ['source'] * 49 + [None] * 11, [True] * 60)
        self.assertEqual(got['reading'], gr.READINGS[1])

    def test_reading_still_one_message(self):
        got = self.built(60, ['not given'] * 48 + ['source'] * 12, [True] * 60)
        self.assertEqual(got['reading'], gr.READINGS[2])

    def test_reading_too_few_sourced(self):
        comm = ['source'] * 20 + ['given'] * 20 + ['not given'] * 20
        got = self.built(60, comm, [True] * 9 + [False] * 51)
        self.assertEqual(got['reading'], gr.READINGS[3])

    def test_reading_does_not_see_sources(self):
        comm = ['source'] * 20 + ['given'] * 20 + ['not given'] * 20
        judg = [True] * 11 + [False] * 9 + [True] * 9 + [False] * 31  # |J|=20, |J∩C|=11: 0.55
        got = self.built(60, comm, judg)
        self.assertAlmostEqual(got['share_of_J_in_C'], 11 / 20)
        self.assertEqual(got['reading'], gr.READINGS[4])
        empty_c = self.built(60, ['given'] * 30 + ['not given'] * 30, [True] * 20 + [False] * 40)
        self.assertEqual(empty_c['reading'], gr.READINGS[4])

    def test_reading_sorts_apart(self):
        comm = ['source'] * 20 + ['given'] * 20 + ['not given'] * 20
        judg = [True] * 18 + [False] * 2 + [True] * 2 + [False] * 38
        got = self.built(60, comm, judg)
        self.assertEqual((got['J'], got['C'], got['J_and_C']), (20, 20, 18))
        self.assertEqual(got['reading'], gr.READINGS[5])
        self.assertAlmostEqual(got['kappa'], (56 / 60 - (20 / 60 * 20 / 60 + 40 / 60 * 40 / 60))
                               / (1 - (20 / 60 * 20 / 60 + 40 / 60 * 40 / 60)))

    def test_interval_arithmetic(self):
        docs = sorted({'a', 'b', 'c'})
        j = {'a': (2, 2), 'b': (1, 2), 'c': (0, 0)}  # doc -> (|J∩C|, |J|)
        draws = np.random.default_rng(7309).integers(0, 3, size=(50, 3))
        vals, left = [], 0
        for row in draws:
            num = sum(j[docs[k]][0] for k in row)
            den = sum(j[docs[k]][1] for k in row)
            if den == 0:
                left += 1
            else:
                vals.append(num / den)
        got = gr.doc_interval(docs, [j[d][0] for d in docs], [j[d][1] for d in docs], draws=50)
        self.assertEqual(got['left_out'], left)
        self.assertEqual(got['interval'], [float(x) for x in np.quantile(vals, [0.025, 0.975])])

    def test_end_to_end_read(self):
        self.freeze()
        gr.comment(self.out, model=FakeModel(comment_reply), **self.paths)
        gr.judge(self.out, model=FakeModel(judge_reply), **self.paths)
        got = gr.read(self.out, **self.paths)
        self.assertEqual(got['A'], 60)
        self.assertEqual(got['reading'], gr.READINGS[2])
        self.assertTrue((self.out / 'results.json').exists())
        with self.assertRaises(Refusal):
            gr.read(self.out, **self.paths)


if __name__ == '__main__':
    unittest.main()
