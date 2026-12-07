"""PL-08 re-read of PL-07's items: synthetic data and stub readers only; no provider call."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments import placement_read as pr
from experiments import placement_reread as rr
from experiments import trial_provider as tp


class Stub:
    def __init__(self, answers, fail=0):
        self.answers, self.fail, self.prompts = answers, fail, []
        self.model_id, self.last_failure_meta, self.last_reply_meta = 'stub', None, None

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.prompts.append(prompt)
        if self.fail:
            self.fail -= 1
            raise tp.TrialProviderError('stub failure')
        if isinstance(self.answers, list):
            return self.answers.pop(0)
        return self.answers(prompt) if callable(self.answers) else self.answers


def item(name, group, doc, own_first=True, own='alpha beta gamma', other='delta epsilon zeta',
         sentence='alpha beta words', marked=None, first=False):
    return {'item': name, 'group': group, 'score': group[0], 'sentence_id': f'x.md:{name}', 'doc': doc, 'q': 1,
            'other_key': [0, 2], 'value': 0.3, 'best_is_nb': True, 'own_first': own_first, 'sentence': sentence,
            'own': own, 'other': other, 'marked': marked or '[...] ' + own, 'first': first}


def sample(n=40, docs=40):
    out, k = [], 0
    for g in pr.GROUPS:
        for j in range(n):
            out.append(item(f'p{k:03d}', g, j % docs, own_first=bool(j % 2)))
            k += 1
    return out


def letter(it, meaning):
    if meaning == 'cannot tell':
        return meaning
    return 'A' if (meaning == 'own') == it['own_first'] else 'B'


class TokenizerRuleTests(unittest.TestCase):
    def test_words(self):
        self.assertEqual(rr.words('The cat, x2y; 2024 naïve ab ABC_def!'), {'the', 'cat', 'naïve', 'abc', 'def'})
        self.assertEqual(rr.words('a1b2c3 12345'), set())

    def test_rule(self):
        self.assertEqual(rr.rule('alpha beta gamma', 'alpha beta', 'gamma'), 'own')
        self.assertEqual(rr.rule('alpha beta gamma', 'alpha', 'beta gamma'), 'other')
        self.assertEqual(rr.rule('alpha beta', 'alpha', 'beta'), 'cannot tell')
        self.assertEqual(rr.rule('a an 12', 'a an', 'xx'), 'cannot tell')

    def test_rule_with_no_stop_list(self):
        self.assertEqual(rr.rule('the and dog', 'the and', 'dog'), 'own')


class MarkerTests(unittest.TestCase):
    def test_marker_and_lookup(self):
        paras = [(0, 0, 'h', 'Other   text here.'), (0, 1, 'h', 'First one.  The   sentence here. Last one.')]
        own = pr.take_out('The sentence here.', paras[1][3])
        marked, first = rr.mark('The sentence here.', own, paras)
        self.assertEqual(marked, 'First one. [...] Last one.')
        self.assertFalse(first)
        own0 = pr.take_out('First one.', paras[1][3])
        self.assertEqual(rr.mark('First one.', own0, paras), ('[...] The sentence here. Last one.', True))

    def test_marker_stops(self):
        paras = [(0, 0, 'h', 'Same text. X y.'), (0, 1, 'h', 'Same text. X y.')]
        with self.assertRaises(SystemExit):
            rr.mark('X y.', 'Same text.', paras)
        with self.assertRaises(SystemExit):
            rr.mark('Q.', 'nothing', paras[:1])

    def test_marker_recheck_stops(self):
        with mock.patch.object(rr.pr, 'take_out', return_value='Same text.'):
            with self.assertRaises(SystemExit):
                rr.mark('Absent words.', 'Same text.', [(0, 0, 'h', 'Same text.')])


class PromptParseTests(unittest.TestCase):
    def test_prompt_blind_and_marked(self):
        it = item('p007', 'N/candidate', 3, own_first=False, marked='alpha [...] gamma')
        p = rr.prompt(it)
        for bad in ('p007', 'N/candidate', 'candidate', '0.3', 'x.md'):
            self.assertNotIn(bad, p)
        self.assertTrue(p.startswith(rr.INSTRUCTION))
        self.assertLess(p.index('delta epsilon'), p.index('alpha [...] gamma'))
        self.assertIn('\n\nSentence:\nalpha beta words\n\nA:\n', p)

    def test_parse(self):
        self.assertEqual(rr.parse('ANSWER: B\nreason\nANSWER: A'), 'A')
        self.assertEqual(rr.parse('think\n**ANSWER: B**'), 'B')
        self.assertEqual(rr.parse('> answer: cannot tell.'), 'cannot tell')
        self.assertEqual(rr.parse('`ANSWER: A`'), 'A')
        self.assertEqual(rr.parse('<think>ANSWER: B</think>\nANSWER: A'), 'A')
        self.assertIsNone(rr.parse('ANSWER: A\nANSWER: maybe'))
        self.assertIsNone(rr.parse('The answer is A'))
        self.assertIsNone(rr.parse('ANSWER: AB'))
        self.assertIsNone(rr.parse(''))


class FileTests(unittest.TestCase):
    def test_hash_stop(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'f'
            p.write_text('x')
            with self.assertRaises(SystemExit):
                rr.pinned(p, '0' * 64)

    def test_labels_count_stop(self):
        items = sample(4, 4)
        got = {}
        for it in items:
            for m in pr.MODELS:
                got[(it['item'], m)] = letter(it, 'own')
        with self.assertRaises(SystemExit):
            rr.check_counts(items, got)

    def _frozen(self, d):
        out = Path(d)
        for name in ('items.jsonl', 'development.jsonl'):
            (out / name).write_text(json.dumps(item('d000', 'development', 0)) + '\n')
        (out / 'check.json').write_text('{}')
        return out

    def test_freeze_once_and_hash_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._frozen(d)
            rr.freeze(out)
            with self.assertRaises(SystemExit):
                rr.freeze(out)
            rr.check_frozen(out)
            with mock.patch.object(rr, 'PROMPT_SHA256', 'changed'):
                with self.assertRaises(SystemExit):
                    rr.check_frozen(out)
            with mock.patch.object(rr, '_module_sha', return_value='other'):
                with self.assertRaises(SystemExit):
                    rr.label(out, models={})
                with self.assertRaises(SystemExit):
                    rr.report(out, pl07=out)


class ReadTests(unittest.TestCase):
    def test_smoke_stops_under_seven(self):
        dev = [item(f'd{j:03d}', 'development', j) for j in range(8)]
        with tempfile.TemporaryDirectory() as d:
            good = Stub('ANSWER: A')
            bad = Stub(['ANSWER: A'] * 6 + ['nope'] * 20)
            sm = rr.smoke(dev, {'minimax': good, 'deepseek': bad}, Path(d) / 's.jsonl', 'h')
            self.assertFalse(sm['passed'])
            self.assertEqual(sm['parsed'], {'minimax': 8, 'deepseek': 6})
            self.assertLessEqual(sm['attempts'], 24)

    def test_smoke_passes_at_seven(self):
        dev = [item(f'd{j:03d}', 'development', j) for j in range(8)]
        with tempfile.TemporaryDirectory() as d:
            sm = rr.smoke(dev, {'minimax': Stub('ANSWER: B'), 'deepseek': Stub(['x', 'x', 'x'] + ['ANSWER: A'] * 7)},
                          Path(d) / 's.jsonl', 'h')
            self.assertTrue(sm['passed'])

    def test_cap_and_retries(self):
        items = sample(5, 5)
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'l.jsonl'
            st = rr.read_items(items, {'minimax': Stub('no'), 'deepseek': Stub('no')}, log, 'h', 10, backoff=0)
            self.assertTrue(st['stopped_at_cap'])
            self.assertEqual(st['attempts'], 10)
            st = rr.read_items(items, {'minimax': Stub('ANSWER: A'), 'deepseek': Stub('ANSWER: A', fail=1)}, log,
                               'h', 10, backoff=0)
            self.assertEqual(st['new_attempts'], 0)
            st = rr.read_items(items[:2], {'minimax': Stub('ANSWER: A'), 'deepseek': Stub('ANSWER: A', fail=1)},
                               Path(d) / 'm.jsonl', 'h', 100, backoff=0)
            self.assertEqual((st['attempts'], st['answered']), (5, 4))


class DecideTests(unittest.TestCase):
    def r(self, lo1, c1, lo2, c2):
        return {'minimax': {'lo': lo1, 'cand_rate': c1}, 'deepseek': {'lo': lo2, 'cand_rate': c2}}

    def test_branches(self):
        ok = {'minimax': 0.0, 'deepseek': 0.0}
        d = lambda rd, n=60, un=ok, dr=0: rr.decide(rd, n, 60, un, dr)['reading']
        self.assertEqual(d(self.r(.1, .25, .1, .3)), 'careful readers agree with the list')
        self.assertEqual(d(self.r(.1, .24, .1, .3)), 'careful readers agree weakly')
        self.assertEqual(d(self.r(0.0, .5, .1, .3)), 'the agreement does not survive a careful reader')
        self.assertEqual(d(self.r(-.1, .5, .1, .3)), 'the agreement does not survive a careful reader')
        self.assertEqual(d(self.r(.1, .5, .1, .5), n=29), 'cannot tell at this size')
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.16, 'deepseek': 0}), 'instrument unsteady')
        self.assertEqual(d(self.r(.1, .5, .1, .5), un={'minimax': 0.15, 'deepseek': 0}),
                         'careful readers agree with the list')
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=101), 'cannot tell at this size')
        self.assertEqual(d(self.r(.1, .5, .1, .5), dr=100), 'careful readers agree with the list')
        self.assertEqual(rr.decide(self.r(.1, .5, .1, .5), 60, 60, ok, 0)['label'], rr.LABEL)

    def test_word_reading(self):
        self.assertEqual(rr.word_reading([0.01, 0.2], 0.25), 'words alone give the contrast')
        self.assertEqual(rr.word_reading([0.0, 0.2], 0.5), 'words alone do not give the contrast')
        self.assertEqual(rr.word_reading([0.1, 0.2], 0.24), 'words alone do not give the contrast')
        self.assertEqual(rr.word_reading(None, 0.5), 'cannot tell at this size')


class SummaryTests(unittest.TestCase):
    def test_beyond_words_small_stratum_cannot_tell(self):
        items = sample(40, 40)
        # sentence shares its words with own -> rule says own for all; stratum is everything (40/40)
        got = {(it['item'], m): letter(it, 'other' if 'candidate' in it['group'] else 'own')
               for it in items for m in pr.MODELS}
        res = rr.summarise(items, got, got, n_docs=40)
        bw = res['beyond_words']['not_other']['arm2/minimax']['N']
        self.assertIsNotNone(bw['difference']['ci95'])
        self.assertEqual(res['scores']['N']['reading'], 'careful readers agree with the list')
        self.assertEqual(res['scores']['N']['word_rule']['reading'], 'words alone do not give the contrast')
        comp = res['beyond_words']['other']['arm2/minimax']['N']
        self.assertEqual(comp['difference'], 'cannot tell at this size')
        small = items[:29] + items[40:]
        res = rr.summarise(small, got, got, n_docs=40)
        self.assertEqual(res['beyond_words']['not_other']['pl07/minimax']['N']['difference'],
                         'cannot tell at this size')
        self.assertEqual(res['scores']['N']['reading'], 'cannot tell at this size')

    def test_unsteady_hides_reading(self):
        items = sample(40, 40)
        got = {(it['item'], m): letter(it, 'other' if 'candidate' in it['group'] else 'own')
               for it in items for m in pr.MODELS}
        arm2 = {k: v for k, v in got.items() if not (k[1] == 'deepseek' and int(k[0][1:]) < 7)}
        res = rr.summarise(items, got, arm2, n_docs=40)
        self.assertEqual(res['scores']['N']['reading'], 'instrument unsteady')
        self.assertNotIn('readers', res['scores']['N'])


if __name__ == '__main__':
    unittest.main()
