"""DE-07 builder: synthetic files only (invented text, temp folders); no corpus, no network, no model."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from service import demo_placement as dp
from service import review_placement as rp
from service.review_calibration import Refusal

WORDS = ['amber', 'basalt', 'cedar', 'delta', 'ember', 'fjord', 'granite', 'harbour', 'island', 'juniper', 'kelp',
         'lagoon', 'meadow', 'nettle', 'orchard', 'pebble', 'quarry', 'reed', 'spruce', 'tundra']


def sentence(doc, p, i):
    """An invented sentence of 10 words, unique per (doc, paragraph, sentence)."""
    w = [WORDS[(p * 7 + i * 3 + k + doc) % len(WORDS)] for k in range(6)]
    return f'Invented{doc}x{p}x{i} {w[0]} {w[1]} {w[2]} near the {w[3]} {w[4]} {w[5]}.'


def document(doc, paragraphs=6, size=5):
    """Markdown with a heading and ``paragraphs`` eligible paragraphs (50 words each); their sentences."""
    sents = [[sentence(doc, p, i) for i in range(size)] for p in range(paragraphs)]
    md = '# Invented heading\n\n' + '\n\n'.join(' '.join(s) for s in sents) + '\n'
    return md, sents


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class World:
    """A temp corpus: converted reports, a frame, a candidate file and two freezes."""

    def __init__(self, root, docs=4, size=5):
        self.root = Path(root)
        self.conv = self.root / 'converted'
        self.docs, self.sents = [], {}
        frame = []
        for d in range(docs):
            doc_id = f'field/report-{d}/paper.md'
            md, sents = document(d, size=size)
            (self.conv / f'field/report-{d}').mkdir(parents=True)
            (self.conv / doc_id).write_text(md, encoding='utf-8')
            self.docs.append(doc_id)
            self.sents[doc_id] = sents
            for p, ss in enumerate(sents):
                for i, s in enumerate(ss):
                    frame.append({'doc_id': doc_id, 'sentence_id': f'{doc_id}:{p:02d}{i:02d}', 'text': s})
        self.frame = self.root / 'frame.jsonl'
        self.frame.write_text(''.join(json.dumps(r) + '\n' for r in frame), encoding='utf-8')
        self.rows = []
        self.freeze2 = self.root / 'freeze2.json'
        self.freeze1 = self.root / 'freeze1.json'
        key = lambda d: hashlib.sha256(d.encode('utf-8')).hexdigest()
        # freeze order: doc 0 (the OP-01 page report), doc 1 (the first freeze's report), doc 2, doc 3
        self.write_freeze(self.freeze2, [key(d) for d in self.docs], key(self.docs[0]))
        self.write_freeze(self.freeze1, [key(self.docs[1])], key(self.docs[1]))

    @staticmethod
    def write_freeze(path, keys, report):
        path.write_text(json.dumps({'candidates': [{'doc_key': k} for k in keys], 'report': {'doc_key': report}}),
                        encoding='utf-8')

    def cand(self, d, p, i, misfit, other):
        """A candidate row: sentence ``i`` of paragraph ``p`` pointing at source paragraph ``other`` (headings are not paragraphs)."""
        doc_id = self.docs[d]
        self.rows.append({'sentence_id': f'{doc_id}:{p:02d}{i:02d}', 'doc_index': d, 'misfit': misfit,
                          'neighbour': ['sec', other], 'eligible_host': True})

    def inputs(self):
        cand = self.root / 'candidates.jsonl'
        cand.write_text(''.join(json.dumps(r) + '\n' for r in self.rows), encoding='utf-8')
        return {'candidates': (cand, sha(cand)), 'frame': (self.frame, sha(self.frame)),
                'freeze': (self.freeze2, sha(self.freeze2)), 'first_freeze': (self.freeze1, sha(self.freeze1))}

    def build(self, out=None):
        inputs = self.inputs()
        with mock.patch.object(rp, 'CONVERTED', self.conv):
            return dp.build(out or self.root / 'out', inputs=inputs)


class ReportRule(unittest.TestCase):
    def test_skips_both_op01_reports_and_counts_the_passed_over(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for d in (0, 1, 3):  # the two OP-01 reports have plenty; doc 2 has two; doc 3 has three
                for p in range(3):
                    w.cand(d, p, 1, 0.5 - p / 10, p + 1)
            w.cand(2, 0, 1, 0.4, 1)
            w.cand(2, 1, 1, 0.3, 2)
            rec = w.build()
            self.assertEqual(rec['report'], w.docs[3])
            reasons = [p['reason'] for p in rec['passed_over']]
            self.assertEqual(reasons, ['the OP-01 page report', "the first freeze's report",
                                       'fewer than 3 showable suggestions (2)'])
            self.assertEqual(len(rec['items']), 3)

    def test_blocked_when_no_report_has_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            w.cand(2, 0, 1, 0.4, 1)
            w.cand(3, 0, 1, 0.4, 1)
            with self.assertRaisesRegex(Refusal, 'no candidate report has 3 showable'):
                w.build()


class Showable(unittest.TestCase):
    def test_sentence_found_twice_or_not_at_all_is_dropped_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p in range(5):
                w.cand(2, p, 1, 0.5 - p / 10, p + 1)
            doc = w.docs[2]
            md = (w.conv / doc).read_text(encoding='utf-8')
            twice, gone = w.sents[doc][0][1], w.sents[doc][1][1]
            md = md.replace(gone, gone.replace('near the', 'close to the'))
            md += '\n' + twice + '\n'
            (w.conv / doc).write_text(md, encoding='utf-8')
            rec = w.build()
            self.assertEqual(rec['report'], doc)
            self.assertEqual(rec['counts']['dropped'], {'sentence found more than once in the Markdown': 1,
                                                       'sentence not found in the Markdown': 1})
            self.assertEqual((len(rec['items']), rec['counts']['shown'], rec['counts']['candidate_rows']), (3, 3, 5))

    def test_frozen_filters_drop_and_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p in range(4):
                w.cand(2, p, 1, 0.5 - p / 10, p + 1)
            doc = w.docs[2]
            md = (w.conv / doc).read_text(encoding='utf-8')
            (w.conv / doc).write_text(md + '\nToo short to pass.\n', encoding='utf-8')
            w.cand(2, 0, 2, 0.05, 6)  # source paragraph 6, the short one: fails eligible_flags
            rec = w.build()
            self.assertEqual(rec['counts']['dropped'], {'other paragraph fails eligible_flags': 1})
            self.assertEqual(rec['counts']['candidate_rows'], 5)
            self.assertEqual(rec['counts']['found'], 4)
            self.assertEqual(rec['counts']['shown'], 4)

    def test_own_paragraph_failing_eligible_flags_is_dropped_and_counted_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p, other in ((0, 1), (1, 2), (2, 1)):
                w.cand(2, p, 1, 0.5 - p / 10, other)
            doc = w.docs[2]
            md = (w.conv / doc).read_text(encoding='utf-8')
            last = w.sents[doc][3][-1]
            # paragraph 3 now ends without sentence punctuation, so paragraph 4 fails eligible_flags' guard
            (w.conv / doc).write_text(md.replace(last, last + ' and then some words without a stop'), encoding='utf-8')
            w.cand(2, 4, 1, 0.45, 5)   # own paragraph 4 fails; the other (5) passes
            w.cand(2, 4, 2, 0.44, 4)   # the other (4) fails too: the earlier reason is the one counted
            rec = w.build()
            self.assertEqual(rec['counts']['dropped'], {'own paragraph fails eligible_flags': 1,
                                                       'other paragraph fails eligible_flags': 1})
            self.assertEqual(rec['counts']['shown'], 3)
            self.assertNotIn(4, [it['sentence']['paragraph'] for it in rec['items']])

    def test_offsets_point_at_the_sentence_and_the_other_first_sentence(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p in range(3):
                w.cand(2, p, 2, 0.5 - p / 10, p + 1)
            rec = w.build()
            md = (Path(tmp) / 'out' / dp.REPORT_NAME).read_text(encoding='utf-8')
            for it, p in zip(rec['items'], range(3)):
                s = w.sents[w.docs[2]]
                self.assertEqual(md[it['sentence']['start']:it['sentence']['end']], s[p][2])
                self.assertEqual(md[it['other']['start']:it['other']['end']], s[p + 1][0])
                self.assertEqual((it['sentence']['paragraph'], it['other']['paragraph']), (p, p + 1))

    def test_offsets_are_utf16_units(self):
        self.assertEqual(dp.utf16('a\U0001d465b', 2), 3)
        self.assertEqual(dp.utf16('abc', 2), 2)


class CapAndOrder(unittest.TestCase):
    def test_at_most_10_strongest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp, size=5)
            scores = [0.11, 0.93, 0.42, 0.57, 0.38, 0.71, 0.25, 0.66, 0.84, 0.19, 0.5, 0.31]
            k = 0
            for p in range(4):
                for i in range(3):
                    w.cand(2, p, i, scores[k], p + 1)
                    k += 1
            rec = w.build()
            got = [it['score'] for it in rec['items']]
            self.assertEqual(got, sorted(scores, reverse=True)[:10])
            self.assertEqual(rec['counts']['found'], 12)
            self.assertEqual(rec['counts']['shown'], 10)
            self.assertEqual(rec['counts']['over_cap'], 2)


class Hashes(unittest.TestCase):
    def test_a_changed_input_stops_the_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p in range(3):
                w.cand(2, p, 1, 0.5, p + 1)
            inputs = w.inputs()
            for name in inputs:
                bad = dict(inputs)
                bad[name] = (inputs[name][0], '0' * 64)
                with mock.patch.object(rp, 'CONVERTED', w.conv), \
                        self.assertRaisesRegex(Refusal, f'input {name} differs from its pinned sha256'):
                    dp.build(Path(tmp) / f'out-{name}', inputs=bad)
                self.assertFalse((Path(tmp) / f'out-{name}').exists())

    def test_pins_are_the_row_s(self):
        self.assertEqual(dp.INPUTS['candidates'][1], '830f2dedcc2c13fe923b94a393557fecbe4befdad635127228f6d17ef895f4da')
        self.assertEqual(dp.INPUTS['frame'][1], rp.INPUTS['frame'][1])
        self.assertEqual(dp.INPUTS['freeze'][1], 'e97dea3e94b043a55d4961aa1da9bc1970c684128405ffc555b97d36e5453832')
        self.assertEqual(dp.INPUTS['first_freeze'][1],
                         '5008f4e5a1b9dcaeb581cfbb8b69ca6ee9c644a9610f413be4c6334e0b7246a9')


class Sidecar(unittest.TestCase):
    def test_the_sidecar_validates_and_carries_the_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p in range(3):
                w.cand(2, p, 1, 0.5 - p / 10, p + 1)
            w.build()
            out = Path(tmp) / 'out'
            side = json.loads((out / dp.SIDECAR_NAME).read_text(encoding='utf-8'))
            md = (out / dp.REPORT_NAME).read_text(encoding='utf-8')
            self.assertEqual(md, (w.conv / w.docs[2]).read_text(encoding='utf-8'))
            dp.validate(side, md)
            self.assertEqual(side['list'], 'N')
            self.assertEqual(side['wording']['label'], 'machine suggestion')
            self.assertIn(dp.QUOTE, side['wording']['limits'])
            self.assertEqual(set(side['inputs_sha256']), {'candidates', 'frame', 'freeze', 'first_freeze'})
            self.assertIn('commit', side['code'])
            self.assertEqual(side['report_sha256'], sha(out / dp.REPORT_NAME))
            for it in side['items']:
                self.assertEqual(set(it), {'list', 'score', 'sentence', 'other'})

    def test_validate_refuses_bad_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p in range(3):
                w.cand(2, p, 1, 0.5 - p / 10, p + 1)
            w.build()
            out = Path(tmp) / 'out'
            good = json.loads((out / dp.SIDECAR_NAME).read_text(encoding='utf-8'))
            md = (out / dp.REPORT_NAME).read_text(encoding='utf-8')
            for change in (lambda s: s['items'].reverse(),
                           lambda s: s['items'][0]['sentence'].update(end=len(md) + 5),
                           lambda s: s['wording'].update(label='suggestion'),
                           lambda s: s['wording'].update(limits=s['wording']['limits'] + ' It should move.'),
                           lambda s: s.update(items=s['items'] * 4)):
                bad = json.loads(json.dumps(good))
                change(bad)
                with self.assertRaises(Refusal):
                    dp.validate(bad, md)

    def test_wording_has_the_three_statements_and_no_forbidden_word(self):
        text = dp.LIMITS.lower()
        for part in ('sentence vectors', 'no person has judged', 'many will be wrong'):
            self.assertIn(part, text)
        for bad in ('misplaced', 'error', 'should'):
            self.assertNotIn(bad, text)
        self.assertTrue(dp.LIMITS.endswith(dp.QUOTE))

    def test_the_page_wording_says_the_rule_and_not_neighbouring(self):
        own = dp.LIMITS.replace(dp.QUOTE, '')
        self.assertNotIn('neighbour', own.lower())
        self.assertNotIn('neighbour', dp.QUOTE.lower())
        self.assertIn(dp.RULE, own)
        self.assertIn('A suggestion may be no more than words shared with the other paragraph.', own)
        self.assertEqual(dp.ROW, 'DE-08')
        self.assertEqual(dp.OUT.name, 'demo-r313-b')

    def test_refuses_an_existing_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = World(tmp)
            for p in range(3):
                w.cand(2, p, 1, 0.5 - p / 10, p + 1)
            w.build()
            with self.assertRaisesRegex(Refusal, 'exists'):
                w.build()


if __name__ == '__main__':
    unittest.main()
