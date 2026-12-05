"""EP-22 frame version 3. Every fixture is LLM-built synthetic text, never corpus text."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments import epistemic_corpus as ec
from experiments import epistemic_frame as ef
from experiments import epistemic_frame_v3 as f3

KNOWN = set('the old pump moved water slowly past a wooden gate and into green field while crew watched from '
            'low wall was open then closed of on it is had been rest'.split())

DOC = r"""# Intro

The old pump moved water slowly past the wooden gate. The old pump moved water slowly past the wooden gate.

The crew paid \$5 for the gate \[see the long note\] in the spring.

The crew opened the

Figure 4. The old gate.

wooden gate beside the old pump at noon.

- The crew closed the wooden gate again in the evening.

He called it “the old gate.”3 The crew liked the wooden gate better than the metal one.

| gate | 4 |

The old wooden gate was then
moved past the green field by the crew.

The crew found:

the rest of the crew was in the green field beside the old pump.

# References

Smith, J. A long history of wooden gates and old pumps. North Press.
"""
OTHER = ('# Notes\n\nThe zorbing vintle moved water past the old gate.\n\nThe zorbing vintle was closed. '
         'A zorbing vintle is old. The vintle pump was open.\n')
# a rare-word sentence: dropped alone, kept by version 2 as soon as another document repeats its words
RARE = '# Intro\n\nThe zorbing vintle moved water past the old gate.\n'


class RuleTests(unittest.TestCase):
    def reason(self, text, known=None):
        return f3.v3_reason(text, KNOWN | set(ef.words(text.lower())) if known is None else known)

    def test_lower_case_start_with_its_own_main_clause_is_kept(self):
        for text in ('the rest of the crew was in the green field beside the pump.',
                     'pump water must never reach the green field beside the wall;',
                     'he old pump had been closed by the crew before the evening.'):
            self.assertEqual(ef.v2_reason(text, set(ef.words(text.lower()))), 'fragment')
            self.assertIsNone(self.reason(text), text)

    def test_lower_case_tails_are_still_dropped(self):
        for text in ('moved past the green field beside the old wooden gate.',  # no auxiliary
                     'the gate which was closed by the crew in the evening.',  # the verb is in a relative clause
                     'was closed by the crew before the evening of the test.',  # no subject
                     'the old pump was standing beside the green field and the',  # no end
                     'the gate beside the old pump near the green field was open.'):  # cue too late
            self.assertEqual(self.reason(text), 'fragment', text)

    def test_kept_lower_case_start_must_still_pass_the_ocr_rule(self):
        self.assertEqual(self.reason('the pmup was mvoed slwoly past the wodeen gate by the crew.', KNOWN), 'ocr')

    def test_ocr_rule_is_the_version_2_rule(self):
        for text in ('The old pmup mvoed watre slowly past the wooden gate.',
                     'The old pump moved water slowly past the wooden gate.'):
            self.assertEqual(self.reason(text, KNOWN), ef.v2_reason(text, KNOWN))

    def test_short_lead_ins_and_labels_are_dropped(self):
        for text, reason in (('The crew found:', 'short_lead_in'), ('It is the following:', 'short_lead_in'),
                             ('Limits of the old pump.', 'short_label'), ('Decision on the gate;', 'short_label')):
            self.assertIsNone(ef.v2_reason(text, set(ef.words(text.lower()))), text)
            self.assertEqual(self.reason(text), reason, text)

    def test_short_assertions_and_directives_stay(self):
        for text in ('Close the valve first.', 'The pump failed.', 'All crews were safe.', 'Most of them came late.',
                     'Some of the gates were open.', 'Old pumps leak often.', 'We speak of it here.'):
            self.assertIsNone(self.reason(text), text)

    def test_the_new_short_rules_stop_at_40_characters(self):
        self.assertIsNone(self.reason('The crew found the following three old gates:'))


class BuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.words = self.root / 'words.txt'
        known = KNOWN | set(ef.words(DOC.lower()))
        self.words.write_text('\n'.join(sorted(known)) + '\n', encoding='utf-8')

    def add(self, name, text, corpus='in'):
        path = self.root / corpus / 'area' / name / 'paper.md'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')

    def build(self, out='out', **kw):
        stats = f3.build(self.root / 'in', self.root / out, kw.pop('words', self.words), **kw)
        return (self.root / out / 'frame.jsonl').read_text(encoding='utf-8').splitlines(), stats

    @staticmethod
    def of(lines, name):
        return [line for line in lines if f'/{name}/' in json.loads(line)['doc_id']]

    def test_adding_a_document_leaves_the_other_frames_byte_identical(self):
        self.add('a', DOC), self.add('b', RARE)
        before = self.build('one')[0]
        ef.build(self.root / 'in', self.root / 'v2-one', 'v2')
        self.add('c', OTHER)
        after = self.build('two')[0]
        ef.build(self.root / 'in', self.root / 'v2-two', 'v2')
        for name in ('a', 'b'):
            self.assertEqual(self.of(before, name), self.of(after, name))
            self.assertEqual((self.root / f'one/converted/area/{name}/paper.md').read_bytes(),
                             (self.root / f'two/converted/area/{name}/paper.md').read_bytes())
        self.assertTrue(self.of(after, 'a'))
        old, new = ((self.root / v / 'frame.jsonl').read_text(encoding='utf-8').splitlines()
                    for v in ('v2-one', 'v2-two'))
        self.assertNotEqual(self.of(old, 'b'), self.of(new, 'b'))  # the fault of version 2

    def test_a_build_without_the_word_list_is_refused(self):
        self.add('a', DOC)
        empty = self.root / 'empty.txt'
        empty.write_text('\n')
        for words in (None, self.root / 'missing.txt', empty):
            with self.assertRaises((ValueError, OSError)):
                self.build(words=words)
        with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
            f3.main(['build', '--converted', str(self.root / 'in'), '--out', str(self.root / 'out')])
        self.assertFalse((self.root / 'out').exists())

    def test_a_term_repeated_in_its_own_document_is_known(self):
        self.add('c', OTHER)
        text = 'The zorbing vintle moved water past the old gate.'
        self.assertEqual(f3.v3_reason(text, KNOWN), 'ocr')
        self.assertIn(text, [json.loads(line)['text'] for line in self.build()[0]])
        self.add('c', RARE)  # once only: still unknown
        self.assertEqual(self.build()[0], [])

    def test_counts_lead_from_the_unchanged_source_to_the_kept_sentences(self):
        self.add('a', DOC), self.add('b', RARE)
        lines, stats = self.build()
        for doc_id, d in stats['documents'].items():
            source = f3.document_sentences(doc_id, (self.root / 'in' / doc_id).read_text(), {})
            self.assertEqual(d['source_sentences'], len(source))
            self.assertEqual(d['source_sentences'] + sum(s['cuts'] - s['joins'] for s in d['steps'].values()),
                             sum(d['dropped'].values()) + d['kept'])
            self.assertEqual(d['kept'], len(self.of(lines, doc_id.split('/')[1])))
        a = stats['documents']['area/a/paper.md']
        self.assertEqual(a['steps']['line_break'], {'cuts': 0, 'joins': 0})  # the splitter cuts there itself
        self.assertEqual(a['steps']['paragraph_join'], {'cuts': 0, 'joins': 2})
        self.assertEqual(a['steps']['merged_split']['cuts'], 1)
        self.assertEqual(a['dropped']['duplicate'], 1)
        for cause in ('caption', 'table', 'reference_section', 'short_lead_in'):
            self.assertIn(cause, a['dropped'])
        self.assertEqual(stats['kept'], sum(d['kept'] for d in stats['documents'].values()))

    def test_a_lost_sentence_stops_the_build(self):
        self.add('a', DOC)
        real = ef._rows
        with mock.patch.object(ef, '_rows', lambda *a: real(*a)[1:]), self.assertRaisesRegex(RuntimeError, 'add up'):
            self.build()

    def test_kept_sentences_changed_by_cleaning_are_counted(self):
        self.add('a', DOC)
        # characters: the escaped line and the list item; boundaries: two joins (across the caption, across a
        # line break) and the two halves of the cut at the citation number
        self.assertEqual(self.build()[1]['kept_changed'], {'characters': 2, 'boundaries': 4})

    def test_cleaned_documents_and_line_drops_are_those_of_version_2(self):
        got = f3.clean_document(DOC)
        cleaned, drops, _ = ef.clean_document(DOC)
        self.assertEqual((got[0], +got[1]), (cleaned, +drops))

    def test_build_record_follows_code_word_list_inputs_and_sources(self):
        self.add('a', DOC)
        bounds, boiler = self.root / 'bounds.json', self.root / 'boiler.json'
        bounds.write_text('{}'), boiler.write_text('{"flags": []}')
        _, stats = self.build(bounds=bounds, boilerplate=boiler)
        self.assertEqual(stats['rules'], 'v3')
        self.assertEqual(stats['code_sha256'], ef.sha256(f3.__file__))
        self.assertEqual(stats['frame_sha256'], ef.sha256(self.root / 'out' / 'frame.jsonl'))
        self.assertEqual(stats['inputs_sha256'], {'words': ef.sha256(self.words), 'bounds': ef.sha256(bounds),
                                                  'boilerplate': ef.sha256(boiler)})
        root = Path(__file__).resolve().parents[1]
        for name in ('experiments/epistemic_frame.py', 'service/segment.py', 'experiments/annotation_sample.py'):
            self.assertEqual(stats['files_sha256'][name], ef.sha256(root / name))
            edited = self.root / 'edited.py'
            edited.write_text((root / name).read_text() + '\n# changed\n')
            with mock.patch.dict(f3.CODE, {name: edited}):
                self.assertNotEqual(self.build()[1]['files_sha256'], stats['files_sha256'])
        self.words.write_text(self.words.read_text() + 'zorbing\n')
        self.assertNotEqual(self.build()[1]['inputs_sha256']['words'], stats['inputs_sha256']['words'])
        self.assertEqual(self.build()[1]['sources_sha256'], stats['sources_sha256'])
        self.add('a', DOC + '\n')
        self.assertNotEqual(self.build()[1]['sources_sha256'], stats['sources_sha256'])

    def test_word_list_command_writes_a_list_once(self):
        for name in 'abc':
            self.add(name, RARE)
        out = self.root / 'list.txt'
        f3.write_words(self.root / 'in', out)
        self.assertEqual(f3.read_words(out), {'intro', *ef.words(RARE.split('\n\n')[1].lower())})
        with self.assertRaises(FileExistsError):
            f3.write_words(self.root / 'in', out)

    def test_units_and_compare_against_version_2(self):
        self.add('a', DOC), self.add('b', RARE), self.add('c', OTHER)
        new, old = self.root / 'out', self.root / 'v2'
        lines, _ = self.build()
        ef.build(self.root / 'in', old, 'v2')
        for d in (old, new):
            ec.build_units(d / 'frame.jsonl', d / 'converted', d / 'units')
        got = f3.compare(old, new)
        texts = [{json.loads(x)['text'] for x in (d / 'frame.jsonl').read_text().splitlines()} for d in (old, new)]
        self.assertEqual(got['kept']['v3'], len(lines))
        self.assertEqual(got['kept']['both'] + got['kept']['only_v3'], len(lines))
        self.assertEqual(got['kept']['both'] + got['kept']['only_v2'], got['kept']['v2'])
        units = f3.compare_units(old / 'units', new / 'units')
        self.assertEqual(set(units), {'sentence', 'window2', 'window3'})
        self.assertEqual(units['sentence']['distinct_new_texts'], len(texts[1] - texts[0]))

    def test_unit_texts_are_compared_across_documents(self):
        for d, doc in (('x', 'p'), ('y', 'q')):
            (self.root / d).mkdir()
            for kind in f3.UNIT_TYPES:
                (self.root / d / f'units-{kind}.jsonl').write_text(json.dumps({'doc_id': doc, 'text': 'Same.'}) + '\n')
        self.assertEqual(f3.compare_units(self.root / 'x', self.root / 'y')['sentence'],
                         {'units': 1, 'without_equal_text': 0, 'distinct_new_texts': 0})


if __name__ == '__main__':
    unittest.main()
