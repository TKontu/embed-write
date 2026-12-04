"""EP-10 frame builder. Every fixture is LLM-built synthetic text, never corpus text."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments import epistemic_frame as ef
from experiments import epistemic_corpus as ec

VOCAB = set('the old pump moved water slowly past a wooden gate and into green field while crew watched '
            'from low wall'.split())


def v1(text, vocab=None):
    return ef.v1_reason(text, VOCAB | set(ef.words(text.lower())) if vocab is None else vocab)


class V1RuleTests(unittest.TestCase):
    def test_clean_sentence_is_kept(self):
        self.assertIsNone(v1('The old pump moved water slowly past the wooden gate.'))

    def test_each_rule_has_a_positive_and_a_near_negative(self):
        cases = {
            'short': ('Close the valve before the test starts.', 'Close the valve before the tests begin now.'),
            'table': ('| the old pump | moved water slowly | past the gate |',
                      'The old pump, moved slowly, went past the wooden gate.'),
            'url': ('The manual is kept at https://example.org/pump for readers.',
                    'The manual is kept at the example office for readers.'),
            'contents': ('The old pump and the wooden gate ........ see below',
                         'The old pump and the wooden gate ... see below there'),
            'reference': ('12 Pump Office Yearly Review, Northern Branch, March 4, 1999.',
                          'The Pump Office Yearly Review, Northern Branch, was late.'),
            'footnote': ('12 The yearly review is written by the northern office.',
                         '12.4 The yearly review is written by the northern office.'),
            'caption': ('Figure 4 The old pump beside the wooden gate in winter',
                        'Figures of this kind were drawn beside the wooden gate.'),
            'nonalpha': ('x = 12 + 14 - 16 * 18 / 20 + 22 - 24 + 26 - 28 + 30',
                         'The old pump moved 14 litres of water in 12 minutes.'),
            'fragment': ('and then the old pump moved water past the gate.',
                         'And then the old pump moved water past the gate.'),
            'caps': ('THE OLD PUMP MOVED WATER PAST THE WOODEN GATE.',
                     'THE OLD PUMP moved water past the wooden gate.'),
            'list': ('JAN - The office asked for another pump test.',
                     'In January the office asked for another pump test.'),
        }
        for reason, (hit, miss) in cases.items():
            with self.subTest(reason):
                self.assertEqual(v1(hit), reason)
                self.assertIsNone(v1(miss))

    def test_ocr_needs_more_than_15_percent_unknown_words_and_ignores_acronyms(self):
        self.assertEqual(v1('The old pmup mvoed watre slowly past the wooden gate.', VOCAB), 'ocr')
        self.assertIsNone(v1('The old XQZ pump moved water slowly past the wooden gate.', VOCAB))

    def test_lettered_label_without_a_finite_verb_is_a_caption(self):
        self.assertEqual(v1('(a) the wooden gate beside the old pump in winter;'), 'caption')
        self.assertIsNone(v1('(a) The wooden gate was beside the old pump in winter.'))


class V2BlockTests(unittest.TestCase):
    def clean(self, *lines):
        blocks = ef.clean_blocks([(None, 0, line) for line in lines])
        return [b.text for b in blocks if not b.reason], [b.reason for b in blocks if b.reason]

    def test_unescape_keeps_the_character(self):
        self.assertEqual(ef.unescape(r'The gate \[see 4\] cost \$5 and a\_b \\\*x.'),
                         'The gate [see 4] cost $5 and a_b *x.')
        self.assertEqual(ef.unescape('No escape here.'), 'No escape here.')

    def test_unescape_takes_one_level_inside_math(self):
        self.assertEqual(ef.unescape(r'Here $\\alpha \_ { 1 }$ is \[4\].'), r'Here $\alpha _ { 1 }$ is [4].')

    def test_table_rows_and_equation_lines_are_dropped(self):
        kept, dropped = self.clean('| gate | 4 |', '| --- | --- |', '$$', r'x = \frac { 1 } { 2 }', '$$',
                                   '$ a + b $', 'The pump is old.', 'P(a | b) is the share we want here.')
        self.assertEqual(kept, ['The pump is old.', 'P(a | b) is the share we want here.'])
        self.assertEqual(dropped, ['table', 'table'] + ['equation'] * 4)

    def test_unclosed_equation_fence_does_not_swallow_prose(self):
        kept, _ = self.clean('$$', 'The pump is old and the gate is new.')
        self.assertEqual(kept, ['The pump is old and the gate is new.'])

    def test_caption_is_dropped_whole_but_a_sentence_about_a_figure_stays(self):
        kept, dropped = self.clean('Figure 4. The old pump. On the left is a gate.', 'Table 2: Gates by year',
                                   'Figure 4 shows the old pump beside the gate.', 'Figures 4 and 5 show gates. They are old.')
        self.assertEqual(kept, ['Figure 4 shows the old pump beside the gate.',
                                'Figures 4 and 5 show gates. They are old.'])
        self.assertEqual(dropped, ['caption', 'caption'])

    def test_list_marker_is_removed_from_full_sentences_only(self):
        kept, dropped = self.clean('- The pump is old.', r'2\. Close the valve first.', '(a) The gate was open; and',
                                   '• wooden gates and', '1998 was a dry year for the pump.')
        self.assertEqual(kept, ['The pump is old.', 'Close the valve first.', 'The gate was open; and',
                                '1998 was a dry year for the pump.'])
        self.assertEqual(dropped, ['list_fragment'])

    def test_broken_paragraph_is_joined_across_a_dropped_block(self):
        kept, dropped = self.clean('The crew opened the', 'Figure 4. A gate.', 'old gate at noon.')
        self.assertEqual(kept, ['The crew opened the old gate at noon.'])
        self.assertEqual(dropped, ['caption'])
        self.assertEqual(self.clean('The gate was open.', 'old gates rot.')[0], ['The gate was open.', 'old gates rot.'])

    def test_paragraphs_are_not_joined_across_sections(self):
        blocks = ef.clean_blocks([('A', 1, 'The crew opened the'), ('B', 2, 'old gate at noon.')])
        self.assertEqual(len(blocks), 2)

    def test_merged_sentences_are_split_at_citation_numbers_and_glued_periods(self):
        self.assertEqual(ef.split_merged('He called it “old.”3 The gate was new. It was leaking.The crew left early.'),
                         ['He called it “old.”3', 'The gate was new.', 'It was leaking.', 'The crew left early.'])
        self.assertEqual(ef.split_merged('He said, “[T]he gate was open. The crew had left.”'),
                         ['He said, “[T]he gate was open.', 'The crew had left.”'])
        self.assertEqual(ef.split_merged('See Fig.3 The pump is at 4.5 bar.'), ['See Fig.3 The pump is at 4.5 bar.'])


class V2SentenceTests(unittest.TestCase):
    def test_short_directive_and_assertion_survive_and_debris_does_not(self):
        for text in ('Close the valve first.', 'The pump failed.', 'All crews were safe.'):
            self.assertIsNone(ef.v2_reason(text, set(ef.words(text.lower()))), text)
        for text in ('Smith, J.', '”78', 'Part II', 'Thus a typical case is', 'Boston, North Press.', 'd.'):
            self.assertEqual(ef.v2_reason(text, set(ef.words(text.lower()))), 'short_debris', text)

    def test_section_rules(self):
        self.assertEqual(ef.v2_section('References'), 'reference_section')
        self.assertEqual(ef.v2_section('12. REFERENCES'), 'reference_section')
        self.assertEqual(ef.v2_section('Appendix B: Gates'), 'appendix_section')
        self.assertEqual(ef.v2_section('Endnotes: Part Q'), 'skip_section')
        self.assertEqual(ef.v2_section('Table of Contents'), 'contents_section')
        for heading in ('Local Preferences', 'Points of Reference', 'Margin numbers point to the Bibliography.', None):
            self.assertIsNone(ef.v2_section(heading), heading)


DOC = r"""# Intro

The old pump moved water slowly past the wooden gate.

Close the valve first.

The crew paid \$5 for the gate \[see the long note\] in the spring.

| gate | 4 |

# References

Smith, J. A long history of wooden gates and old pumps. North Press.

# Later Work

The old pump was then moved to the green field beside the river.

# Local Preferences

The crew liked the wooden gate better than the metal gate nearby.
"""


class BuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ('a', 'b', 'c'):  # three copies, so no word is rare
            path = self.root / 'in' / 'area' / name / 'paper.md'
            path.parent.mkdir(parents=True)
            path.write_text(DOC, encoding='utf-8')

    def build(self, rules, **kw):
        out = self.root / rules
        stats = ef.build(self.root / 'in', out, rules, **kw)
        rows = [json.loads(line) for line in (out / 'frame.jsonl').read_text(encoding='utf-8').splitlines()]
        return rows, stats

    def test_counts_add_up_overall_and_per_document(self):
        for rules in ('v1', 'v2'):
            rows, stats = self.build(rules)
            self.assertEqual(stats['kept'], len(rows))
            self.assertEqual(stats['source_sentences'], stats['kept'] + sum(stats['dropped'].values()))
            for doc in stats['documents'].values():
                self.assertEqual(doc['source_sentences'], doc['kept'] + sum(doc['dropped'].values()))
            self.assertEqual(json.loads((self.root / rules / 'stats.json').read_text())['kept'], len(rows))

    def test_ids_are_stable_for_unchanged_text_and_new_for_changed_text(self):
        old, new = ({r['text']: r['sentence_id'] for r in self.build(v)[0] if '/a/' in r['doc_id']}
                    for v in ('v1', 'v2'))
        same = 'The old pump moved water slowly past the wooden gate.'
        self.assertEqual(old[same], new[same])
        self.assertIn('The crew paid $5 for the gate [see the long note] in the spring.', new)
        self.assertFalse(set(old.values()) & {new[t] for t in new if t not in old})

    def test_v2_resumes_after_references_and_keeps_short_and_preferences(self):
        old, new = ({r['text'] for r in self.build(v)[0]} for v in ('v1', 'v2'))
        for text in ('Close the valve first.', 'The old pump was then moved to the green field beside the river.',
                     'The crew liked the wooden gate better than the metal gate nearby.'):
            self.assertNotIn(text, old)
            self.assertIn(text, new)
        self.assertFalse(any('Smith' in t for t in new))

    def test_row_fields(self):
        row = self.build('v2')[0][0]
        self.assertEqual(list(row), ['sentence_id', 'doc_id', 'area', 'section_type', 'text', 'context',
                                     'candidate3', 'pos'])
        self.assertEqual(list(row['context']), ['heading', 'previous', 'next'])

    def test_bounds_and_boilerplate_come_from_arguments(self):
        rows, stats = self.build('v1', bounds={'area/a/paper.md': ['^Later', '^Local']},
                                 boilerplate=['The old pump  moved water slowly past the wooden gate.'])
        a = [r for r in rows if '/a/' in r['doc_id']]
        self.assertEqual([r['context']['heading'] for r in a], ['Later Work'])
        self.assertTrue(a[0]['candidate3'])
        self.assertEqual(stats['dropped']['boilerplate'], 2)

    def test_v2_frame_is_readable_by_the_units_command(self):
        rows, _ = self.build('v2')
        meta = ec.build_units(self.root / 'v2' / 'frame.jsonl', self.root / 'v2' / 'converted', self.root / 'units')
        self.assertEqual(meta['sentences'], len(rows))
        got = ef.compare_units(self.root / 'units', self.root / 'units')
        self.assertEqual(got['types']['sentence'], {'units': len(rows), 'unchanged': len(rows), 'to_embed': 0,
                                                    'sentences': len(rows)})
        self.assertLessEqual(got['sentences_in_all_types'], got['types']['window3']['sentences'])

    def test_compare_counts(self):
        self.build('v1'), self.build('v2')
        got = ef.compare(self.root / 'v1', self.root / 'v2')
        self.assertEqual(got['changed_text'], 3)
        self.assertEqual(got['unchanged'] + got['changed_text'] + got['only_v1'], got['kept']['v1'])
        self.assertEqual(got['shares']['v2']['escape_residue'], 0)


if __name__ == '__main__':
    unittest.main()
