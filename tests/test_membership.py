"""MV-12: shared section keys, heading levels and the membership loader (synthetic documents only)."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments import moves_frame, moves_paragraphs
from experiments.annotation_sample import document_sentences
from experiments.membership import read_membership, section_outline

DOC = ('Preamble sentence here.\n\n'
       '# Top\n\nTop text is here.\n\n'
       '## Child\n\nChild text is here. Second child sentence.\n\n'
       '### Grand\n\nGrand text.\n\n'
       '## Child\n\nAgain a child.\n\n'
       'Setext top\n==========\n\nLast words here.\n')


def frame_rows(doc=DOC):
    return [{'sentence_id': s['sentence_id'], 'doc_id': 'd', 'text': s['text']}
            for s in document_sentences('d', doc, {})]


class OutlineTest(unittest.TestCase):
    def test_levels_paths_and_keys(self):
        o = section_outline('d', DOC)
        self.assertEqual([o[i]['section_level'] for i in range(6)], [0, 1, 2, 3, 2, 1])
        self.assertEqual(o[3]['section_path'], [1, 2])
        self.assertEqual(o[4]['section_path'], [1])
        self.assertEqual(o[5]['section_path'], [])
        keys = [o[i]['section_key'] for i in o]
        self.assertEqual(len(set(keys)), len(keys))  # repeated "Child" heading keyed apart by occurrence
        self.assertTrue(all(k.startswith('d#') for k in keys))


class JoinTest(unittest.TestCase):
    def test_keys_join_for_every_sentence_mapped_in_both(self):
        rows = frame_rows()
        a, _ = moves_frame.membership('d', DOC, rows)
        b, _ = moves_paragraphs.membership('d', DOC, rows)
        both = [(x, y) for x, y in zip(a, b) if x['paragraph'] is not None and y['paragraph'] is not None]
        self.assertEqual(len(both), len(rows))
        for x, y in both:
            self.assertEqual(x['section_key'], y['section_key'])
            self.assertEqual(x['section_level'], y['section_level'])
        self.assertNotIn('section', a[0])
        self.assertNotIn('section', b[0])
        self.assertIn('cleaned_section_index', a[0])
        self.assertIn('source_section_index', b[0])

    def test_key_survives_different_numbering(self):
        # the raw source carries an extra heading the cleaning dropped: indices differ, keys of kept sections join
        raw = DOC.replace('Setext top', '# Dropped\n\nNoise text only.\n\nSetext top')
        cleaned = DOC
        rows = frame_rows()
        a, _ = moves_frame.membership('d', cleaned, rows)
        b, _ = moves_paragraphs.membership('d', raw, rows)
        self.assertNotEqual([x['cleaned_section_index'] for x in a], [y['source_section_index'] for y in b])
        self.assertEqual([x['section_key'] for x in a], [y['section_key'] for y in b])


class FlattenedTest(unittest.TestCase):
    def test_key_joins_when_cleaning_flattens_levels(self):
        flat = DOC.replace('### ', '# ').replace('## ', '# ')
        rows = frame_rows()
        a, _ = moves_frame.membership('d', flat, rows)
        b, _ = moves_paragraphs.membership('d', DOC, rows)
        self.assertEqual([x['section_key'] for x in a], [y['section_key'] for y in b])
        self.assertEqual({x['section_level'] for x in a}, {0, 1})


class SizesTest(unittest.TestCase):
    def test_two_sizes(self):
        rows = frame_rows()
        drop = [r for r in rows if r['text'] != 'Second child sentence.']
        for mod in (moves_frame, moves_paragraphs):
            out, _ = mod.membership('d', DOC, drop)
            child = [r for r in out if r['section_level'] == 2 and r['ordinal'] == 0][0]
            self.assertEqual((child['paragraph_size_frame'], child['paragraph_size_source']), (1, 2), mod.__name__)


class LoaderTest(unittest.TestCase):
    def test_unmapped_counted_by_reason(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.jsonl'
            rows = [{'sentence_id': 'a', 'paragraph': 0, 'section_key': 'd#x', 'paragraph_size_frame': 3},
                    {'sentence_id': 'b', 'paragraph': None, 'section_key': None, 'reason': 'not_found'},
                    {'sentence_id': 'c', 'paragraph': 1, 'section_key': None, 'paragraph_size_frame': 1},
                    {'sentence_id': 'e', 'paragraph': None, 'reason': 'not_found'}]
            p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            m = read_membership(p)
            got = [r['sentence_id'] for r in m]
            self.assertEqual(got, ['a'])
            self.assertEqual(m.unmapped, {'paragraph:not_found': 2, 'section': 1})
            self.assertEqual(m.rows, 4)

    def test_mapped_row_without_frame_size_is_left_out_with_reason(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.jsonl'
            rows = [{'sentence_id': 'a', 'paragraph': 0, 'section_key': 'd#x', 'paragraph_size_frame': 3},
                    {'sentence_id': 'b', 'paragraph': 0, 'section_key': 'd#x'},
                    {'sentence_id': 'c', 'paragraph': 0, 'section_key': 'd#x', 'paragraph_size_frame': None}]
            p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            m = read_membership(p)
            self.assertEqual([r['sentence_id'] for r in m], ['a'])
            self.assertEqual(m.unmapped, {'paragraph_size_frame': 2})


if __name__ == '__main__':
    unittest.main()
