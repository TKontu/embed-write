"""MV-08: paragraph and section membership of frame sentences (synthetic documents only)."""
import unittest

from experiments.annotation_sample import document_sentences
from experiments.moves_frame import membership

DOC = ('Opening line one stands here. Opening line two follows it.\n\n'
       '# First heading\n\n'
       'Alpha sentence is first. Beta sentence is second. Gamma sentence is third.\n\n'
       'Delta sentence stands alone.\n\n'
       '# Second heading\n\n'
       'Epsilon sentence is here. Zeta sentence is there.\n')


def frame_rows(skip=()):
    return [{'sentence_id': s['sentence_id'], 'doc_id': 'd', 'text': s['text']}
            for i, s in enumerate(document_sentences('d', DOC, {})) if i not in skip]


class MembershipTest(unittest.TestCase):
    def test_mapping_and_order(self):
        rows, counts = membership('d', DOC, frame_rows())
        got = [(r['cleaned_section_index'], r['paragraph'], r['ordinal'], r['paragraph_size_frame']) for r in rows]
        self.assertEqual(got, [(0, 0, 0, 2), (0, 0, 1, 2), (1, 1, 0, 3), (1, 1, 1, 3), (1, 1, 2, 3),
                               (1, 2, 0, 1), (2, 3, 0, 2), (2, 3, 1, 2)])
        self.assertEqual(counts['mapped'], 8)

    def test_text_before_first_heading_is_section_zero(self):
        rows, _ = membership('d', DOC, frame_rows())
        self.assertEqual({r['cleaned_section_index'] for r in rows[:2]}, {0})

    def test_dropped_sentence_leaves_ordinals_over_frame(self):
        rows, _ = membership('d', DOC, frame_rows(skip={3}))
        self.assertEqual([(r['ordinal'], r['paragraph_size_frame']) for r in rows[2:4]], [(0, 2), (1, 2)])

    def test_differently_split_sentence_gets_null_and_reason(self):
        rows = frame_rows()
        merged = {'sentence_id': 'x1', 'doc_id': 'd', 'text': rows[2]['text'] + ' ' + rows[3]['text']}
        out, counts = membership('d', DOC, rows[:2] + [merged] + rows[4:])
        self.assertIsNone(out[2]['paragraph'])
        self.assertEqual(out[2]['reason'], 'id_not_rebuilt')
        self.assertEqual(counts['null']['id_not_rebuilt'], 1)
        changed = dict(rows[3], text='Other text.')
        out, counts = membership('d', DOC, [changed])
        self.assertEqual(out[0]['reason'], 'text_differs')

    def test_no_sentence_twice(self):
        rows = frame_rows()
        out, counts = membership('d', DOC, rows + [rows[1]])
        self.assertEqual(len(out), 9)
        self.assertEqual(out[-1]['reason'], 'duplicate_id')
        self.assertEqual(counts['mapped_twice'], 0)
        self.assertEqual(len({r['sentence_id'] for r in out if r['paragraph'] is not None}), 8)


if __name__ == '__main__':
    unittest.main()
