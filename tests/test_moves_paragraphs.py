import unittest

from experiments.moves_paragraphs import membership, norm


def _rows(*texts):
    return [{'sentence_id': f'd:{i}', 'text': t} for i, t in enumerate(texts)]


RAW = '# One\n\nAlpha is first. Beta is\nsecond.\n\nGamma stands alone.\n\n# Two\n\nDelta \\* ends here.\n'


class MembershipTest(unittest.TestCase):
    def test_maps_paragraph_section_and_sizes(self):
        rows, c = membership('d', RAW, _rows('Alpha is first.', 'Beta is second.', 'Gamma stands alone.',
                                             'Delta * ends here.'))
        self.assertEqual([r['paragraph'] for r in rows], [0, 0, 1, 2])
        self.assertEqual([r['source_section_index'] for r in rows], [1, 1, 1, 2])
        self.assertEqual([r['ordinal'] for r in rows], [0, 1, 0, 0])
        self.assertEqual([r['paragraph_size_frame'] for r in rows], [2, 2, 1, 1])
        self.assertEqual((c['mapped'], c['mapped_twice'], c['hash_unequal']), (4, 0, 0))

    def test_order_repeated_text_maps_forward_not_twice(self):
        raw = 'Same text here.\n\nSame text here.\n'
        rows, c = membership('d', raw, _rows('Same text here.', 'Same text here.'))
        self.assertEqual([r['paragraph'] for r in rows], [0, 1])
        rows, c = membership('d', 'Same text here.\n', _rows('Same text here.', 'Same text here.'))
        self.assertEqual([r['paragraph'] for r in rows], [0, None])
        self.assertEqual(rows[1]['reason'], 'not_found')
        self.assertEqual(c['mapped_twice'], 0)

    def test_out_of_order_sentence_unmapped(self):
        rows, _ = membership('d', RAW, _rows('Gamma stands alone.', 'Alpha is first.'))
        self.assertEqual([r['paragraph'] for r in rows], [1, None])

    def test_sentence_split_across_paragraph_break(self):
        raw = 'It starts in one\n\nand ends in another. Next one.\n'
        rows, c = membership('d', raw, _rows('It starts in one and ends in another.', 'Next one.'))
        self.assertEqual(rows[0]['paragraph'], 0)
        self.assertEqual(rows[0]['spans'], 1)
        self.assertEqual(rows[1]['paragraph'], 1)
        self.assertEqual(c['spanning'], 1)

    def test_norm(self):
        self.assertEqual(norm('  a\\_b \n c  '), 'a_b c')


if __name__ == '__main__':
    unittest.main()
