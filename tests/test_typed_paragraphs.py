import unittest

from experiments.typed_paragraphs import arm_share, classify, map_texts, typed_sequence


def _blocks(*items):
    """items: (section_index, text) -> _sections-shaped tuples (type, heading, index, text)."""
    return [('unknown', f'h{i}', i, t) for i, t in items]


def _frame(*texts):
    return [{'sentence_id': f'd:{i}', 'text': t} for i, t in enumerate(texts)]


A = 'The first part of this sentence runs on and'   # body, no end punctuation
B = 'continues after the note to its very end here.'  # body, lowercase start
N1 = '1 A note that sits between the two parts.'
N2 = '[^2]: Another note that sits between them.'


class ClassifyTest(unittest.TestCase):
    def test_each_rule(self):
        self.assertEqual(classify('[^1]: a note'), 'footnote')
        self.assertEqual(classify('5) text of a list item with many more words'), 'list')
        self.assertEqual(classify('a. text of a list item with many more words'), 'list')
        self.assertEqual(classify('- dash item with many more words in it now'), 'list')
        self.assertEqual(classify('+ plus item with many more words in it now'), 'list')
        self.assertEqual(classify('Short one here.'), 'fragment')
        self.assertEqual(classify('12 34 56 78 90 11 22 33 44'), 'footnote')
        self.assertEqual(classify('— ½ … — ½ … — ½ … —'), 'fragment')
        self.assertEqual(classify('This body block has well more than eight words.'), 'body')

    def test_order(self):
        self.assertEqual(classify('1 of the'), 'footnote')  # footnote before fragment
        self.assertEqual(classify('100 patients were seen in the clinic on that day'), 'footnote')  # stated limit
        self.assertEqual(classify('5) text'), 'list')  # list before fragment
        self.assertEqual(classify('* x'), 'list')
        self.assertEqual(classify('12'), 'fragment')  # _FOOTNOTE needs a space or letter after the number
        self.assertEqual(classify('  This   body\nblock has well more than eight words.'), 'body')  # norm-ed


class StitchTest(unittest.TestCase):
    def test_one_footnote(self):
        seq, joins = typed_sequence(_blocks((1, A), (1, N1), (1, B)))
        self.assertEqual(joins, 1)
        self.assertEqual([r['type'] for r in seq], ['body', 'footnote'])
        self.assertEqual(seq[0]['text'], A + ' ' + B)
        self.assertTrue(seq[0]['chain'])
        self.assertEqual(seq[0]['blocks'], [0, 2])
        self.assertEqual(seq[1]['blocks'], [1])

    def test_two_footnotes_and_sentence_maps_to_chain(self):
        seq, joins = typed_sequence(_blocks((1, A), (1, N1), (1, N2), (1, B)))
        self.assertEqual(joins, 1)
        self.assertEqual([r['type'] for r in seq], ['body', 'footnote', 'footnote'])
        rows, c = map_texts([r['text'] for r in seq], _frame(A + ' ' + B, N1, N2))
        self.assertEqual(rows, [0, 1, 2])
        self.assertEqual((c['mapped'], c['mapped_twice'], c['hash_unequal']), (3, 0, 0))

    def test_chain_of_three(self):
        mid = 'goes on through a second piece of text and'
        seq, joins = typed_sequence(_blocks((1, A), (1, N1), (1, mid), (1, N2), (1, B)))
        self.assertEqual(joins, 2)
        self.assertEqual([r['type'] for r in seq], ['body', 'footnote', 'footnote'])
        self.assertEqual(seq[0]['text'], ' '.join([A, mid, B]))

    def test_no_stitch(self):
        cases = {
            'no footnote between': _blocks((1, A), (1, B)),
            'across a section': _blocks((1, A), (1, N1), (2, B)),
            'footnote in other section': _blocks((1, A), (2, N1), (2, B)),
            'uppercase start': _blocks((1, A), (1, N1), (1, 'Continues after the note to its very end here.')),
            'across a list item': _blocks((1, A), (1, N1), (1, '- a list item with words in it here'), (1, B)),
            'ends in punctuation': _blocks((1, A + ' end.'), (1, N1), (1, B)),
        }
        for name, blocks in cases.items():
            seq, joins = typed_sequence(blocks)
            self.assertEqual(joins, 0, name)
            self.assertEqual(len(seq), len(blocks), name)
            self.assertFalse(any(r['chain'] for r in seq), name)


class MappingTest(unittest.TestCase):
    def test_escapes_unescaped_once(self):
        text = 'A literal \\\\* backslash star stays in this text here.'  # unescaped once in mapping, never twice
        seq, _ = typed_sequence(_blocks((1, text)))
        rows, c = map_texts([r['text'] for r in seq], _frame(text))
        self.assertEqual(rows, [0])

    def test_order_and_no_double_mapping(self):
        texts = ['Same text here.', 'Other text.', 'Same text here.']
        rows, c = map_texts(texts, _frame('Same text here.', 'Same text here.', 'Same text here.'))
        self.assertEqual(rows, [0, 2, None])
        self.assertEqual(c['mapped_twice'], 0)
        rows, _ = map_texts(texts, _frame('Other text.', 'Same text here.', 'Other text.'))
        self.assertEqual(rows, [1, 2, None])

    def test_start_of_match_row(self):
        rows, _ = map_texts(['It starts in one', 'and ends in another.'], _frame('It starts in one and ends in another.'))
        self.assertEqual(rows, [0])


LONG = ('Researchers measured the response of the system across many trials and found that the effect held '
        'steadily under every condition they tested, which suggests a robust mechanism worth further study by '
        'others in the field who')
TAIL = 'study the same questions with their own methods and tools over the coming years of careful work.'


class ShareTest(unittest.TestCase):
    def test_both_arms_on_fixture(self):
        blocks = _blocks((1, LONG), (1, N1), (1, TAIL))
        frame = _frame(LONG + ' ' + TAIL, N1)
        typed = arm_share(blocks, frame, stitch=True)
        plain = arm_share(blocks, frame, stitch=False)
        self.assertEqual((typed['eligible'], typed['mapped']), (1, 2))
        # without stitching the crossing sentence is not contiguous in the stream: unmapped there
        self.assertEqual((plain['eligible'], plain['mapped']), (0, 1))
        self.assertEqual(plain['mapping'], [None, 1])
        self.assertEqual(typed['joins'], 1)
        self.assertEqual(typed['rows'][0]['type'], 'body')


if __name__ == '__main__':
    unittest.main()
