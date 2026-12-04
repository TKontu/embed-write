"""EP-01 unit building. Fixtures are LLM-built synthetic text."""
import unittest

from experiments import epistemic_units as eu


def row(i, text='The lamp was red.', pos=None):
    return {'sentence_id': f's{i}', 'doc_id': 'd', 'area': 'a', 'text': text,
            'pos': i / 10 if pos is None else pos}


class ClauseTests(unittest.TestCase):
    def check(self, text, n):
        got = eu.split_clauses(text)
        self.assertEqual(len(got), n, got)
        self.assertEqual(' '.join(got).split(), text.split())  # nothing lost or reordered
        return got

    def test_no_split_is_one_clause(self):
        self.check('The old pump moved water slowly.', 1)

    def test_semicolon(self):
        self.check('The pump was old; the valve was new.', 2)

    def test_colon_only_before_a_clause(self):
        self.check('The cause was plain: the valve had failed.', 2)
        self.check('We packed three things: rope, bread and salt.', 1)

    def test_coordinator_with_and_without_comma(self):
        self.check('The pump was old, and the valve was new.', 2)
        self.check('The pump was old but it worked well.', 2)

    def test_coordinated_nouns_or_verbs_do_not_split(self):
        self.check('The pump and the valve were new.', 1)
        self.check('The crew opened the gate and left.', 1)

    def test_subordinator(self):
        got = self.check('The pump stopped because the valve was shut.', 2)
        self.assertTrue(got[1].startswith('because'))

    def test_fronted_subordinate_clause(self):
        got = self.check('If the valve is shut, the pump will stop.', 2)
        self.assertTrue(got[1].startswith('the pump'))

    def test_no_split_inside_brackets(self):
        self.check('The pump (it was old, and it was loud) stopped.', 1)


class UnitTests(unittest.TestCase):
    def units(self, rows, index, kind):
        return [u for u in eu.document_units(rows, index) if u['type'] == kind]

    def test_windows_need_source_adjacency(self):
        rows = [row(0), row(1), row(2), row(3)]
        index = {'s0': (0, 0), 's1': (1, 0), 's2': (3, 0), 's3': (4, 0)}  # gap at ordinal 2
        self.assertEqual([u['members'] for u in self.units(rows, index, 'window2')],
                         [['s0', 's1'], ['s2', 's3']])
        self.assertEqual(self.units(rows, index, 'window3'), [])

    def test_windows_never_cross_a_heading(self):
        rows = [row(0), row(1), row(2)]
        index = {'s0': (0, 0), 's1': (1, 1), 's2': (2, 1)}
        self.assertEqual([u['members'] for u in self.units(rows, index, 'window2')], [['s1', 's2']])

    def test_window3_stride_one_and_text(self):
        rows = [row(i, f'Number {i}.') for i in range(4)]
        index = {f's{i}': (i, 0) for i in range(4)}
        got = self.units(rows, index, 'window3')
        self.assertEqual([u['members'] for u in got], [['s0', 's1', 's2'], ['s1', 's2', 's3']])
        self.assertEqual(got[0]['text'], 'Number 0. Number 1. Number 2.')
        self.assertAlmostEqual(got[0]['pos'], 0.1)

    def test_every_unit_records_document_members_position(self):
        rows = [row(0, 'The pump was old; the valve was new.')]
        units = list(eu.document_units(rows, {'s0': (0, 0)}))
        self.assertEqual([u['type'] for u in units], ['clause', 'clause', 'sentence'])
        for u in units:
            self.assertEqual((u['doc_id'], u['members'], u['pos']), ('d', ['s0'], 0.0))

    def test_clause_sample_is_seeded_whole_blocks_and_stratified(self):
        got = eu.clause_sample('d', 95, 0.4, 1)
        self.assertEqual(got, eu.clause_sample('d', 95, 0.4, 1))
        self.assertNotEqual(got, eu.clause_sample('e', 95, 0.4, 1))
        self.assertIn(len(got), (35, 40))
        self.assertEqual(len({i // 10 for i in got}), 4)
        self.assertEqual(eu.clause_sample('d', 22, 0.4, 1), set(range(22)))  # short: everything
        units = list(eu.document_units([row(0), row(1)], {'s0': (0, 0), 's1': (1, 0)}, {1}))
        self.assertEqual([u['members'] for u in units if u['type'] == 'clause'], [['s1']])
        self.assertEqual(sum(u['type'] == 'sentence' for u in units), 2)

    def test_unknown_sentence_is_refused_and_documents_never_mix(self):
        with self.assertRaises(KeyError):
            list(eu.document_units([row(0)], {}))
        with self.assertRaises(ValueError):
            list(eu.document_units([row(0), dict(row(1), doc_id='e')], {'s0': (0, 0), 's1': (1, 0)}))

    def test_source_index_uses_markdown_headings(self):
        md = '# One\n\nThe lamp was red. The door was blue.\n\n# Two\n\nThe roof was green.\n'
        got = sorted(eu.source_index('d', md).values())
        self.assertEqual([o for o, _ in got], [0, 1, 2])
        self.assertEqual(got[0][1], got[1][1])
        self.assertNotEqual(got[1][1], got[2][1])


if __name__ == '__main__':
    unittest.main()
