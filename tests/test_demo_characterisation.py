"""DE-12: service.demo_characterisation.characterise on synthetic, invented inputs (no output/ file is read)."""
import unittest

import numpy as np

from service import demo_characterisation as dc

ZONES = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other']
DIMS = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted']


def sec(doc, key, pars):
    """A section of moves_zones.sections_of's shape: pars = {paragraph: [sentence ids]}."""
    return {'doc_id': doc, 'section_key': key, 'paragraphs': list(pars),
            'frame_size': {p: len(v) for p, v in pars.items()}, 'sentences': [i for v in pars.values() for i in v]}


class Characterise(unittest.TestCase):
    def setUp(self):
        self.markdown = 'Alpha one here. Alpha two here.\n\nBeta one here. Beta two here.\n\nGamma one here.\n\nDelta lost.'
        self.text = {'r:0': 'Alpha one here.', 'r:1': 'Alpha two here.', 'r:2': 'Beta one here.',
                     'r:3': 'Beta two here.', 'r:4': 'Gamma one here.', 'r:5': 'Delta not in the text.'}
        rep = sec('rep', 's', {0: ['r:0', 'r:1'], 1: ['r:2', 'r:3'], 2: ['r:4'], 3: ['r:5']})
        rng = np.random.default_rng(1)
        train = {}
        for d in range(6):
            train[(f'o{d}', 's')] = sec(f'o{d}', 's', {p: [f'o{d}:{p}:{j}' for j in range(3)] for p in range(4)})
        self.secs = {('rep', 's'): rep, **train}
        self.agreed = {(('rep', 's'), 0): 'findings'}
        for k in train:
            for p in range(4):
                self.agreed[(k, p)] = ZONES[p]
        ids = [i for s in self.secs.values() for i in s['sentences']]
        self.cv = {i: rng.normal(size=8) for i in ids}
        # r:4 has no EP-52 store row: paragraph 2 has no profile, so no band.
        self.scores = {i: list(rng.normal(size=4)) for i in ids if i != 'r:4'}
        self.scores['r:0'] = [0.5, 0.49, -2.0, 3.0]

    def run_it(self):
        return dc.characterise('rep', self.markdown, self.secs, self.agreed, ZONES, self.cv, self.scores, self.text,
                               DIMS)

    def test_sources_and_counts(self):
        paras, sents, c = self.run_it()
        self.assertEqual([p['source'] for p in paras], ['agreed', 'probe'])
        self.assertEqual(paras[0]['zone'], 'findings')
        self.assertIn(paras[1]['zone'], ZONES)
        self.assertEqual(c['band_agreed'], 1)
        self.assertEqual(c['band_probe'], 1)
        self.assertEqual(c['paragraphs_without_profile'], 1)
        self.assertEqual(c['paragraphs_not_located'], 1)
        self.assertEqual(c['training_labels'], 24)
        self.assertEqual(c['sentences_without_store_row'], 1)
        self.assertEqual(c['sentences_not_located'], 1)
        self.assertEqual(len(sents), 4)

    def test_threshold_is_at_or_above_the_fallback(self):
        _, sents, c = self.run_it()
        first = sents[0]
        self.assertEqual(first['scores'], [0.5, 0.49, -2.0, 3.0])
        self.assertEqual(dc.thresholds(DIMS)['general_particular']['value'], 0.5)
        hl = sum(1 for s in sents if s['scores'][0] >= 0.5)
        self.assertEqual(c.get('highlighted_general_particular', 0), hl)

    def test_report_labels_never_train(self):
        """Moving the report's agreed label changes no probe band: the report's document is not trained on."""
        a = self.run_it()[0][1]['zone']
        self.agreed[(('rep', 's'), 0)] = 'verdict'
        self.assertEqual(self.run_it()[0][1]['zone'], a)

    def test_offsets_are_utf16(self):
        self.markdown = '\U0001F600 ' + self.markdown
        paras, _, _ = self.run_it()
        self.assertEqual(paras[0]['start'], 3)


class Locate(unittest.TestCase):
    """DE-14: frame sentences located in frame order, exactly or after normalising whitespace and inline marks."""

    def test_repeat_placed_by_order(self):
        md = 'Kites fly high. Rain falls. Owls hoot late. Rain falls. Moles dig deep.'
        spans, causes = dc.locate(md, ['Owls hoot late.', 'Rain falls.', 'Moles dig deep.'])
        k = md.index('Rain falls.', md.index('Owls'))
        self.assertEqual(spans[1], (k, k + len('Rain falls.')))
        self.assertEqual(causes[1], 'repeat_by_order')
        self.assertEqual(causes[0], 'exact')

    def test_whitespace_only_difference(self):
        md = 'Intro here.\n\nThe tide\nturns  at dusk. End.'
        spans, causes = dc.locate(md, ['The tide turns at dusk.'])
        a, b = spans[0]
        self.assertEqual(md[a:b], 'The tide\nturns  at dusk.')
        self.assertEqual(causes[0], 'whitespace')

    def test_inline_markup_difference(self):
        md = 'Intro here. The **tide** turns at `dusk`. End.'
        spans, causes = dc.locate(md, ['The tide turns at dusk.'])
        a, b = spans[0]
        self.assertEqual(md[a:b], 'The **tide** turns at `dusk`.')
        self.assertEqual(causes[0], 'markup')

    def test_markup_at_the_edges_is_left_outside(self):
        md = 'Intro. **The tide turns.** End.'
        spans, _ = dc.locate(md, ['The tide turns.'])
        a, b = spans[0]
        self.assertEqual(md[a:b], 'The tide turns.')

    def test_ambiguous_repeat_left_unlocated(self):
        md = 'Rain falls. Rain falls. Owls hoot late.'
        spans, causes = dc.locate(md, ['Rain falls.', 'Owls hoot late.'])
        self.assertIsNone(spans[0])
        self.assertEqual(causes[0], 'repeat_ambiguous')
        self.assertEqual(causes[1], 'exact')

    def test_absent_counted(self):
        spans, causes = dc.locate('Owls hoot.', ['Bats sleep.', ''])
        self.assertEqual(spans, [None, None])
        self.assertEqual(causes, ['absent', 'empty'])


class PageSafe(unittest.TestCase):
    """DE-15: page_safe returns the extra fields the page needs to place a span ({} for a plain one), or None."""

    def setUp(self):
        self.md = 'Rain falls. Owls **hoot** late. The tide\n\nturns. Rain falls. Moles dig.\n\nA\n\nB\n\nC.'
        self.span = lambda t, k=0: (self.md.index(t, k), self.md.index(t, k) + len(t))

    def test_once_is_plain(self):
        self.assertEqual(dc.page_safe(self.md, self.span('Moles dig.'), 'Moles dig.'), {})

    def test_repeat_by_occurrence(self):
        second = self.md.index('Rain falls.', 5)
        self.assertEqual(dc.page_safe(self.md, self.span('Rain falls.', 5), 'Rain falls.'), {'occ': 2, 'of': 2})
        self.assertEqual(dc.page_safe(self.md, self.span('Rain falls.'), 'Rain falls.'), {'occ': 1, 'of': 2})
        self.assertGreater(second, 0)

    def test_marks_matched_once(self):
        self.assertEqual(dc.page_safe(self.md, self.span('Owls **hoot** late.'), 'Owls hoot late.'), {})

    def test_marked_slice_repeated_on_the_page_counts_the_bare_text(self):
        md = 'Owls hoot late. Then Owls **hoot** late.'
        k = md.index('Owls **')
        self.assertEqual(dc.page_safe(md, (k, len(md)), 'Owls hoot late.'), {'occ': 2, 'of': 2})

    def test_escapes_show_the_escaped_character(self):
        md = 'Intro. The *tide* path is C:\\\\x and 2\\*3. End.'
        k = md.index('The')
        self.assertEqual(dc._shown(md[k:md.index(' End')])[0], 'The tide path is C:\\x and 2*3.')
        self.assertEqual(dc.page_safe(md, (k, md.index(' End')), 'The tide path is C:\\x and 2*3.'), {})

    def test_one_blank_line_crossed(self):
        self.assertEqual(dc.page_safe(self.md, self.span('The tide\n\nturns.'), 'The tide turns.'), {})

    def test_two_blank_lines_not_safe(self):
        self.assertIsNone(dc.page_safe(self.md, self.span('A\n\nB\n\nC.'), 'A B C.'))

    def test_characterise_stores_occurrence_only_for_repeats(self):
        md = 'Rain falls. Owls hoot. Rain falls. Moles dig.'
        text = {'r:0': 'Rain falls.', 'r:1': 'Owls hoot.', 'r:2': 'Rain falls.', 'r:3': 'Moles dig.'}
        secs = {('rep', 's'): sec('rep', 's', {0: list(text)})}
        scores = {i: [0.0] * 4 for i in text}
        cv = {i: np.zeros(4) for i in text}
        _, sents, c = dc.characterise('rep', md, secs, {(('rep', 's'), 0): 'frame'}, ZONES, cv, scores, text, DIMS)
        self.assertEqual([(s.get('occ'), s.get('of')) for s in sents], [(1, 2), (None, None), (2, 2), (None, None)])
        self.assertEqual(c['sentences_drawn'], 4)

    def test_band_anchor_prefers_a_sentence_drawn_before(self):
        md = 'Rain falls. Owls hoot. Rain falls. Moles dig.'
        text = {'r:0': 'Rain falls.', 'r:1': 'Owls hoot.', 'r:2': 'Rain falls.', 'r:3': 'Moles dig.'}
        secs = {('rep', 's'): sec('rep', 's', {0: list(text)})}
        scores = {i: [0.0] * 4 for i in text}
        cv = {i: np.zeros(4) for i in text}
        paras, _, _ = dc.characterise('rep', md, secs, {(('rep', 's'), 0): 'frame'}, ZONES, cv, scores, text, DIMS)
        self.assertEqual((paras[0]['start'], paras[0]['end']), (md.index('Owls'), md.index('Owls') + 10))
        self.assertNotIn('occ', paras[0])


if __name__ == '__main__':
    unittest.main()
