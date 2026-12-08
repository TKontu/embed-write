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


if __name__ == '__main__':
    unittest.main()
