"""DE-19 (experiments/demo_order.py): the order sidecar's flags are zone_flag's own; invented zones, no corpus text."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments import zone_flag as zf
from experiments import zone_sequences as zs

try:
    from experiments import demo_order as do
except ImportError:  # the red commit: the builder does not exist yet
    do = None

SHA = 'a' * 64
SYNTH = {'kind': 'engineering', 'report_sha256': SHA, 'sections': [
    [{'paragraph': 0, 'zone': 'frame'}, {'paragraph': 1, 'zone': 'method'}, {'paragraph': 2, 'zone': 'findings'},
     {'paragraph': 3, 'zone': 'grounding'}, {'paragraph': 4, 'zone': 'other'}, {'paragraph': 5, 'zone': 'method'}],
    [{'paragraph': 6, 'zone': 'verdict'}, {'paragraph': 7, 'zone': 'reasoning'}, {'paragraph': 8, 'zone': 'reasoning'}]]}


@unittest.skipIf(do is None, 'experiments.demo_order missing')
class DemoOrderTest(unittest.TestCase):
    def test_flags_are_zone_flags_own(self):
        out = do.build(SYNTH)
        got = {p['paragraph']: p for p in out['paragraphs']}
        for sec in SYNTH['sections']:
            z = [zs.ZONES.index(p['zone']) for p in sec]
            for i, p in enumerate(sec):
                self.assertEqual(got[p['paragraph']]['flagged'], zf.rank_backward(z[:i + 1], i) > 0, p)
                self.assertEqual(got[p['paragraph']]['zone'], p['zone'])

    def test_flagged_and_against(self):
        out = do.build(SYNTH)
        flagged = {p['paragraph']: p['against'] for p in out['paragraphs'] if p['flagged']}
        # grounding after findings (method, findings before it rank higher); reasoning after verdict.
        self.assertEqual(flagged, {3: ['method', 'findings'], 7: ['verdict']})
        self.assertEqual(out['kind'], 'engineering')
        self.assertTrue(all(p['against'] == [] for p in out['paragraphs'] if not p['flagged']))
        self.assertEqual(len(out['paragraphs']), 9)

    def test_other_and_section_start_never_flagged(self):
        out = do.build(SYNTH)
        by = {p['paragraph']: p for p in out['paragraphs']}
        self.assertFalse(by[4]['flagged'])  # other
        self.assertFalse(by[5]['flagged'])  # after other: not bridged
        self.assertFalse(by[6]['flagged'])  # a section's first paragraph

    def test_cli_writes_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / 'r.zones.json', Path(d) / 'r.order.json'
            src.write_text(json.dumps(SYNTH))
            do.main([str(src), str(dst)])
            self.assertEqual(json.loads(dst.read_text()), do.build(SYNTH))

    def test_bad_zone_refused(self):
        with self.assertRaises(ValueError):
            do.build({'kind': 'engineering', 'report_sha256': SHA, 'sections': [[{'paragraph': 0, 'zone': 'intro'}]]})

    def test_report_sha_required_and_written(self):
        # DE-20 (2): the sidecar is tied to the report text, like DE-07's and DE-12's.
        bare = {k: v for k, v in SYNTH.items() if k != 'report_sha256'}
        with self.assertRaises(ValueError):
            do.build(bare)
        with self.assertRaises(ValueError):
            do.build({**SYNTH, 'report_sha256': 'not-a-sha'})
        self.assertEqual(do.build(SYNTH)['report_sha256'], SHA)

    def test_bundled_sample_sidecar_is_the_builders_output(self):
        root = Path(__file__).resolve().parents[1] / 'examples' / 'demo'
        zones = json.loads((root / 'synthetic-sample-1.zones.json').read_text(encoding='utf-8'))
        order = json.loads((root / 'synthetic-sample-1.order.json').read_text(encoding='utf-8'))
        self.assertEqual(order, do.build(zones))
        import hashlib
        self.assertEqual(order['report_sha256'], hashlib.sha256((root / 'synthetic-sample-1.md').read_bytes()).hexdigest())


class BuilderExists(unittest.TestCase):
    def test_module_present(self):
        self.assertIsNotNone(do, 'experiments.demo_order is the DE-19 builder')
