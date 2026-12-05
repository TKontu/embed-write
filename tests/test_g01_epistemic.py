"""EP-41 part 1: the G-01 gate run for the two detectors, on synthetic frozen outputs only.

LLM-built synthetic fixtures; no corpus text, no real run file, no expert data. The fixture files carry only the
fields the gate reads, shaped like the frozen runs ep32, t3-read-r313, support-ep17, stability-v3-r313,
level-table-r313 and ep30.
"""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.gates import g01_epistemic as ge
from experiments.preregistration import PreregistrationError
from scripts.lint_result import lint

GEN, ATT = 'general_particular', 'attribution_frame'
SENTINEL = 'PRIVATE-SENTENCE-TEXT-SENTINEL'


def rivals_run(t1=0.72, ci_low=0.70, rival_low=0.70, undecided=(), not_distinct=()):
    def det(n):
        rivals = {name: {'matched': {'auc': rival_low + 0.01, 'ci': [0.6, 0.8], 'n': n},
                         'removed': {'auc': rival_low, 'ci': [0.6, 0.8], 'n': n}, 'pass': True}
                  for name in ('document', 'length', 'modal word')}
        return {'raw': {'auc': t1, 'ci': [ci_low, t1 + 0.02], 'n': n, 'n_reference': 1000}, 'rivals': rivals}
    t2 = {d: {'pass': not not_distinct and len(undecided) <= 1, 'frozen': 'distinct',
              'not_distinct': list(not_distinct), 'undecided_or_too_few': list(undecided)}
          for d in (GEN, ATT)}
    return {'kept': 5000, 'documents': 10, 'reference': 1000, 't1': {GEN: det(100), ATT: det(200)}, 't2': t2}


def t3_results(gen='PASS', att='FAIL', level='MARKER ALONE'):
    def reader(rate):
        return {'usable': 30, 'rate': rate, 'yes': round(rate * 30), 'text': SENTINEL}
    groups = {f'{d}/{g}': {'items': 30, 'minimax': reader(r), 'deepseek': reader(r - 0.1)}
              for d, top in ((GEN, 0.9), (ATT, 0.4)) for g, r in (('top', top), ('control', 0.5 if d == GEN else 0.2))}
    return {'groups': groups, 't3': {GEN: {'reading': gen}, ATT: {'reading': att}},
            'level': {'reading': level, 'pooled': {'gap': 0.09, 'ci': [0.01, 0.18]}}}


def seeds(reading, n=10):
    return {'each': [{'seeds': [200 + i, 300 + i], 'reading': reading} for i in range(n)]}


def support_results(gen='not decided', att='not decided', ceiling='not decided'):
    return {'samples': {'groups': {'citations and notes': {'natural': 400, 'natural_marked': 25,
                                                           'natural_documents': 5}}},
            'groups': {'citations and notes': {'prediction': {'seeds': {
                'ceiling': seeds(ceiling), 'dimensions': {GEN: seeds(gen), ATT: seeds(att)}}}}}}


def stability_run():
    pair = {'between_writers': {'min': 0.9}, 'single_generations': {'min': 0.8}, 'between_seeds': {'min': 0.85}}
    low = {'between_writers': {'min': 0.6}, 'single_generations': {'min': 0.5}, 'between_seeds': {'min': 0.55}}
    return {'kept': 5000, 'stability': {'ep21': {GEN: pair, ATT: pair}, 'ep21_all_writers': {GEN: pair, ATT: low}}}


def level_table():
    def row(kept):
        return {'kept_after': kept, 'coverage_after': round(kept / 5000, 4)}
    return {'kept': 5000, 'tables': {GEN: {'none': row(100), 'median': row(80)},
                                     ATT: {'none': row(200), 'median': row(170)}}}


def documents_run():
    pole = {'lowest_document': 0.61, 'documents_counted': 4, 'lowest_area': 0.63, 'areas_counted': 3,
            'n_reference': 900}
    return {'poles': {GEN: {'high_vs_free': pole}, ATT: {'high_vs_free': pole}}}


FILES = {'rivals': rivals_run, 't3_read': t3_results, 'support': support_results, 'stability': stability_run,
         'levels': level_table, 'documents': documents_run}


class Fixture:
    """A synthetic output root and a preregistration root with a synthetic (test-only) confirmation."""

    def __init__(self, tmp, contents=None, confirmed=True, levels=None, complete=True):
        self.out, self.prereg = Path(tmp, 'out'), Path(tmp, 'prereg')
        self.prereg.mkdir()
        contents = {**{k: f() for k, f in FILES.items()}, **(contents or {})}
        inputs = {}
        for role, rel in ge.INPUT_PATHS.items():
            path = self.out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(contents[role]), encoding='utf-8')
            inputs[role] = {'path': rel, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        record = ge.draft_record(inputs)
        # complete: a synthetic record whose attribution level is the one the synthetic rivals run was made at;
        # otherwise the real levels (attribution at the median), which the marker-alone rivals run cannot supply.
        levels = {**({ATT: 'none'} if complete else {}), **(levels or {})}
        record['rules']['levels'] = {**record['rules']['levels'], **levels}
        if confirmed:  # synthetic test fixture only; never an expert or operator confirmation of the real gate
            record.update(confirmed_by='synthetic-test-fixture', confirmed_at='2026-01-01T00:00:00Z')
        self.record = record
        self.write_record()

    def write_record(self):
        (self.prereg / f'{ge.gate_id}.json').write_text(json.dumps(self.record), encoding='utf-8')

    def run(self):
        return ge.run(self.out, preregistration_root=self.prereg)


def with_fixture(test, **kw):
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    return Fixture(tmp.name, **kw)


class ReadingThroughCommand(unittest.TestCase):
    def reading(self, **kw):
        return with_fixture(self, **kw).run()['result']

    def test_provisionally_passed_when_t3_or_t4_open(self):
        res = self.reading()
        self.assertEqual(res['reading'], 'provisionally passed')
        self.assertEqual(res['detectors'][GEN]['tests']['t3']['pass'], True)
        self.assertEqual(res['detectors'][ATT]['tests']['t3']['pass'], False)
        self.assertEqual(res['detectors'][GEN]['level'], 'none')
        self.assertEqual(res['detectors'][ATT]['level'], 'none')  # synthetic; the real record says median
        self.assertEqual(res['built_by'], 'LLM-built, no expert judgment')

    def test_passed_needs_t3_and_t4_for_both(self):
        res = self.reading(contents={'t3_read': t3_results(att='PASS'),
                                     'support': support_results('helps', 'helps', 'helps')})
        self.assertEqual(res['reading'], 'passed')
        self.assertFalse(res['odd_state'])

    def test_one_seed_pair_that_helps_is_enough(self):
        sup = support_results('helps', 'helps', 'helps')
        for row in (sup['groups']['citations and notes']['prediction']['seeds']['dimensions'][GEN],):
            for e in row['each'][1:]:
                e['reading'] = 'not decided'
        res = self.reading(contents={'t3_read': t3_results(att='PASS'), 'support': sup})
        self.assertEqual(res['detectors'][GEN]['tests']['t4']['reading'], 'helps')
        self.assertEqual(res['reading'], 'passed')

    def test_failed_on_t1_point(self):
        res = self.reading(contents={'rivals': rivals_run(t1=0.64)})
        self.assertEqual(res['reading'], 'failed')
        self.assertFalse(res['detectors'][GEN]['tests']['t1']['pass'])

    def test_failed_on_t1_interval_low_end_and_rival(self):
        self.assertEqual(self.reading(contents={'rivals': rivals_run(ci_low=0.59)})['reading'], 'failed')
        res = self.reading(contents={'rivals': rivals_run(rival_low=0.599)})
        self.assertEqual(res['reading'], 'failed')
        self.assertFalse(res['detectors'][ATT]['tests']['t1']['pass'])

    def test_boundary_values_pass(self):
        res = self.reading(contents={'rivals': rivals_run(t1=0.65, ci_low=0.60, rival_low=0.60)})
        self.assertTrue(res['detectors'][GEN]['tests']['t1']['pass'])

    def test_failed_on_t2(self):
        self.assertEqual(self.reading(contents={'rivals': rivals_run(undecided=('a', 'b'))})['reading'], 'failed')
        self.assertEqual(self.reading(contents={'rivals': rivals_run(not_distinct=('a',))})['reading'], 'failed')

    def test_failed_on_parked_detector(self):
        res = self.reading(contents={'support': support_results(gen='no gain', ceiling='helps')})
        self.assertEqual(res['detectors'][GEN]['tests']['t4']['reading'], 'no gain')
        self.assertEqual(res['ceiling']['reading'], 'helps')
        self.assertEqual(res['reading'], 'failed')

    def test_odd_state_flagged(self):
        res = self.reading(contents={'support': support_results(gen='helps', ceiling='not decided')})
        self.assertTrue(res['odd_state'])
        self.assertIn('a detector helps while the ceiling does not', ge.render(res))

    def test_every_figure_has_basis(self):
        res = self.reading()
        for det in res['detectors'].values():
            for test in det['tests'].values():
                for fig in test['figures']:
                    for key in ('figure', 'population', 'metric', 'source'):
                        self.assertTrue(str(fig.get(key) or '').strip(), (fig, key))
        stab = {f['figure']: f['value'] for f in res['reported_only'][ATT] if f['figure'].startswith('stability')}
        self.assertEqual(stab['stability between batches, all four writers'], 0.5)  # single generations, EP-37
        for det in res['reported_only'].values():
            for fig in det:
                self.assertIsNone(fig.get('floor'))
                self.assertTrue(fig['source'])

    def test_cautions_travel(self):
        res = self.reading()
        joined = ' '.join(res['cautions'])
        self.assertIn('D-032', joined)
        self.assertIn('EP-37', joined)
        self.assertIn('LLM-built, no expert judgment', joined)

    def test_manifest_carries_record(self):
        run = with_fixture(self).run()
        self.assertEqual(run['manifest']['gate'], ge.gate_id)
        self.assertEqual(run['manifest']['preregistration']['confirmed_by'], 'synthetic-test-fixture')


class Refusals(unittest.TestCase):
    def test_refuses_without_confirmed_record(self):
        fx = with_fixture(self, confirmed=False)
        with self.assertRaises(PreregistrationError):
            fx.run()
        (fx.prereg / f'{ge.gate_id}.json').unlink()
        with self.assertRaises(PreregistrationError):
            fx.run()

    def test_refuses_record_without_rules_or_inputs(self):
        fx = with_fixture(self)
        del fx.record['inputs']
        fx.write_record()
        with self.assertRaises(ge.GateInputError):
            fx.run()

    def test_refuses_on_changed_input_hash(self):
        fx = with_fixture(self)
        path = fx.out / ge.INPUT_PATHS['rivals']
        path.write_text(path.read_text(encoding='utf-8') + ' ', encoding='utf-8')
        with self.assertRaisesRegex(ge.InputHashError, 'rivals'):
            fx.run()

    def test_refuses_on_missing_input_file(self):
        fx = with_fixture(self)
        (fx.out / ge.INPUT_PATHS['support']).unlink()
        with self.assertRaises(ge.MissingInputs) as ctx:
            fx.run()
        self.assertIn('support', str(ctx.exception))

    def test_refuses_on_missing_detector(self):
        run = rivals_run()
        del run['t1'][ATT]
        fx = with_fixture(self, contents={'rivals': run})
        with self.assertRaises(ge.MissingInputs) as ctx:
            fx.run()
        self.assertTrue(any(m['detector'] == ATT and m['figure'] == 't1' for m in ctx.exception.missing))

    def test_refuses_on_level_never_produced(self):
        # The real ep32 run is at the marker alone only; the median level for attribution was never produced.
        fx = with_fixture(self, complete=False)
        with self.assertRaises(ge.MissingInputs) as ctx:
            fx.run()
        missing = ctx.exception.missing
        self.assertTrue(any(m['detector'] == ATT and m['level'] == 'median' and m['figure'] == 't1'
                            for m in missing))
        self.assertTrue(all(m['would_supply'] for m in missing))

    def test_refuses_when_general_level_disagrees_with_d032_read(self):
        fx = with_fixture(self, contents={'t3_read': t3_results(level='MEDIAN')})
        with self.assertRaises(ge.GateInputError):
            fx.run()

    def test_refuses_unknown_detector_in_record(self):
        fx = with_fixture(self, levels={'stance_other_own': 'none'})
        with self.assertRaises(ge.GateInputError):
            fx.run()


class SecondRivalsInput(unittest.TestCase):
    def test_median_rivals_run_supplies_attribution(self):
        fx = with_fixture(self, complete=False)
        rel = 'epistemic-dims/rivals-median/run.json'
        path = fx.out / rel
        path.parent.mkdir(parents=True)
        run = rivals_run(t1=0.80)
        run['t1'][ATT]['raw']['n'] = 170  # the synthetic level table's median count
        path.write_text(json.dumps(run), encoding='utf-8')
        fx.record['inputs']['rivals@median'] = {'path': rel, 'level': 'median',
                                                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        fx.write_record()
        res = fx.run()['result']
        self.assertEqual(res['detectors'][ATT]['tests']['t1']['figures'][0]['value'], 0.80)
        self.assertEqual(res['detectors'][GEN]['tests']['t1']['figures'][0]['value'], 0.72)
        self.assertEqual(res['reading'], 'provisionally passed')

    def test_extra_rivals_role_must_name_its_level(self):
        fx = with_fixture(self)
        fx.record['inputs']['rivals@median'] = {'path': 'x.json', 'level': 'none', 'sha256': '0' * 64}
        fx.write_record()
        with self.assertRaises(ge.GateInputError):
            fx.run()


class Renderer(unittest.TestCase):
    def render(self, **kw):
        return ge.render(with_fixture(self, **kw).run()['result'])

    def test_each_reading_renders_and_lints(self):
        cases = {'provisionally passed': {},
                 'passed': {'contents': {'t3_read': t3_results(att='PASS'),
                                         'support': support_results('helps', 'helps', 'helps')}},
                 'failed': {'contents': {'rivals': rivals_run(t1=0.6)}}}
        for reading, kw in cases.items():
            text = self.render(**kw)
            self.assertEqual(lint(text), [], reading)
            self.assertIn(f'**{reading}**', text)
            self.assertNotIn(SENTINEL, text)
            self.assertIn('LLM-built, no expert judgment', text)
            self.assertIn('D-032', text)
            self.assertIn('EP-37', text)
            self.assertIn('95% CI [', text)

    def test_parked_detector_renders_failed(self):
        text = self.render(contents={'support': support_results(gen='no gain', ceiling='helps')})
        self.assertIn('**failed**', text)
        self.assertIn('parked', text)

    def test_result_structure_holds_no_private_text(self):
        res = with_fixture(self).run()['result']
        self.assertNotIn(SENTINEL, json.dumps(res))


class Rehearsal(unittest.TestCase):
    def test_rehearsal_reads_unconfirmed_record_and_reports_missing(self):
        fx = with_fixture(self, confirmed=False, complete=False)
        rep = ge.rehearse(fx.out, fx.record)
        self.assertEqual(rep['label'], 'rehearsal, not the gate run')
        self.assertIn('median', json.dumps(rep['missing']))
        self.assertIsNone(rep['reading'])
        self.assertEqual(sorted(rep['inputs_found']), sorted(ge.INPUT_PATHS))

    def test_rehearsal_gives_reading_when_complete(self):
        fx = with_fixture(self, confirmed=False)
        rep = ge.rehearse(fx.out, fx.record)
        self.assertEqual(rep['missing'], [])
        self.assertEqual(rep['reading'], 'provisionally passed')


class DraftRecord(unittest.TestCase):
    def test_draft_levels_follow_d030_and_d032(self):
        rec = ge.draft_record({r: {'path': p, 'sha256': '0' * 64} for r, p in ge.INPUT_PATHS.items()})
        self.assertEqual({k: v for k, v in rec['rules']['levels'].items() if k != 'source'}, {GEN: 'none', ATT: 'median'})
        self.assertEqual(rec['inputs']['rivals']['level'], 'none')

    def test_rivals_level_checked_against_level_table(self):
        run = rivals_run()
        run['t1'][GEN]['raw']['n'] = 80  # the median count of the synthetic level table, not the marker-alone one
        with self.assertRaises(ge.GateInputError):
            with_fixture(self, contents={'rivals': run}).run()

    def test_draft_is_unconfirmed_and_names_sources(self):
        rec = ge.draft_record({r: {'path': p, 'sha256': '0' * 64} for r, p in ge.INPUT_PATHS.items()})
        self.assertEqual(rec['confirmed_by'], '')
        text = json.dumps(rec)
        for src in ('D-029', 'D-030 item 2', 'D-030 item 7', 'D-030 item 11', 'D-030 item 12', 'D-032', 'D-031'):
            self.assertIn(src, text)
        self.assertIn('part_2_command', rec)

    def test_tracked_draft_matches_builder(self):
        path = Path(ge.__file__).resolve().parents[1] / 'preregistration' / f'{ge.gate_id}.draft.json'
        tracked = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(tracked['confirmed_by'], '')
        self.assertEqual(tracked, ge.draft_record(tracked['inputs']))
        self.assertEqual(sorted(tracked['inputs']), sorted(ge.INPUT_PATHS))


if __name__ == '__main__':
    unittest.main()
