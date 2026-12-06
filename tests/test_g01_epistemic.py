"""EP-41 part 1: the G-01 gate run for the two detectors, on synthetic frozen outputs only.

LLM-built synthetic fixtures; no corpus text, no real run file, no expert data. The fixture files carry only the
fields the gate reads, shaped like the frozen runs ep32, t3-read-r313, support-ep17, stability-v3-r313,
level-table-r313 and ep30.
"""
import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments.gates import g01_epistemic as ge
from experiments.preregistration import PreregistrationError
from scripts.lint_result import lint

DRAFT_SHA = '266c25c50aca70838dd6236f23523e2592c0a7c0fdb0b7601d0d9027199ed286'  # draft_record at 5918c31 (A68 hard limit)
REAL_RECORD_JSON_PATH = ge._record_json_path
GEN, ATT = 'general_particular', 'attribution_frame'
SENTINEL = 'PRIVATE-SENTENCE-TEXT-SENTINEL'
RIVALS = ('document', 'length', 'past tense', 'negation', 'first person', 'quotation marks', 'determiner share',
          'modal word')


def rivals_run(t1=0.72, ci_low=0.70, rival_low=0.70, undecided=(), not_distinct=()):
    def det(n):
        rivals = {name: {'matched': {'auc': rival_low + 0.01, 'ci': [0.6, 0.8], 'n': n},
                         'removed': {'auc': rival_low, 'ci': [0.6, 0.8], 'n': n}, 'pass': True}
                  for name in RIVALS}
        passed = t1 >= 0.65 and ci_low >= 0.60 and rival_low >= 0.60
        return {'raw': {'auc': t1, 'ci': [ci_low, max(t1, ci_low) + 0.02], 'n': n, 'n_reference': 1000}, 'rivals': rivals,
                'pass': passed, 'failed': [] if passed else ['raw']}
    t2 = {d: {'pass': not not_distinct and len(undecided) <= 1, 'frozen': 'distinct',
              'not_distinct': list(not_distinct), 'undecided_or_too_few': list(undecided)}
          for d in (GEN, ATT)}
    return {'rows_read': 5025, 'kept': 5000, 'documents': 10, 'reference': 1000, 't1': {GEN: det(100), ATT: det(200)}, 't2': t2}


def t3_results(gen='PASS', att='FAIL', level='MARKER ALONE'):
    def reader(rate):
        return {'usable': 30, 'rate': rate, 'yes': round(rate * 30), 'text': SENTINEL}
    groups = {f'{d}/{g}': {'items': 30, 'minimax': reader(r), 'deepseek': reader(r - 0.1)}
              for d, top in ((GEN, 0.9), (ATT, 0.4)) for g, r in (('top', top), ('control', 16 / 30 if d == GEN else 0.2))}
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

    def __init__(self, tmp, contents=None, confirmed=True):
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
        self.assertEqual(res['detectors'][ATT]['level'], 'median')  # D-030 item 7; T1/T2 at the marker alone (D-033)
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
        self.assertIn('a detector helps while the ceiling does not', ge.render(res, revision='0123456789ab'))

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

    def test_refuses_when_general_level_disagrees_with_d032_read(self):
        fx = with_fixture(self, contents={'t3_read': t3_results(level='MEDIAN')})
        with self.assertRaises(ge.GateInputError):
            fx.run()

class Renderer(unittest.TestCase):
    def render(self, **kw):
        return ge.render(with_fixture(self, **kw).run()['result'], revision='0123456789ab')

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
        self.assertIn('architecture', text)
        self.assertIn('stop and rethink the premise', text)
        self.assertIn('planner', text)

    def test_result_structure_holds_no_private_text(self):
        res = with_fixture(self).run()['result']
        self.assertNotIn(SENTINEL, json.dumps(res))


class DraftRecord(unittest.TestCase):
    def test_draft_levels_follow_d030_and_d032(self):
        rec = ge.draft_record({r: {'path': p, 'sha256': '0' * 64} for r, p in ge.INPUT_PATHS.items()})
        self.assertEqual({k: v for k, v in rec['rules']['levels'].items() if k not in ('source', 'applies_to')}, {GEN: 'none', ATT: 'median'})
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
        self.assertNotIn('rivals@', json.dumps(tracked))
        self.assertIn('D-033', json.dumps(tracked))


class Rehearsal(unittest.TestCase):
    def test_rehearsal_gives_reading_under_unconfirmed_record(self):
        fx = with_fixture(self, confirmed=False)
        rep = ge.rehearse(fx.out, fx.record)
        self.assertEqual(rep['label'], 'rehearsal, not the gate run')
        self.assertEqual(rep['missing'], [])
        self.assertEqual(sorted(rep['inputs_found']), sorted(ge.INPUT_PATHS))
        self.assertEqual(rep['reading'], 'provisionally passed')

    def test_rehearsal_reports_missing_file(self):
        fx = with_fixture(self, confirmed=False)
        (fx.out / ge.INPUT_PATHS['support']).unlink()
        rep = ge.rehearse(fx.out, fx.record)
        self.assertIn('support', json.dumps(rep['missing']))
        self.assertIsNone(rep['reading'])


class DraftWording(unittest.TestCase):
    def draft(self):
        return ge.draft_record({r: {'path': p, 'sha256': '0' * 64} for r, p in ge.INPUT_PATHS.items()})

    def test_draft_wording_follows_frozen_t2_rule(self):  # minor 11
        self.assertIn('at most one undecided or too few', self.draft()['threshold'])

    def test_draft_states_d033(self):
        rec = self.draft()
        self.assertIn('D-033', rec['rules']['t1']['population']['source'])
        self.assertIn('D-033', rec['rules']['levels']['applies_to']['source'])
        self.assertEqual(rec['rules']['levels'][ATT], 'median')
        self.assertEqual(rec['rules']['levels'][GEN], 'none')


class D033(unittest.TestCase):
    def test_t1_t2_read_at_marker_alone_for_both(self):
        res = with_fixture(self).run()['result']
        fig = res['detectors'][ATT]['tests']['t1']['figures'][0]
        self.assertEqual(fig['n'], 200)  # the level table's "none" count, not the median one (170)
        self.assertIn('marker alone', fig['population'])
        joined = ' '.join(res['cautions'])
        self.assertIn('D-033', joined)
        self.assertIn('not tested separately', joined)
        self.assertIn('D-033', res['t1_t2_population'])
        self.assertIn('not tested separately', ge.render(res, revision='0123456789ab'))

    def test_coverage_at_level_beside_marker_alone(self):
        res = with_fixture(self).run()['result']
        cov = {f['figure']: f for f in res['reported_only'][ATT] if f['figure'].startswith('coverage')}
        self.assertEqual(cov["coverage at the detector's level"]['n'], 170)
        self.assertEqual(cov['coverage at the marker alone']['n'], 200)

    def test_refuses_extra_rivals_input(self):
        fx = with_fixture(self)
        fx.record['inputs']['rivals@median'] = {'path': 'x.json', 'level': 'median', 'sha256': '0' * 64}
        fx.write_record()
        with self.assertRaises(ge.GateInputError):
            fx.run()


def _rivals_with(mutate):
    run = rivals_run()
    mutate(run)
    return run


class M1RivalRule(unittest.TestCase):
    def run_with(self, mutate):
        return with_fixture(self, contents={'rivals': _rivals_with(mutate)}).run()['result']

    def test_rival_with_no_defined_form_fails_t1(self):
        def m(run):
            for form in ('matched', 'removed'):
                run['t1'][ATT]['rivals']['negation'][form]['auc'] = None
            run['t1'][ATT]['pass'] = False
            run['t1'][ATT]['failed'] = ['negation']
        res = self.run_with(m)
        self.assertFalse(res['detectors'][ATT]['tests']['t1']['pass'])
        self.assertEqual(res['reading'], 'failed')

    def test_one_undefined_form_still_tested_on_the_other(self):
        def m(run):
            run['t1'][ATT]['rivals']['negation']['removed']['auc'] = None
        self.assertTrue(self.run_with(m)['detectors'][ATT]['tests']['t1']['pass'])

    def test_refuses_missing_or_extra_rival(self):
        for mutate in (lambda r: r['t1'][GEN]['rivals'].pop('negation'),
                       lambda r: r['t1'][GEN]['rivals'].__setitem__('extra', r['t1'][GEN]['rivals']['length'])):
            with self.assertRaises(ge.GateInputError):
                self.run_with(mutate)

    def test_refuses_when_own_pass_differs_from_run(self):
        def m(run):
            run['t1'][GEN]['pass'] = False
        with self.assertRaisesRegex(ge.GateInputError, 'differ'):
            self.run_with(m)

    def test_refuses_non_finite_or_malformed(self):  # minor 10: null / NaN AUC and interval ends
        bad = [lambda r: r['t1'][GEN]['raw'].__setitem__('auc', float('nan')),
               lambda r: r['t1'][GEN]['raw'].__setitem__('auc', None),
               lambda r: r['t1'][GEN]['raw'].__setitem__('ci', [float('-inf'), 0.8]),
               lambda r: r['t1'][GEN]['raw'].__setitem__('ci', [None, 0.8]),
               lambda r: r['t1'][GEN]['raw'].__setitem__('ci', [0.7, float('nan')]),
               lambda r: r['t1'][GEN]['raw'].__setitem__('ci', [0.7]),
               lambda r: r['t1'][GEN]['rivals']['length']['matched'].__setitem__('auc', float('inf')),
               lambda r: r['t1'][GEN]['rivals']['length']['matched'].__setitem__('auc', float('nan')),
               lambda r: r['t1'][GEN]['rivals']['length']['matched'].__setitem__('auc', 'high')]
        for i, mutate in enumerate(bad):
            with self.assertRaises(ge.GateInputError, msg=i):
                self.run_with(mutate)

    def test_lowest_form_named(self):
        def m(run):
            run['t1'][GEN]['rivals']['modal word']['removed']['auc'] = 0.61
        fig = self.run_with(m)['detectors'][GEN]['tests']['t1']['figures'][1]
        self.assertEqual(fig['value'], 0.61)
        self.assertIn("'modal word' removed", fig['metric'])


class M2T2NoDefaults(unittest.TestCase):
    def test_refuses_missing_t2_keys(self):
        for key in ('frozen', 'not_distinct', 'undecided_or_too_few', 'pass'):
            def m(run, key=key):
                del run['t2'][GEN][key]
            with self.assertRaises(ge.GateInputError, msg=key):
                with_fixture(self, contents={'rivals': _rivals_with(m)}).run()

    def test_refuses_wrong_types(self):
        def m(run):
            run['t2'][GEN]['not_distinct'] = 'a'
        with self.assertRaises(ge.GateInputError):
            with_fixture(self, contents={'rivals': _rivals_with(m)}).run()

    def test_refuses_when_own_t2_differs_from_run(self):
        def m(run):
            run['t2'][GEN]['pass'] = False
        with self.assertRaisesRegex(ge.GateInputError, 'differ'):
            with_fixture(self, contents={'rivals': _rivals_with(m)}).run()


class M3RecordBound(unittest.TestCase):
    def refuses(self, change, name):
        fx = with_fixture(self)
        change(fx.record)
        fx.write_record()
        with self.assertRaisesRegex(ge.GateInputError, name):
            fx.run()

    def test_other_floors_refuse(self):
        self.refuses(lambda r: r['rules']['t1'].update(point_min=0.5), 'point_min')
        self.refuses(lambda r: r['rules']['t1'].update(rival_min=0.4), 'rival_min')
        self.refuses(lambda r: r['rules']['t2'].update(undecided_max=3), 'undecided_max')

    def test_other_levels_or_detectors_refuse(self):
        self.refuses(lambda r: r['rules']['levels'].update({ATT: 'none'}), 'levels')
        self.refuses(lambda r: r['rules']['detectors'].update(value=[GEN]), 'detectors')

    def test_missing_rule_refuses_without_key_error(self):
        for key in ('t3', 't4', 'reading', 't2', 'ceiling'):
            self.refuses(lambda r, key=key: r['rules'].pop(key), key)

    def test_altered_text_refuses(self):
        self.refuses(lambda r: r['rules']['t4'].update(rule='helps always'), 't4')
        self.refuses(lambda r: r.update(threshold='other'), 'threshold')

    def test_malformed_record_refuses(self):
        for change in (lambda r: r.update(rules=[]), lambda r: r['inputs'].update(rivals='x'),
                       lambda r: r['rules'].update(t1=None)):
            fx = with_fixture(self)
            change(fx.record)
            fx.write_record()
            with self.assertRaises(ge.GateInputError):
                fx.run()

    def test_minor7_cross_checks_refuse_when_key_absent(self):
        lt = level_table()
        del lt['tables'][GEN]['none']
        with self.assertRaises(ge.GateInputError):
            with_fixture(self, contents={'levels': lt}).run()
        t3 = t3_results()
        del t3['level']['reading']
        with self.assertRaises(ge.GateInputError):
            with_fixture(self, contents={'t3_read': t3}).run()


class RenderDetails(unittest.TestCase):
    def test_method_threshold_and_d032_wording(self):
        res = with_fixture(self).run()['result']
        text = ge.render(res, revision='0123456789abcdef')
        self.assertIn('0123456789abcdef', text)
        self.assertIn(ge.INPUT_PATHS['rivals'], text)
        self.assertIn('synthetic-test-fixture', text)
        self.assertIn('2026-01-01T00:00:00Z', text)
        joined = ' '.join(res['cautions'])
        for words in ('0.367', '30 against 30', '0.12 to 0.56', 'about half the time', 'nine in ten'):
            self.assertIn(words, joined)
        self.assertEqual(lint(text), [])


class _MainSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.fx = Fixture(tmp.name)
        for patcher in (mock.patch.object(ge, 'PREREG_ROOT', self.fx.prereg, create=True),
                        mock.patch.object(ge, '_revision', return_value='0123456789ab', create=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.repo = self.tmp / 'repo'  # stands in for the checkout the run is made in (H6)
        (self.repo / 'experiments' / 'results').mkdir(parents=True)
        (self.repo / '.git').mkdir()
        self.js = self.tmp / 'res' / 'result.json'
        for patcher in (mock.patch.object(ge, 'REPO_ROOT', self.repo),
                        mock.patch.object(ge, '_record_json_path', return_value=self.js.resolve())):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.md = self.repo / 'experiments' / 'results' / 'G-01.md'

    def main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return ge.main(list(argv))
            except SystemExit as stop:
                return stop.code

    def run_cmd(self, *extra):
        return self.main('run', '--root', str(self.fx.out), '--json', str(self.js), '--markdown', str(self.md), *extra)


class Main(_MainSetup):
    def test_run_writes_both(self):
        self.assertEqual(self.run_cmd(), 0)
        self.assertEqual(json.loads(self.js.read_text())['result']['reading'], 'provisionally passed')
        self.assertIn('0123456789ab', self.md.read_text())

    def test_run_has_no_prereg_root(self):  # minor 4
        self.assertNotEqual(self.run_cmd('--prereg-root', str(self.fx.prereg)), 0)
        self.assertFalse(self.js.exists())

    def test_run_refuses_existing_targets(self):  # minor 5
        for target, other in ((self.js, self.md), (self.md, self.js)):
            for p in (self.js, self.md):
                if p.exists():
                    p.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('old', encoding='utf-8')
            self.assertNotEqual(self.run_cmd(), 0)
            self.assertEqual(target.read_text(), 'old')
            self.assertFalse(other.exists())

    def test_run_refuses_dirty_checkout(self):  # minor 8
        with mock.patch.object(ge, '_revision', side_effect=ge.GateInputError('dirty checkout')):
            self.assertNotEqual(self.run_cmd(), 0)
        self.assertFalse(self.js.exists() or self.md.exists())

    def test_run_refuses_unconfirmed(self):
        self.fx.record.update(confirmed_by='', confirmed_at='')
        self.fx.write_record()
        with self.assertRaises(PreregistrationError):
            self.run_cmd()
        self.assertFalse(self.js.exists() or self.md.exists())

    def test_rehearse_writes_outside_repo(self):
        rec = self.tmp / 'draft.json'
        rec.write_text(json.dumps({**self.fx.record, 'confirmed_by': '', 'confirmed_at': ''}), encoding='utf-8')
        out = self.tmp / 'reh.json'
        self.assertEqual(self.main('rehearse', '--root', str(self.fx.out), '--record', str(rec), '--json', str(out)), 0)
        self.assertEqual(json.loads(out.read_text())['reading'], 'provisionally passed')

    def test_rehearse_refuses_json_in_repo(self):  # minor 6
        rec = self.tmp / 'draft.json'
        rec.write_text(json.dumps(self.fx.record), encoding='utf-8')
        inside = Path(ge.__file__).resolve().parents[2] / 'experiments' / 'results' / 'rehearsal-should-not-exist.json'
        self.assertNotEqual(self.main('rehearse', '--root', str(self.fx.out), '--record', str(rec),
                                      '--json', str(inside)), 0)
        self.assertFalse(inside.exists())


# --- EP-41 part 2: hardening H1 to H8 (minors 1 to 8 of the second strong-model review on PR #909) ---------------

class H1MissingLevelTable(unittest.TestCase):
    def test_rehearse_lists_missing_level_table(self):
        fx = with_fixture(self, confirmed=False)
        (fx.out / ge.INPUT_PATHS['levels']).unlink()
        rep = ge.rehearse(fx.out, fx.record)
        self.assertIn('levels', [m['figure'] for m in rep['missing']])
        self.assertIsNone(rep['reading'])


class H2RivalForms(unittest.TestCase):
    def run_with(self, mutate):
        return with_fixture(self, contents={'rivals': _rivals_with(mutate)}).run()['result']

    def test_absent_or_non_object_form_refuses(self):
        for i, mutate in enumerate((lambda r: r['t1'][GEN]['rivals']['length'].pop('removed'),
                                    lambda r: r['t1'][GEN]['rivals']['length'].__setitem__('matched', None),
                                    lambda r: r['t1'][GEN]['rivals']['length'].__setitem__('matched', 0.7),
                                    lambda r: r['t1'][GEN]['rivals'].__setitem__('length', [0.7, 0.7]),
                                    lambda r: r['t1'][GEN]['rivals']['length']['matched'].pop('auc'))):
            with self.assertRaises(ge.GateInputError, msg=i):
                self.run_with(mutate)

    def test_null_auc_in_present_form_stays_undefined(self):
        def m(run):
            run['t1'][GEN]['rivals']['length']['matched']['auc'] = None
        self.assertTrue(self.run_with(m)['detectors'][GEN]['tests']['t1']['pass'])


class H3T4Entries(unittest.TestCase):
    def test_non_object_each_entry_refuses(self):
        for bad in ('helps', None, 3, ['helps']):
            sup = support_results()
            sup['groups']['citations and notes']['prediction']['seeds']['dimensions'][GEN]['each'][0] = bad
            with self.assertRaises(ge.GateInputError, msg=repr(bad)):
                with_fixture(self, contents={'support': sup}).run()
        sup = support_results()
        sup['groups']['citations and notes']['prediction']['seeds']['ceiling']['each'][2] = 'x'
        with self.assertRaises(ge.GateInputError):
            with_fixture(self, contents={'support': sup}).run()


class H4T3Readings(unittest.TestCase):
    def test_known_readings_accepted_only_pass_meets(self):
        for reading in ('FAIL', 'NOT DECIDED', 'CANNOT BE READ'):
            res = with_fixture(self, contents={'t3_read': t3_results(att=reading)}).run()['result']
            self.assertFalse(res['detectors'][ATT]['tests']['t3']['pass'])
            self.assertEqual(res['detectors'][ATT]['tests']['t3']['reading'], reading)

    def test_unknown_reading_refuses(self):
        for reading in ('pass', 'PASSED', 'MAYBE', ''):
            with self.assertRaises(ge.GateInputError, msg=reading):
                with_fixture(self, contents={'t3_read': t3_results(gen=reading)}).run()


class H5ReportedOnly(unittest.TestCase):
    def refuses(self, role, mutate):
        content = FILES[role]()
        mutate(content)
        with self.assertRaises(ge.GateInputError):
            with_fixture(self, contents={role: content}).run()

    def test_absent_stability_keys_refuse(self):
        self.refuses('stability', lambda s: s['stability']['ep21'][GEN]['between_writers'].pop('min'))
        self.refuses('stability', lambda s: s['stability']['ep21_all_writers'].pop(ATT))
        self.refuses('stability', lambda s: s.pop('kept'))

    def test_absent_pole_keys_refuse(self):
        self.refuses('documents', lambda d: d['poles'][ATT].pop('high_vs_free'))
        for key in ('lowest_document', 'documents_counted', 'lowest_area', 'areas_counted', 'n_reference'):
            self.refuses('documents', lambda d, key=key: d['poles'][GEN]['high_vs_free'].pop(key))

    def test_absent_coverage_keys_refuse(self):
        self.refuses('levels', lambda t: t['tables'][ATT]['median'].pop('coverage_after'))
        self.refuses('levels', lambda t: t['tables'][ATT]['median'].pop('kept_after'))
        self.refuses('levels', lambda t: t.pop('kept'))

    def test_no_none_rendered(self):
        res = with_fixture(self).run()['result']
        for det in (GEN, ATT):
            self.assertEqual(len(res['reported_only'][det]), 8)
            for f in res['reported_only'][det]:
                self.assertIsNotNone(f['value'], f['figure'])


class H6Paths(_MainSetup):
    def test_rehearse_refuses_json_under_any_checkout(self):
        other = self.tmp / 'other-checkout'
        (other / 'deep').mkdir(parents=True)
        (other / '.git').write_text('gitdir: /elsewhere\n', encoding='utf-8')  # a worktree's .git file
        rec = self.tmp / 'draft.json'
        rec.write_text(json.dumps(self.fx.record), encoding='utf-8')
        target = other / 'deep' / 'reh.json'
        self.assertNotEqual(self.main('rehearse', '--root', str(self.fx.out), '--record', str(rec),
                                      '--json', str(target)), 0)
        self.assertFalse(target.exists())

    def test_run_refuses_markdown_outside_results(self):
        self.md = self.tmp / 'G-01.md'
        self.assertNotEqual(self.run_cmd(), 0)
        self.assertFalse(self.md.exists() or self.js.exists())

    def test_run_refuses_json_other_than_record_command(self):
        for other in (self.repo / 'experiments' / 'results' / 'result.json', self.tmp / 'elsewhere' / 'result.json'):
            self.js = other
            self.assertNotEqual(self.run_cmd(), 0)
            self.assertFalse(self.md.exists() or self.js.exists())

    def test_record_json_path_is_the_part_2_command_path(self):
        want = Path('/work/embed-write/output/epistemic-dims/g01-run/result.json').resolve()
        self.assertEqual(REAL_RECORD_JSON_PATH(), want)
        self.assertIn(f'--json {want} ', ge.PART_2_COMMAND)


class H7AtomicWrites(_MainSetup):
    def test_markdown_parent_created(self):
        import shutil
        shutil.rmtree(self.repo / 'experiments' / 'results')
        self.assertEqual(self.run_cmd(), 0)
        self.assertTrue(self.md.exists() and self.js.exists())

    def test_failed_write_leaves_neither_target(self):
        real = Path.write_text

        def failing(path, text, *a, **kw):
            if path.name.startswith('.G-01.md'):
                raise OSError('disk full')
            return real(path, text, *a, **kw)
        with mock.patch.object(Path, 'write_text', failing):
            with self.assertRaises(OSError):
                self.run_cmd()
        self.assertFalse(self.js.exists() or self.md.exists())
        self.assertEqual([p for p in self.js.parent.iterdir()] if self.js.parent.exists() else [], [])
        self.assertEqual(list(self.md.parent.iterdir()), [])


class H8Caution(unittest.TestCase):
    def test_lift_checked_against_t3_input(self):
        t3 = t3_results()
        t3['groups'][f'{GEN}/control']['minimax'].update(yes=10, rate=10 / 30)
        with self.assertRaisesRegex(ge.GateInputError, 'D-032'):
            with_fixture(self, contents={'t3_read': t3}).run()

    def test_confirmed_after_run_start_refuses(self):
        fx = with_fixture(self)
        fx.record['confirmed_at'] = '2999-01-01T00:00:00Z'
        fx.write_record()
        with self.assertRaisesRegex(ge.GateInputError, 'confirmed_at'):
            fx.run()


class DraftRecordUnchanged(unittest.TestCase):
    def test_draft_record_output_frozen(self):
        # sha256 of draft_record at 5918c31 for fixed hashes; the hardening must not change the record (A68).
        inputs = {role: {'path': p, 'sha256': str(i) * 64} for i, (role, p) in enumerate(ge.INPUT_PATHS.items())}
        body = json.dumps(ge.draft_record(inputs), sort_keys=True).encode('utf-8')
        self.assertEqual(hashlib.sha256(body).hexdigest(), DRAFT_SHA)


class EP42Minors(unittest.TestCase):
    def rendered(self, **contents):
        return ge.render(with_fixture(self, contents=contents).run()['result'], revision='synthetic')

    def test_population_explains_drops_and_t2_n(self):
        run = rivals_run()
        run['rows_read'] = 5025
        text = self.rendered(rivals=run)
        self.assertIn('25 exact duplicate rows removed', text)
        self.assertIn('T2 distinct (EP-27 rule): distinct, n=5000', text)

    def test_every_rival_form_prints_its_n_even_when_undefined(self):
        run = rivals_run()
        run['t1'][GEN]['rivals']['length']['removed'].update(auc=None, n=17)
        text = self.rendered(rivals=run)
        for name in RIVALS:
            for form in ('matched', 'removed'):
                n = 17 if (name, form) == ('length', 'removed') else 100
                self.assertRegex(text, rf'T1 rival {name} {form}: [^\n]*n={n}\b')
        self.assertIn('16 forms hold about 14 distinct tests', text)
        self.assertIn('negation matched and removed forms use the same pairs', text)

    def test_interval_is_loaded_from_hash_pinned_input(self):
        text = self.rendered()
        self.assertIn('g01_d032_caution.json', text)
        path = Path(ge.__file__).with_name('g01_d032_caution.json')
        original = path.read_bytes()
        read_bytes = Path.read_bytes
        with mock.patch.object(Path, 'read_bytes', autospec=True) as read:
            read.side_effect = lambda p: original + b' ' if p == path else read_bytes(p)
            with self.assertRaisesRegex(ge.InputHashError, 'D-032'):
                self.rendered()

    def test_interval_value_comes_from_frozen_file(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'caution.json'
        path.write_text(json.dumps({'interval': [0.2, 0.6], 'source': 'synthetic', 'basis': 'synthetic'}))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with mock.patch.object(ge, 'D032_CAUTION_PATH', path), mock.patch.object(ge, 'D032_CAUTION_SHA256', digest):
            self.assertIn('interval about 0.2 to 0.6', self.rendered())

    def test_missing_t3_reader_refuses_for_every_group(self):
        for det in (GEN, ATT):
            for group in ('top', 'control'):
                for reader in ('minimax', 'deepseek'):
                    with self.subTest(det=det, group=group, reader=reader):
                        t3 = t3_results()
                        del t3['groups'][f'{det}/{group}'][reader]
                        with self.assertRaisesRegex(ge.GateInputError, f'{det}/{group}.*{reader}'):
                            self.rendered(t3_read=t3)

    def test_t3_fail_and_ceiling_counts_are_plain_text(self):
        text = self.rendered()
        self.assertIn('**T3: FAIL**', text)
        self.assertIn('0 helps, 0 no gain, 10 not decided', text)
        self.assertNotIn("{'", text)

    def test_registry_title_matches_result_and_keeps_status(self):
        import tomllib
        registry = tomllib.loads(Path(ge.__file__).with_name('registry.toml').read_text())
        gate = next(g for g in registry['gate'] if g['id'] == 'G-01')
        title = self.rendered().splitlines()[0].split(' — ', 1)[1]
        self.assertEqual(gate['title'], title)
        self.assertEqual(gate['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
