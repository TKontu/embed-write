"""MV-10 harness: synthetic data only; no provider call, no corpus text."""
import copy
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments.trial_provider import TrialProviderError


def _record(root: Path, inputs=None, counts=None):
    rec = {'gate': 'moves_zones', 'threshold': 't', 'metric': 'm', 'confirmed_by': 'synthetic test record',
           'confirmed_at': '2026-12-06T00:00:00Z', 'inputs': inputs or {}}
    if counts is not None:
        rec['promoted_counts'] = counts
    root.mkdir(parents=True, exist_ok=True)
    (root / 'moves_zones.json').write_text(json.dumps(rec))
    return rec


def _rows(doc, key, sizes, start=0, index=1, path=()):
    """Membership rows: one section with paragraphs of the given frame sizes."""
    out, n = [], start
    for p, size in enumerate(sizes):
        for o in range(size):
            out.append({'sentence_id': f'{doc}:{key}{p}{o}', 'doc_id': doc, 'section_key': f'{doc}#{key}',
                        'paragraph': 10 * index + p, 'ordinal': o, 'paragraph_size_frame': size,
                        'paragraph_size_source': size, 'source_section_index': index,
                        'source_section_path': list(path)})
            n += 1
    return out


class RecordTest(unittest.TestCase):
    def test_every_stage_refuses_without_the_record(self):
        with tempfile.TemporaryDirectory() as t:
            empty = Path(t) / 'records'
            empty.mkdir()
            for cmd in (['freeze'], ['dev'], ['freeze-zones', '--zones', 'z.json'], ['main'], ['read']):
                with self.assertRaises(SystemExit) as cm:
                    mz.main(cmd + ['--root', t, '--out', str(Path(t) / 'out'), '--record-root', str(empty)])
                self.assertIn('refused', str(cm.exception.code))
            self.assertFalse((Path(t) / 'out').exists())

    def test_input_hash_checked_and_absent_entry_fails_closed(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / 'f.txt').write_text('x')
            good = {'path': 'f.txt', 'sha256': mi.ec.sha256(root / 'f.txt')}
            self.assertEqual(mz.check_inputs({'inputs': {'membership': good}}, root, ['membership']),
                             {'membership': root / 'f.txt'})
            with self.assertRaises(SystemExit):
                mz.check_inputs({'inputs': {'membership': dict(good, sha256='0' * 64)}}, root, ['membership'])
            with self.assertRaises(SystemExit):
                mz.check_inputs({'inputs': {}}, root, ['membership'])
            with self.assertRaises(SystemExit):  # a bare hash is not an entry
                mz.record_input({'inputs': {'membership': good['sha256']}}, 'membership', root)

    def test_record_keys_are_read_as_they_are(self):
        with self.assertRaises(SystemExit) as cm:  # the old names are not the record's
            mz.input_names({'inputs': {'mv09 freeze.json': {}, 'inventory.json': {}}})
        self.assertIn('mv09_freeze', str(cm.exception.code))
        names = mz.input_names({'inputs': {**{k: {} for k in mz.INPUT_KEYS}, 'ep52_scores': 'prose', 'note': 'n'}})
        self.assertEqual(sorted(names), sorted(mz.INPUT_KEYS))

    def test_base_absolute_repository_and_default(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(mz.entry_path({'path': 'a/b'}, t), Path(t) / 'a/b')
            self.assertEqual(mz.entry_path({'path': 'x.json', 'base': 'repository (tracked)'}, t), mz.REPO / 'x.json')
            self.assertEqual(mz.entry_path({'path': t, 'base': 'absolute (outside the output root)'}, '/nowhere'),
                             Path(t))
            with self.assertRaises(SystemExit):
                mz.entry_path({'path': 'rel', 'base': 'absolute'}, t)

    def test_converted_sources_by_the_record_manifest_rule(self):
        import hashlib
        with tempfile.TemporaryDirectory() as t:
            conv = Path(t) / 'conv'
            (conv / 'a').mkdir(parents=True)
            (conv / 'a' / 'x.md').write_text('1')
            (conv / 'b.md').write_text('2')
            (conv / 'skip.txt').write_text('not a source')
            lines = ''.join(f'{r}\0{mi.ec.sha256(conv / r)}\n' for r in sorted(['a/x.md', 'b.md']))
            want = hashlib.sha256(lines.encode()).hexdigest()
            entry = {'path': str(conv), 'base': 'absolute', 'files': 2, 'manifest_sha256': want}
            rec = {'inputs': {'converted_sources': entry}}
            self.assertEqual(mz.check_inputs(rec, '/nowhere', ['converted_sources']), {'converted_sources': conv})
            with self.assertRaises(SystemExit):  # the file count is checked too
                mz.check_inputs({'inputs': {'converted_sources': dict(entry, files=3)}}, '/x', ['converted_sources'])
            (conv / 'b.md').write_text('changed')
            with self.assertRaises(SystemExit):
                mz.check_inputs(rec, '/nowhere', ['converted_sources'])

    def test_promoted_counts_read_from_the_record_eligibility_rules(self):
        c = {'eligible_sections': 5, 'eligible_documents': 2}
        self.assertEqual(mz.promoted_counts({'rules': {'eligibility': {'promoted_counts': c}}}), c)
        for bad in ({'promoted_counts': {'sections': 5, 'documents': 2}}, {'rules': {}},
                    {'rules': {'eligibility': {'promoted_counts': {'sections': 5}}}}):
            with self.assertRaises(SystemExit):
                mz.promoted_counts(bad)


class EligibilityTest(unittest.TestCase):
    def setUp(self):
        self.rows = (_rows('d1', 'a', [4, 3, 3])            # 10 sentences, 3 paragraphs: eligible
                     + _rows('d1', 'b', [5, 4], index=2)     # 2 paragraphs: out
                     + _rows('d1', 'c', [3, 3, 2], index=3)  # 8 sentences: out
                     + _rows('d2', 'a', [14, 14, 13])        # 41 sentences: out
                     + _rows('d2', 'b', [14, 13, 13], index=2)  # 40: eligible
                     + _rows('d3', 'a', [4, 4, 4]))          # touched by MV-09: out
        self.secs = mz.sections_of(self.rows, excluded={'d3:a00'})

    def test_limits_and_mv09_exclusion(self):
        self.assertEqual(mz.eligible(self.secs), [('d1', 'd1#a'), ('d2', 'd2#b')])

    def test_every_promoted_count_re_derived_and_compared(self):
        keys = mz.eligible(self.secs)
        area = {'d1': 'x', 'd2': 'y', 'd3': 'x'}
        have = mz.derive_counts(self.secs, keys, area, {'unmapped': {'paragraph:not_found': 3}})
        self.assertEqual({k: have[k] for k in ('sections_with_mapped_sentences', 'sections_free_of_mv09_draws_1_to_3',
                                               'eligible_sections', 'eligible_documents',
                                               'eligible_documents_per_area', 'documents_with_one_eligible_section',
                                               'eligible_sections_in_the_8_largest_documents', 'mapped_sentences',
                                               'unmapped_sentences')},
                         {'sections_with_mapped_sentences': 6, 'sections_free_of_mv09_draws_1_to_3': 5,
                          'eligible_sections': 2, 'eligible_documents': 2,
                          'eligible_documents_per_area': {'x': 1, 'y': 1}, 'documents_with_one_eligible_section': 2,
                          'eligible_sections_in_the_8_largest_documents': 2, 'mapped_sentences': 120,
                          'unmapped_sentences': 3})
        self.assertEqual(have['sentences_per_eligible_section'], 'quartiles 17.5 / 25 / 32.5, mean 25.0')
        self.assertEqual(mz.check_counts(have, dict(have)), sorted(have))
        for k, v in (('eligible_documents_per_area', {'x': 2}), ('mapped_sentences', 130),
                     ('paragraphs_per_eligible_section', 'other text'), ('not_derived_here', 1)):
            with self.assertRaises(SystemExit) as cm:
                mz.check_counts(have, dict(have, **{k: v}))
            self.assertIn(k, str(cm.exception.code))

    def test_parent_gaps_and_wholeness(self):
        rows = _rows('d', 'p', [2, 2, 2], index=1) + _rows('d', 'c', [3, 3, 3, 1], index=2, path=[1])
        rows[0]['paragraph_size_source'] = 4  # paragraph 10 has 2 source sentences not in the frame
        rows = [r for r in rows if r['paragraph'] != 21]  # paragraph index gap in section c
        secs = mz.sections_of(rows)
        self.assertTrue(secs[('d', 'd#p')]['parent'])
        self.assertFalse(secs[('d', 'd#c')]['parent'])
        self.assertEqual(mz.gaps(secs[('d', 'd#p')]), {'non_frame_sentences': [2, 0, 0], 'non_frame_paragraphs': 0,
                                                       'child_sections': True})
        self.assertEqual(mz.gaps(secs[('d', 'd#c')])['non_frame_paragraphs'], 1)
        self.assertEqual(mz.wholeness(secs, list(secs)), {'non_frame_sentences': 1, 'non_frame_paragraphs': 1,
                                                          'child_sections': 1})

    def test_conditions(self):
        area = {f'x{i}': f'a{i % 7}' for i in range(40)}
        main = [(f'x{i}', 's') for i in range(30)] + [('x0', 't'), ('x1', 't'), ('x2', 't'), ('x3', 't'),
                                                      ('x4', 't'), ('x5', 't'), ('x6', 't'), ('x7', 't')]
        dev = [(f'x{30 + i % 8}', f's{i}') for i in range(10)]
        self.assertEqual(mz.conditions(dev, main, area), [])
        self.assertEqual(len(mz.conditions(dev[:9], main[:37], area)), 2)
        self.assertTrue(any('share' in f for f in mz.conditions(dev, main + [('x30', 'u')], area)))


def _population(seed=0):
    """Synthetic eligible keys: 7 areas, 38 documents, 479 sections (the design-time shape)."""
    per_area = {'engineering': 9, 'social-science': 9, 'computing': 7, 'biology': 4, 'top10': 4, 'physics': 3,
                'essays': 2}
    area_of, docs = {}, []
    for a, n in per_area.items():
        for i in range(n):
            d = f'{a}/doc{i:02d}'
            area_of[d] = a
            docs.append(d)
    rng = np.random.default_rng(seed)
    counts = [1] * 11 + [3] * 19 + [53] * 8
    rng.shuffle(counts)
    keys = [(d, f'{d}#{j:03d}') for d, c in zip(sorted(docs), counts) for j in range(c)]
    return keys, area_of


class DrawTest(unittest.TestCase):
    def test_draws_follow_the_quota_and_are_disjoint_and_reproducible(self):
        keys, area_of = _population()
        dev, main = mz.draw(keys, area_of)
        self.assertEqual((dev, main), mz.draw(list(reversed(keys)), area_of))  # input order does not matter
        dev_docs = {d for d, _ in dev}
        self.assertEqual(len(dev), 10)
        self.assertEqual(len(dev_docs), 8)
        quota = {a: sum(area_of[d] == a for d in dev_docs) for a in set(area_of.values())}
        self.assertEqual(quota, {'engineering': 2, 'social-science': 2, 'computing': 2, 'biology': 1, 'top10': 1,
                                 'physics': 0, 'essays': 0})
        main_docs = {d for d, _ in main}
        self.assertFalse(dev_docs & main_docs)
        self.assertEqual(len(main_docs), 30)
        self.assertEqual(len(main), 40)
        self.assertEqual(len(set(main)), 40)
        self.assertEqual(mz.conditions(dev, main, area_of), [])
        self.assertEqual(main, sorted(main))

    def test_first_dev_choice_is_the_stated_rng_sequence(self):
        keys, area_of = _population()
        rng = np.random.default_rng(10101)
        eng = sorted(d for d in area_of if area_of[d] == 'engineering')
        want = sorted(eng[i] for i in rng.choice(len(eng), size=2, replace=False))
        dev, _ = mz.draw(keys, area_of)
        self.assertEqual(sorted({d for d, _ in dev} & set(eng)), want)

    def test_short_population_fails_the_floors_not_the_draw(self):
        keys, area_of = _population()
        keys = [k for k in keys if area_of[k[0]] != 'essays']
        dev, main = mz.draw(keys, area_of)
        self.assertTrue(mz.conditions(dev, main, area_of))

    def test_reread_and_folds(self):
        keys, area_of = _population()
        _, main = mz.draw(keys, area_of)
        rr = mz.reread_draw(main)
        self.assertEqual(len(rr), 10)
        self.assertTrue(set(rr) <= set(main))
        want = sorted(main)
        idx = np.random.default_rng(10102).choice(len(want), size=10, replace=False)
        self.assertEqual(rr, [want[i] for i in sorted(idx)])
        folds = mz.fold_of_documents(d for d, _ in main)
        self.assertEqual(sorted(set(folds.values())), [0, 1, 2, 3, 4])
        self.assertEqual(folds, mz.fold_of_documents(sorted({d for d, _ in main}, reverse=True)))

    def test_planned_calls_and_the_500_stop(self):
        plan = mz.planned_calls([(12, 4)], [(11, 7), (5, 3)], [(11, 7)])
        self.assertEqual(plan['dev_zones'], {'minimax': 1, 'deepseek': 1})
        self.assertEqual(plan['main_moves'], {'minimax': 3 + 1, 'deepseek': 2 + 1})
        self.assertEqual(plan['main_zones'], {'minimax': 2 + 1, 'deepseek': 1 + 1})
        self.assertEqual(plan['reread'], {'minimax': 3 + 2, 'deepseek': 0})
        self.assertEqual(plan['total'], 2 + 7 + 5 + 5 + 10)
        mz.check_plan(500)
        with self.assertRaises(SystemExit):
            mz.check_plan(501)


VIEW = {'heading': 'H', 'paragraphs': [
    {'text': 'Alpha one. Ctx two. Alpha three.', 'frame': ['Alpha one.', 'Alpha three.']},
    {'text': 'Only context here.', 'frame': []},
    {'text': 'Beta one. Beta two.', 'frame': ['Beta one.', 'Beta two.']}]}


class ReadersSeeTest(unittest.TestCase):
    def test_pieces_keep_order_and_show_unmatched_frame_text(self):
        self.assertEqual(mz.paragraph_pieces('A b. C d. E f.', ['A b.', 'E f.']),
                         [('frame', 0), ('context', 'C d.'), ('frame', 1)])
        self.assertEqual(mz.paragraph_pieces('A b.', ['A b.', 'Crossing.']), [('frame', 0), ('frame', 1)])

    def test_move_chunk_numbers_only_its_sentences_and_shows_all_text(self):
        text = mz.render_section(VIEW, 'moves', (1, 3))
        self.assertIn('Alpha one.', text)
        self.assertNotIn('[1] Alpha one.', text)
        self.assertIn('Ctx two.', text)
        self.assertIn('[1] Alpha three.', text)
        self.assertIn('Only context here.', text)
        self.assertIn('[2] Beta one.', text)
        self.assertNotIn('[3]', text)
        self.assertLess(text.index('Alpha three'), text.index('Only context'))

    def test_zone_chunk_numbers_zoned_paragraphs_only(self):
        text = mz.render_section(VIEW, 'zones', (0, 2))
        self.assertIn('[1] Alpha one.', text)
        self.assertIn('[2] Beta one.', text)
        self.assertNotIn('[1] Only', text)
        self.assertIn('Only context here.', text)

    def test_move_prompt_has_one_stated_change(self):
        self.assertEqual(mz.PROMPT_MOVE.replace(mz.SECTION_CONTEXT, mi._CONTEXT), mi.PROMPT_CHECK)
        self.assertNotEqual(mz.PROMPT_MOVE, mi.PROMPT_CHECK)
        p = mz.section_prompt(mz.PROMPT_ZONE, VIEW, 'zones', (0, 2), 'ZONE LIST')
        self.assertIn('ZONE LIST', p)
        self.assertNotIn('{items}', p)
        self.assertIn('12 words', mz.PROMPT_OPEN_ZONE)

    def test_chunks_respect_limits(self):
        self.assertEqual(mz.chunks(11, 5), [(0, 5), (5, 10), (10, 11)])
        jobs = mz.jobs_for(VIEW, ('d', 'k'), 'minimax', 'zones', 13, 'main')
        self.assertEqual([j[4] for j in jobs], [(0, 6), (6, 12), (12, 13)])


class Fake:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class CallsTest(unittest.TestCase):
    def test_off_list_label_is_a_failed_attempt_and_every_attempt_counts(self):
        c = mz.CallCounter(cap=10)
        parse = (lambda r, n: mz.parse_labels(r, n, ['intro', 'claim']))
        f = Fake(['1: intro\n2: banana', 'garbage', '1: intro\n2: claim'])
        got, tries = mz.call_with_retries(f, 'p', parse, 2, c, sleep=lambda s: None)
        self.assertEqual((got, tries, c.used), (['intro', 'claim'], 3, 3))

    def test_three_failed_attempts_leave_every_label_unanswered(self):
        c = mz.CallCounter(cap=10)
        parse = (lambda r, n: mz.parse_labels(r, n, ['intro']))
        got, tries = mz.call_with_retries(Fake(['x', 'y', '1: intro\n2: nope']), 'p', parse, 2, c,
                                          sleep=lambda s: None)
        self.assertEqual((got, tries, c.used), ([None, None], 3, 3))

    def test_outcomes_padded_by_chunk_start(self):
        self.assertEqual(mz.section_labels({5: ['c', 'd'], 0: ['a', 'b']}, 8),
                         ['a', 'b', None, None, None, 'c', 'd', None])
        self.assertEqual(mz.section_labels(None, 2), [None, None])
        with tempfile.TemporaryDirectory() as t:
            with open(Path(t) / 'main.jsonl', 'w') as fh:
                for start, labels in ((10, ['z']), (5, ['y', 'y', 'y', 'y', 'y'])):  # chunk 0 missing
                    fh.write(json.dumps({'event': 'outcome', 'key': f'main:moves:d#k:{start}', 'provider': 'minimax',
                                         'task': 'moves', 'section': ['d', 'k'], 'chunk': [start, start + len(labels)],
                                         'labels': labels}) + '\n')
            raw = mz.outcomes(t, 'main.jsonl')[('main', 'moves', 'minimax', ('d', 'k'))]
            self.assertEqual(mz.section_labels(raw, 11), [None] * 5 + ['y'] * 5 + ['z'])

    def test_cap_stops_and_errors_count(self):
        c = mz.CallCounter(cap=2)
        parse = (lambda r, n: mz.parse_labels(r, n, ['intro']))
        f = Fake([TrialProviderError('t'), '1: intro'])
        got, _ = mz.call_with_retries(f, 'p', parse, 1, c, sleep=lambda s: None)
        self.assertEqual((got, c.used), (['intro'], 2))
        got, tries = mz.call_with_retries(Fake(['1: intro']), 'p', parse, 1, c, sleep=lambda s: None)
        self.assertEqual((got, tries, c.capped), ([None], 0, True))
        c2 = mz.CallCounter(cap=9)
        got, tries = mz.call_with_retries(Fake([TrialProviderError('no', retryable=False)]), 'p', parse, 1, c2)
        self.assertEqual((got, tries), ([None], 1))

    def test_run_jobs_logs_and_resumes(self):
        with tempfile.TemporaryDirectory() as t:
            jobs = mz.jobs_for(VIEW, ('d', 'k'), 'deepseek', 'zones', 2, 'main')
            c = mz.CallCounter(cap=10)
            fake = Fake(['1: intro\n2: other'])
            res = mz.run_jobs(t, 'main.jsonl', jobs, lambda j: 'p',
                              lambda j, r, k: mz.parse_labels(r, k, ['intro']), c, lambda p: fake)
            self.assertEqual(res['calls_total'], 1)
            self.assertEqual(mz.outcomes(t, 'main.jsonl'), {('main', 'zones', 'deepseek', ('d', 'k')):
                                                            {0: ['intro', 'other']}})
            self.assertEqual(mz.calls_so_far(t), 1)
            mz.run_jobs(t, 'main.jsonl', jobs, lambda j: 'p', lambda j, r, k: None, c, lambda p: Fake([]))
            self.assertEqual(mz.calls_so_far(t), 1)

    def test_resume_does_not_skip_the_other_reader(self):
        """Both readers share chunk start 0: one reader's stored outcome must not mark the other reader's job done."""
        with tempfile.TemporaryDirectory() as t:
            parse = lambda j, r, k: mz.parse_labels(r, k, ['intro'])  # noqa: E731
            first = mz.jobs_for(VIEW, ('d', 'k'), 'minimax', 'zones', 2, 'main')
            both = first + mz.jobs_for(VIEW, ('d', 'k'), 'deepseek', 'zones', 2, 'main')
            self.assertEqual(len({j[0] for j in both}), len(both))
            c = mz.CallCounter(cap=10)
            mz.run_jobs(t, 'main.jsonl', first, lambda j: 'p', parse, c, lambda p: Fake(['1: intro\n2: other']))
            called = []

            def factory(p):
                called.append(p)
                return Fake(['1: intro\n2: intro'])
            mz.run_jobs(t, 'main.jsonl', both, lambda j: 'p', parse, c, factory)
            self.assertEqual(called, ['deepseek'])
            got = mz.outcomes(t, 'main.jsonl')
            self.assertEqual(got[('main', 'zones', 'deepseek', ('d', 'k'))], {0: ['intro', 'intro']})
            self.assertEqual(got[('main', 'zones', 'minimax', ('d', 'k'))], {0: ['intro', 'other']})
            self.assertEqual(mz.calls_so_far(t), 2)


ZONES = {'zones': [{'name': 'setup', 'definition': 'd1', 'not': 'n1'},
                   {'name': 'evidence', 'definition': 'd2', 'not': 'n2'}],
         'other': 'anything else', 'procedure': ['Is it setup?', 'Is it evidence?']}


class ZoneFreezeTest(unittest.TestCase):
    def test_shape_validation(self):
        self.assertEqual(mz.validate_zone_file(ZONES), ['setup', 'evidence'])
        bad = [dict(ZONES, zones=[dict(ZONES['zones'][0], name=f'z{i}') for i in range(7)]),
               dict(ZONES, zones=[{'name': 'x', 'definition': 'd'}]),
               dict(ZONES, zones=[dict(ZONES['zones'][0], name='Other')]),
               dict(ZONES, zones=[ZONES['zones'][0], ZONES['zones'][0]]),
               dict(ZONES, procedure=[]), {k: v for k, v in ZONES.items() if k != 'other'}]
        for z in bad:
            with self.assertRaises(SystemExit):
                mz.validate_zone_file(z)

    def test_freeze_zones_command_refuses_a_stale_freeze(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'out'
            out.mkdir()
            (out / 'freeze.json').write_text(json.dumps({'harness_sha256': 'not this script'}))
            (Path(t) / 'z.json').write_text(json.dumps(ZONES))
            with self.assertRaises(SystemExit) as cm:
                mz.main(['freeze-zones', '--root', t, '--out', str(out), '--zones', str(Path(t) / 'z.json')])
            self.assertIn('differs from the freeze', str(cm.exception))
            self.assertFalse((out / 'zones_freeze.json').exists())

    def test_main_calls_refused_before_freeze_two_and_after_a_change(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            with self.assertRaises(SystemExit):
                mz.require_zones_freeze(out)
            zp = out / 'zones.json'
            zp.write_text(json.dumps(ZONES))
            with self.assertRaises(SystemExit):  # no freeze 1 yet
                mz.freeze_zones(out, zp)
            (out / 'freeze.json').write_text('{}')
            rec = mz.freeze_zones(out, zp)
            self.assertIn('setup: d1 Not: n1', rec['prompt_zone'])
            self.assertEqual(mz.require_zones_freeze(out)[1], ZONES)
            with self.assertRaises(SystemExit):
                mz.freeze_zones(out, zp)
            zp.write_text(json.dumps(dict(ZONES, other='changed')))
            with self.assertRaises(SystemExit):
                mz.require_zones_freeze(out)


class StatsTest(unittest.TestCase):
    def test_kappa_not_computable_counts_zero(self):
        C = mz.resample_counts(2, draws=50)
        r = mz.kappa_with_ci(['a', 'a'], ['a', 'a'], [0, 1], C)
        self.assertEqual(r['kappa'], 0.0)
        self.assertEqual(mz.k0(float('nan')), 0.0)

    def test_agreement_intervals_and_paired_difference(self):
        rng = np.random.default_rng(1)
        a = list(rng.choice(['x', 'y', 'z'], 300))
        b = [v if rng.random() < 0.8 else 'x' for v in a]
        doc = list(np.repeat(np.arange(30), 10))
        C = mz.resample_counts(30, draws=200)
        g = mz.agreement(a, b, doc, ['x', 'y', 'z'], C)
        self.assertLessEqual(g['ci'][0], g['kappa'])
        self.assertGreaterEqual(g['ci'][1], g['kappa'])
        self.assertAlmostEqual(g['kappa'], mi.kappa(a, b))
        same = mz.diff_ci(g, g)
        self.assertEqual((same['point'], same['ci']), (0.0, [0.0, 0.0]))
        np.testing.assert_array_equal(mz.resample_counts(30, draws=5)[0],
                                      np.bincount(mi.es.document_draws(30, 5, 10103)[0], minlength=30))

    def test_ami_is_zero_at_chance_and_one_when_identical(self):
        rng = np.random.default_rng(0)
        x = rng.integers(0, 4, 400)
        self.assertAlmostEqual(mz.ami(x, x), 1.0, places=6)
        self.assertLess(abs(mz.ami(x, rng.integers(0, 30, 400))), 0.03)
        self.assertLess(abs(mz.ami(x, np.arange(400))), 1e-6)  # one item per level is no information

    def test_leave_one_out_majority_tie_and_single_rule(self):
        order = ['a', 'b', 'c']
        y = ['a', 'a', 'b', 'c', 'b', 'b']
        unit = [1, 1, 1, 2, 3, 3]
        # item0: others in unit1 = a, b -> tie -> global others (a1 b3 c1) -> b
        # item1: same -> b ; item2: others a, a -> a ; item3: alone -> global others a2 b3 -> b
        # item4: other b -> b ; item5: other b -> b
        self.assertEqual(mz.loo_majority(y, unit, order), ['b', 'b', 'a', 'b', 'b', 'b'])
        self.assertEqual(mz.insample_majority(y, unit, order), ['a', 'a', 'a', 'c', 'b', 'b'])
        self.assertEqual(mz.loo_majority(['a', 'b'], [1, 2], ['b', 'a']), ['b', 'a'])  # tie -> list order

    def test_fold_probe_holds_out_documents_and_extra_rows(self):
        rng = np.random.default_rng(0)
        doc = [f'd{i // 6}' for i in range(60)]
        y = ['p' if i % 2 else 'q' for i in range(60)]
        X = np.array([[1.0, 0] if v == 'p' else [0, 1.0] for v in y]) + 0.05 * rng.normal(size=(60, 2))
        folds = mz.fold_of_documents(doc)
        pred = mz.fold_predict(X, y, doc, folds, ['p', 'q'])
        self.assertEqual(pred, y)
        # extra rows in a test document would teach the wrong answer; they must be left out for that fold
        ex = (np.array([[1.0, 0]] * 50), ['q'] * 50, ['d0'] * 50)
        pred2 = mz.fold_predict(X, y, doc, folds, ['p', 'q'], extra=ex)
        self.assertEqual(pred2[:6], y[:6])

    def test_bins(self):
        self.assertEqual(mz.quantile_bins(list(range(10))), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual([mz.ordinal_bin(i, 3, 3) for i in range(3)], [0, 1, 2])
        self.assertEqual([mz.paragraph_length_bin(n) for n in (1, 2, 3, 4, 5, 9)], ['1', '2', '3-4', '3-4', '5+', '5+'])

    def test_only_headings(self):
        sec = ['s1', 's1', 's2', 's2', 's3', 's3', 's4', 's4', 's5']
        flat = ['a', 'a', 'b', 'b', 'a', 'a', 'b', 'b', 'a']
        self.assertTrue(mz.only_headings(sec, flat, 0.7, 0.1)['a'])  # no section varies
        vary = ['a', 'b', 'b', 'b', 'a', 'a', 'b', 'b', 'a']  # 1 of 4 counted sections varies: 25 %, not under
        r = mz.only_headings(sec, vary, 0.7, 0.64)
        self.assertEqual((r['a'], r['b'], r['holds']), (False, False, False))
        self.assertTrue(mz.only_headings(sec, vary, 0.7, 0.65)['b'])
        self.assertTrue(mz.only_headings(['s1', 's2'], ['a', 'b'], 0.7, 0.0)['a'])  # no section with 2 agreed

    def test_reread_unsteady_and_not_readable(self):
        C = mz.resample_counts(4, draws=100)
        doc = [i % 4 for i in range(40)]
        first = ['a', 'b'] * 20
        same = mz.reread_reading(first, list(first), list(first), doc, ['a', 'b'], C)
        self.assertTrue(same['readable'])
        self.assertFalse(same['unsteady'])
        noisy = ['a'] * 40
        bad = mz.reread_reading(first, noisy, list(first), doc, ['a', 'b'], C)
        self.assertTrue(bad['unsteady'])
        half = mz.reread_reading(first, [None] * 21 + first[21:], list(first), doc, ['a', 'b'], C)
        self.assertFalse(half['readable'])
        self.assertTrue(half['unsteady'])

    def test_level_readings_on_synthetic_items(self):
        rng = np.random.default_rng(3)
        n, labels = 240, ['x', 'y', 'other']
        truth = list(rng.choice(['x', 'y', 'other'], n))
        a = list(truth)
        b = [t if rng.random() < 0.85 else 'other' for t in truth]
        a[0] = None
        doc_id = [f'd{i % 12}' for i in range(n)]
        dense = {d: i for i, d in enumerate(sorted(set(doc_id)))}
        items = {'a': a, 'b': b, 'doc': [dense[d] for d in doc_id], 'doc_id': doc_id,
                 'section': [f's{i // 6}' for i in range(n)]}
        rivals = {'position': [[i % 5 for i in range(n)], [i % 10 for i in range(n)]],
                  'area': [['ar'] * n], 'length': [mz.quantile_bins(rng.random(n))]}
        X = np.array([[t == 'x', t == 'y', t == 'other'] for t in truth], float) + 0.1 * rng.normal(size=(n, 3))
        C = mz.resample_counts(12, draws=100)
        res = mz.level_readings(items, labels, C, mz.fold_of_documents(doc_id), rivals, probe_X=X, level='moves')
        self.assertEqual(res['both_answered'], n - 1)
        self.assertGreater(res['readers']['kappa'], 0.6)
        self.assertEqual(set(res['reader_beyond_rival']), {'position', 'area', 'length', 'heading', 'document'})
        self.assertEqual(res['rivals_not_beaten'], [])
        self.assertIn('heading_insample', res['rivals'])
        self.assertEqual(res['probe']['line'], 'probe recovers moves')
        self.assertAlmostEqual(res['unanswered_share']['minimax'], 1 / n)
        json.dumps(mz.strip(res))

    def test_probe_line_names_its_level(self):
        self.assertEqual(mz.probe_line(0.1, True, 'zones'), 'probe recovers zones')
        self.assertEqual(mz.probe_line(0.1, True, 'moves'), 'probe recovers moves')
        self.assertEqual(mz.probe_line(0.1, False, 'zones'), 'probe partial')
        self.assertEqual(mz.probe_line(-0.1, True, 'moves'), 'probe does not recover')
        with self.assertRaises(ValueError):
            mz.probe_line(0.1, True, 'sections')


BASE = {'unanswered_max': 0.0, 'zones_unsteady': False, 'moves_unsteady': False, 'kz': 0.70, 'kz_lo': 0.50,
        'km': 0.65, 'km_lo': 0.50, 'only_headings': False, 'zone_rivals_not_beaten': [],
        'move_rivals_not_beaten': []}


class ReadingRuleTest(unittest.TestCase):
    def case(self, **kw):
        return mz.reading_rule(dict(BASE, **kw))

    def test_table(self):
        table = [
            ({}, 'PASS', []),
            ({'unanswered_max': 0.10}, 'PASS', []),
            ({'unanswered_max': 0.101}, 'instrument unsteady', ['more than 10 % unanswered']),
            ({'zones_unsteady': True, 'kz': 0.1}, 'instrument unsteady', ['zones unsteady']),
            ({'zones_unsteady': True, 'unanswered_max': 0.5}, 'instrument unsteady',
             ['more than 10 % unanswered', 'zones unsteady']),
            ({'kz': 0.3999}, 'FAIL', ['zones killed']),
            ({'kz': 0.40, 'kz_lo': 0.30}, 'WEAK', ['Kz under 0.60', 'Kz low end under 0.40']),
            ({'only_headings': True}, 'FAIL', ['zones are only headings']),
            ({'kz': 0.2, 'only_headings': True}, 'FAIL', ['zones killed', 'zones are only headings']),
            ({'kz': 0.2, 'moves_unsteady': True}, 'FAIL', ['zones killed', 'moves unsteady']),
            ({'kz': 0.60, 'kz_lo': 0.40}, 'PASS', []),
            ({'kz': 0.5999}, 'WEAK', ['Kz under 0.60']),
            ({'kz_lo': 0.3999}, 'WEAK', ['Kz low end under 0.40']),
            ({'km': 0.55, 'km_lo': 0.40}, 'PASS', []),
            ({'km': 0.5499}, 'WEAK', ['Km under 0.55']),
            ({'km_lo': 0.3999}, 'WEAK', ['Km low end under 0.40']),
            ({'moves_unsteady': True}, 'WEAK', ['moves unsteady']),
            ({'zone_rivals_not_beaten': ['heading']}, 'WEAK', ['heading not excluded']),
            ({'zone_rivals_not_beaten': ['area', 'heading']}, 'WEAK',
             ['heading not excluded', 'zone rivals not beaten: area']),
            ({'move_rivals_not_beaten': ['position']}, 'WEAK', ['move rivals not beaten: position']),
        ]
        for kw, verdict, parts in table:
            with self.subTest(kw=kw):
                got = self.case(**kw)
                self.assertEqual((got['verdict'], got['parts']), (verdict, parts))

    def test_moves_do_not_hold_line_and_its_boundary(self):
        self.assertTrue(self.case(km=0.3999).get('line').startswith('WEAK: moves do not hold on whole sections'))
        self.assertTrue(self.case(km=0.40).get('line').startswith('WEAK ('))
        self.assertEqual(self.case(km=0.2, moves_unsteady=True)['verdict'], 'WEAK')

    def test_unsteady_moves_alone_never_give_instrument_unsteady(self):
        for kw in ({}, {'kz': 0.2}, {'only_headings': True}, {'kz': 0.5}):
            self.assertNotEqual(self.case(moves_unsteady=True, **kw)['verdict'], 'instrument unsteady')


class RepairTest(unittest.TestCase):
    Z = ['setup', 'method', 'result', 'aside']

    def test_trigger_only_after_a_reading_that_is_not_fail_or_unsteady(self):
        k = {'setup': 0.7, 'method': 0.2, 'result': 0.5, 'aside': 0.6}
        sa = {'setup': 0.3, 'method': 0.2, 'result': 0.3, 'aside': 0.02}
        sb = {'setup': 0.3, 'method': 0.2, 'result': 0.3, 'aside': 0.029}
        self.assertEqual(mz.repair_trigger('WEAK', k, sa, sb, self.Z), {'low_share': ['aside'],
                                                                       'low_kappa': ['method']})
        self.assertEqual(mz.repair_trigger('PASS', dict(k, method=0.30), sa, dict(sb, aside=0.03), self.Z),
                         {'low_share': [], 'low_kappa': []})
        for v in ('FAIL', 'instrument unsteady'):
            self.assertEqual(mz.repair_trigger(v, k, sa, sb, self.Z), {'low_share': [], 'low_kappa': []})

    def test_plan_merges_into_most_confused_non_other_zone(self):
        a = ['method', 'method', 'method', 'setup', 'method', 'aside', None]
        b = ['result', 'result', 'setup', 'setup', 'other', 'method', 'setup']
        conf = mz.confusions(a, b, self.Z)
        self.assertEqual(conf[('method', 'result')], 2)
        self.assertEqual(conf[('method', 'other')], 1)
        share = {'setup': 0.6, 'method': 0.5, 'result': 0.4, 'aside': 0.01}
        plan = mz.repair_plan(self.Z, {'low_share': ['aside'], 'low_kappa': ['method']}, conf, share)
        self.assertEqual(plan, {'setup': 'setup', 'method': 'method', 'result': 'method', 'aside': 'other'})
        # larger share keeps the name
        plan = mz.repair_plan(self.Z, {'low_share': [], 'low_kappa': ['method']}, conf, dict(share, result=0.9))
        self.assertEqual(plan['method'], 'result')

    def test_tie_goes_to_list_order_and_other_only_folds(self):
        conf = mz.confusions(['aside', 'aside', 'method'], ['result', 'setup', 'other'], self.Z)
        share = dict.fromkeys(self.Z, 0.25)
        plan = mz.repair_plan(self.Z, {'low_share': [], 'low_kappa': ['aside']}, conf, share)
        self.assertEqual(plan['aside'], 'setup')  # setup and result tie at 1: setup first in the list
        plan = mz.repair_plan(self.Z, {'low_share': [], 'low_kappa': ['method']}, conf, share)
        self.assertEqual(plan['method'], 'other')  # confused only with other

    def test_confusions_counted_before_any_merge(self):
        # setup<->method 3, method<->result 2; both triggered: method merges first? no - list order: setup first
        conf = mz.confusions(['setup'] * 3 + ['method'] * 2, ['method'] * 3 + ['result'] * 2, self.Z)
        share = {'setup': 0.5, 'method': 0.2, 'result': 0.3, 'aside': 0.1}
        plan = mz.repair_plan(self.Z, {'low_share': [], 'low_kappa': ['setup', 'method']}, conf, share)
        self.assertEqual(plan['setup'], 'setup')
        self.assertEqual(plan['method'], 'setup')
        self.assertEqual(plan['result'], 'setup')  # method (now in setup's group) merges with result by first counts

    def test_repaired_file_and_cap(self):
        z = {'zones': [{'name': n, 'definition': f'def {n}', 'not': f'not {n}'} for n in self.Z],
             'other': 'o', 'procedure': ['q']}
        plan = {'setup': 'setup', 'method': 'method', 'result': 'method', 'aside': 'other'}
        new = mz.repaired_zone_file(z, plan)
        self.assertEqual([e['name'] for e in new['zones']], ['setup', 'method'])
        self.assertEqual(new['zones'][1]['merged'], ['method', 'result'])
        self.assertIn('def result', new['zones'][1]['definition'])
        self.assertEqual(new['repair']['folded_into_other'], ['aside'])
        mz.validate_zone_file(new)
        self.assertEqual([mz.cap_repaired(v) for v in ('PASS', 'WEAK')], ['WEAK', 'WEAK'])


class HandOffTest(unittest.TestCase):
    def test_sequence_line_and_writer(self):
        rows = _rows('area/doc.md', 'k', [2, 1])
        rows[0]['paragraph_size_source'] = 3
        sec = mz.sections_of(rows)[('area/doc.md', 'area/doc.md#k')]
        moves = {'minimax': ['a', 'b', None], 'deepseek': ['a', 'c', 'b']}
        zones = {'minimax': ['z', 'y'], 'deepseek': ['z', None]}
        line = mz.sequence_line(sec, 'area', moves, zones)
        self.assertEqual(line['agreed'], {'moves': ['a', 'disagree', None], 'zones': ['z', None]})
        self.assertEqual(line['paragraph_sizes'], [2, 1])
        self.assertEqual(line['gaps']['non_frame_sentences'], [1, 0])
        self.assertNotIn('area/doc.md', json.dumps(line))
        self.assertEqual(len(line['doc_key']), 64)
        self.assertNotIn('zones_repaired', line)
        rep = mz.sequence_line(sec, 'area', moves, zones, {'minimax': ['z', 'z'], 'deepseek': ['z', 'y']})
        self.assertEqual(rep['zones_repaired']['agreed'], ['z', 'disagree'])
        with tempfile.TemporaryDirectory() as t:
            h = mz.write_sequences(t, {'zone_sha256': 'z', 'inventory_sha256': 'i'}, [line],
                                   {line['section_key']: ['area/doc.md', 'area/doc.md#k']})
            got = (Path(t) / 'sequences.jsonl').read_text().splitlines()
            self.assertEqual(json.loads(got[0])['header']['zone_sha256'], 'z')
            self.assertEqual(len(got), 2)
            self.assertEqual(h, mi.ec.sha256(Path(t) / 'sequences.jsonl'))


class EP52Test(unittest.TestCase):
    def test_store_rows_through_units_members_and_missing_counted_by_caller(self):
        with tempfile.TemporaryDirectory() as t:
            u = Path(t) / 'units-sentence.jsonl'
            u.write_text(''.join(json.dumps(r) + '\n' for r in (
                {'members': ['d:1'], 'doc': 0}, {'members': ['d:2', 'd:3'], 'doc': 0}, {'members': ['e:1'], 'doc': 4})))
            self.assertEqual(mz.ep52_store_rows(u, ['d:3', 'e:1', 'x:9']), {'d:3': (1, 0), 'e:1': (2, 4)})

    def test_training_takes_both_yes_or_both_no_only(self):
        items = [{'src': 'ep45', 'item': 'i0', 'dimension': 'g'}, {'src': 'ep45', 'item': 'i1', 'dimension': 'g'},
                 {'src': 'ep48', 'item': 'i0', 'dimension': 'g'}, {'src': 'ep48', 'item': 'i1', 'dimension': 'h'}]
        lab = {('ep45', 'i0', 'minimax'): 'yes', ('ep45', 'i0', 'deepseek'): 'yes',
               ('ep45', 'i1', 'minimax'): 'yes', ('ep45', 'i1', 'deepseek'): 'no',
               ('ep48', 'i0', 'minimax'): 'no', ('ep48', 'i0', 'deepseek'): 'no',
               ('ep48', 'i1', 'minimax'): 'unsure', ('ep48', 'i1', 'deepseek'): 'unsure'}
        got = mz.ep52_training(items, lab, ('g', 'h'))
        self.assertEqual(got['g'][0].tolist(), [0, 2])
        self.assertEqual(got['g'][1].tolist(), [True, False])
        self.assertEqual(len(got['h'][0]), 0)

    def test_heldout_scores_hold_out_the_drawn_document_fold(self):
        from experiments import probe_gate_run as pg
        rng = np.random.default_rng(3)
        docs = np.repeat(np.arange(30), 12)
        X = rng.normal(size=(len(docs), 6))
        y = X[:, 0] + 0.3 * rng.normal(size=len(docs)) > 0
        dims = ('g', 'h', 'p', 'q')
        training = {d: (np.arange(len(docs)), y if k % 2 == 0 else ~y) for k, d in enumerate(dims)}
        fold = pg.fold_of(docs)
        Xn = rng.normal(size=(40, 6))
        dn = np.repeat(np.arange(0, 30, 3), 4)
        with mock.patch.object(pg.su, 'PENALTIES', (1.0, 10.0)):
            S = mz.ep52_heldout(X, docs, training, Xn, dn, fold, dims)
        self.assertEqual(S.shape, (40, 4))
        self.assertTrue(np.isfinite(S).all())
        self.assertGreater(np.corrcoef(S[:, 0], Xn[:, 0])[0, 1], 0.8)
        self.assertLess(np.corrcoef(S[:, 1], Xn[:, 0])[0, 1], -0.8)
        self.assertEqual(mz.ep52_heldout(X, docs, training, Xn[:0], dn[:0], fold, dims).shape, (0, 4))

    def test_bins_give_unscored_items_their_own_bin(self):
        cols = mz.ep52_bins([[0, 0, 0, 0], None, [1, 1, 1, 1], [2, 2, 2, 2]])
        self.assertEqual(len(cols), 4)
        self.assertEqual(cols[0][1], 'none')
        self.assertEqual(len({cols[0][0], cols[0][2], cols[0][3]}), 3)


REAL_RECORD = mz.REPO / 'experiments' / 'preregistration' / 'moves_zones.json'
SMALL = {'FLOOR_MAIN_DOCS': 1, 'FLOOR_AREAS': 1, 'FLOOR_MAIN_SECTIONS': 1, 'DEV_AREA_MIN_DOCS': 3,
         'DEV_BIG_AREAS': 1, 'DEV_SECOND': 0, 'DEV_SECTIONS': 3, 'MAIN_SECTIONS': 5, 'REREAD_SECTIONS': 2}
INVENTORY = {'moves': [{'name': 'orient', 'definition': 'd', 'not': 'n'},
                       {'name': 'report', 'definition': 'd', 'not': 'n'},
                       {'name': 'explain', 'definition': 'd', 'not': 'n'}],
             'other': 'anything else', 'procedure': ['q1', 'q2']}


def _world(t: Path):
    """A synthetic output root and a copy of the real confirmed record re-pinned to it: areas a and b with 3 documents
    of 2 sections each (3 paragraphs of 4 sentences), document c/x holding MV-09's draw 2 (12 sentences, 8 agreed).
    No corpus text: sentences are 'Sentence number N.'"""
    from experiments.moves_paragraphs import sources_manifest
    root = t / 'out-root'
    rows, frame = [], []
    docs = [f'{a}/d{i}.md' for a in 'ab' for i in range(3)] + ['c/x.md']
    for d in docs:
        start = len(rows)
        for j, sec in enumerate('pq' if d != 'c/x.md' else 'p'):
            rows += _rows(d, sec, [4, 4, 4], index=j + 1)
        n = len(rows) - start
        frame += [{'sentence_id': r['sentence_id'], 'doc_id': d, 'area': d.split('/')[0], 'pos': k / n,
                   'text': f'Sentence number {len(frame) + k}.'} for k, r in enumerate(rows[start:])]
    files = {'frame.jsonl': 'epistemic-corpus-v3/frame.jsonl', 'membership': 'moves/m/membership.jsonl',
             'vectors': 'epistemic-dims/v/vectors-sentence.npy', 'mv09_freeze': 'moves/inv/freeze.json',
             'inventory': 'moves/inv/inventory.json', 'mv09_results': 'moves/inv/results-1.json',
             'mv09_labels': 'moves/inv/check-1.jsonl'}
    for rel in files.values():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / files['frame.jsonl']).write_text(''.join(json.dumps(r) + '\n' for r in frame))
    (root / files['membership']).write_text(''.join(json.dumps(r) + '\n' for r in rows)
                                            + json.dumps({'sentence_id': 'u', 'doc_id': 'c/x.md', 'paragraph': None,
                                                          'reason': 'not_found'}) + '\n')
    np.save(root / files['vectors'], np.random.default_rng(1).normal(size=(len(frame), 8)).astype(np.float32))
    draw2 = [r['sentence_id'] for r in rows if r['doc_id'] == 'c/x.md']
    (root / files['mv09_freeze']).write_text(json.dumps({'draws': {'1': [], '2': draw2, '3': []}}))
    (root / files['inventory']).write_text(json.dumps(INVENTORY))
    (root / files['mv09_results']).write_text(json.dumps(
        {'agreed': 8, 'between_models': {'n': 12, 'kappa': 0.6520483593805607,
                                         'kappa_ci': [0.611687966090953, 0.6949720222121303]}}))
    a_lab = ['orient', 'report', 'explain', 'other'] * 3
    b_lab = a_lab[:8] + ['explain', 'orient', 'orient', 'orient']
    (root / files['mv09_labels']).write_text(''.join(json.dumps(r) + '\n' for r in (
        {'event': 'reply', 'key': 'main:b5-0', 'provider': 'minimax', 'ids': draw2, 'labels': ['report'] * 12},
        {'event': 'reply', 'key': 'main:b5-0', 'provider': 'minimax', 'ids': draw2, 'labels': a_lab},  # later wins
        {'event': 'reply', 'key': 'main:b10-0', 'provider': 'deepseek', 'ids': draw2, 'labels': b_lab},
        {'event': 'reply', 'key': 'reread:b5-0', 'provider': 'minimax', 'ids': draw2, 'labels': b_lab})))
    conv = t / 'converted'
    for d in docs:
        (conv / d).parent.mkdir(parents=True, exist_ok=True)
        (conv / d).write_text('# synthetic\n')
    record = json.loads(REAL_RECORD.read_text())
    inputs = record['inputs']
    for k, rel in files.items():
        inputs[k] = dict(inputs[k], path=rel, sha256=mi.ec.sha256(root / rel))
    inputs['mv09_labels']['use'] = inputs['mv09_labels']['use'].replace('416 expected', '8 expected')
    inputs['converted_sources'] = dict(inputs['converted_sources'], path=str(conv), files=len(docs),
                                       manifest_sha256=sources_manifest(conv))
    for name, e in record['rules']['rivals']['ep52_scores']['files'].items():
        if isinstance(e, dict) and 'path' in e and not str(e.get('base', '')).startswith('repository'):
            (root / e['path']).parent.mkdir(parents=True, exist_ok=True)
            (root / e['path']).write_text(name)
            e['sha256'] = mi.ec.sha256(root / e['path'])
    rec_root = t / 'rec'
    rec_root.mkdir()

    def write(r):
        (rec_root / 'moves_zones.json').write_text(json.dumps(r, indent=1))
    write(record)
    with mock.patch.multiple(mz, **SMALL):
        secs, keys, area, left = mz.population(mz.check_inputs(record, root))
    record['rules']['eligibility']['promoted_counts'] = mz.derive_counts(secs, keys, area, left)
    write(record)
    return root, rec_root, record, write


class MV09InputsTest(unittest.TestCase):
    def test_km_read_from_the_hashed_results_and_checked_against_the_record(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL):
            root, _, record, _ = _world(Path(t))
            path = root / record['inputs']['mv09_results']['path']
            ref = mz.mv09_reference(record, path)
            self.assertAlmostEqual(ref['km'], 0.6520483593805607)
            self.assertEqual([round(x, 3) for x in ref['ci']], [0.612, 0.695])
            path.write_text(json.dumps({'between_models': {'kappa': 0.70, 'kappa_ci': [0.6, 0.8]}}))
            with self.assertRaises(SystemExit):
                mz.mv09_reference(record, path)

    def test_draw2_rows_from_the_labels_file_counted(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL):
            root, _, record, _ = _world(Path(t))
            lab, fr = root / record['inputs']['mv09_labels']['path'], root / record['inputs']['mv09_freeze']['path']
            ids, got = mz.draw2_agreed(record, lab, fr)
            self.assertEqual(len(ids), 8)  # the later minimax reply wins; the re-read is not used
            self.assertEqual([got[i] for i in ids[:4]], ['orient', 'report', 'explain', 'other'])
            rec = copy.deepcopy(record)
            rec['inputs']['mv09_labels']['use'] = rec['inputs']['mv09_labels']['use'].replace('8 expected',
                                                                                          '416 expected')
            with self.assertRaises(SystemExit) as cm:
                mz.draw2_agreed(rec, lab, fr)
            self.assertIn('416', str(cm.exception.code))

    def test_the_real_record_names_both_figures(self):
        rec = json.loads(REAL_RECORD.read_text())
        self.assertEqual(mz._use_numbers(rec, 'mv09_results')[-3:], [0.652, 0.612, 0.695])
        self.assertIn('416 expected', rec['inputs']['mv09_labels']['use'])


class FreezeStageTest(unittest.TestCase):
    def test_freeze_checks_every_count_and_pinned_hash_and_records_both_sha256(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL):
            t = Path(t)
            root, rec_root, record, write = _world(t)
            bad = copy.deepcopy(record)
            bad['rules']['eligibility']['promoted_counts']['eligible_documents_per_area']['a'] += 1
            write(bad)
            with self.assertRaises(SystemExit) as cm:
                mz.freeze(root, t / 'out', rec_root)
            self.assertIn('eligible_documents_per_area', str(cm.exception.code))
            write(record)
            ep = root / record['rules']['rivals']['ep52_scores']['files']['ep45 labels.jsonl']['path']
            keep = ep.read_text()
            ep.write_text('changed')
            with self.assertRaises(SystemExit) as cm:
                mz.freeze(root, t / 'out', rec_root)
            self.assertIn('ep45 labels.jsonl', str(cm.exception.code))
            ep.write_text(keep)
            self.assertFalse((t / 'out').exists())
            f = mz.freeze(root, t / 'out', rec_root)
            self.assertEqual(f['record_sha256'], mi.ec.sha256(rec_root / 'moves_zones.json'))
            self.assertEqual(f['harness_sha256'], mi.ec.sha256(Path(mz.__file__)))
            self.assertEqual(f['eligibility_check'], sorted(record['rules']['eligibility']['promoted_counts']))
            self.assertIn('experiments/probe_gate_run.py', f['code_sha256'])
            self.assertEqual(set(f['ep52_files_sha256']),
                             {k for k, v in record['rules']['rivals']['ep52_scores']['files'].items() if 'path' in v})
            self.assertEqual((f['summary']['main']['sections'], f['summary']['development']['sections']), (5, 3))
            mz._frozen(t / 'out', rec_root)
            write(dict(record, confirmation_basis='edited'))
            with self.assertRaises(SystemExit) as cm:
                mz._frozen(t / 'out', rec_root)
            self.assertIn('record differs', str(cm.exception.code))

    def test_ep52_code_at_promotion_is_checked(self):
        rec = json.loads(REAL_RECORD.read_text())
        rec['inputs'] = {}
        code = rec['rules']['rivals']['ep52_scores']['files']['code at promotion']
        with mock.patch.object(mz, 'check_inputs', lambda r, root: {}), \
                mock.patch.object(mz, 'check_entry', lambda n, e, root: Path(e['path'])):
            self.assertIn('ep52', mz.check_pinned(rec, '/x'))
            code['experiments/epistemic_support.py'] = '0' * 64
            with self.assertRaises(SystemExit) as cm:
                mz.check_pinned(rec, '/x')
            self.assertIn('epistemic_support.py', str(cm.exception.code))


ZONES3 = {'zones': [{'name': 'setup', 'definition': 'd1', 'not': 'n1'},
                    {'name': 'evidence', 'definition': 'd2', 'not': 'n2'},
                    {'name': 'aside', 'definition': 'd3', 'not': 'n3'}],
          'other': 'anything else', 'procedure': ['Is it setup?', 'Is it evidence?', 'Is it an aside?']}
NUMBERED = re.compile(r'\[(\d+)\] Sentence number (\d+)\.')


def fake_reader(provider):
    """A deterministic fake reader: moves by sentence number, zones by paragraph (never 'aside'), open phrases."""
    def model(prompt):
        found = NUMBERED.findall(prompt)
        if 'at most 12 words' in prompt:
            return '\n'.join(f'{k}: says why it is there' for k, _ in found)
        if 'exactly one zone' in prompt:
            seen = {}
            for k, n in found:
                seen.setdefault(k, int(n))
            return '\n'.join(f'{k}: {("setup", "evidence")[(n // 4) % 2]}' for k, n in seen.items())
        return '\n'.join(f'{k}: {("orient", "report", "explain")[int(n) % 3]}' for k, n in found)
    return model


def _fake_views(root):
    text = {r['sentence_id']: r['text'] for r in mi.ec.read_jsonl(root / 'epistemic-corpus-v3/frame.jsonl')}

    def views(_root, _record, secs, keys):
        out = {}
        for k in keys:
            s, it = secs[k], iter(secs[k]['sentences'])
            paras = [[text[next(it)] for _ in range(s['frame_size'][p])] for p in s['paragraphs']]
            out[k] = {'heading': 'Synthetic heading', 'paragraphs': [{'text': ' '.join(t), 'frame': t} for t in paras]}
        return out
    return views


def _fake_ep52(record, root, ids):
    rng = np.random.default_rng(7)
    return {i: rng.normal(size=4).tolist() for i in ids}, {'drawn': len(ids), 'without_store_row': 0}


class StagesEndToEndTest(unittest.TestCase):
    """freeze, dev, freeze-zones, main, read and the repair on the synthetic world with an injected fake reader."""

    def test_repair_stage_refreezes_recalls_under_the_cap_and_writes_zones_repaired(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL):
            t = Path(t)
            root, rec_root, record, _ = _world(t)
            out = t / 'zones-out'
            with mock.patch.object(mz, 'section_views', _fake_views(root)), \
                    mock.patch.object(mz, 'ep52_scores', _fake_ep52):
                mz.freeze(root, out, rec_root)
                mz.dev_stage(root, out, rec_root, model_factory=fake_reader)
                (t / 'zones.json').write_text(json.dumps(ZONES3))
                mz.freeze_zones(out, t / 'zones.json')
                mz.main_stage(root, out, rec_root, model_factory=fake_reader)
                res = mz.read_stage(root, out, rec_root)
                self.assertIn(res['verdict']['verdict'], ('PASS', 'WEAK'))
                self.assertEqual(res['repair']['trigger']['low_share'], ['aside'])
                self.assertTrue(res['repair']['due'])
                head = json.loads((out / 'sequences.jsonl').read_text().splitlines()[0])['header']
                self.assertFalse(head['zones_repaired'])
                self.assertTrue(res['moves']['probe']['line'].startswith('probe'))
                capped = t / 'capped-out'
                shutil.copytree(out, capped)
                used = mz.calls_so_far(out)
                rep = mz.repair_stage(root, out, rec_root, model_factory=fake_reader)
                self.assertTrue(rep['completed'])
                self.assertEqual(rep['zones'], ['setup', 'evidence'])
                self.assertTrue((out / 'zones_freeze-2.json').exists())
                self.assertEqual(rep['calls_total'], used + rep['calls']['main']['jobs'] + rep['calls']['reread']['jobs'])
                self.assertNotEqual(rep['verdict_after_repair']['verdict'], 'PASS')
                self.assertEqual(rep['label'], 'after repair, same sections')
                lines = [json.loads(x) for x in (out / 'sequences.jsonl').read_text().splitlines()]
                self.assertTrue(lines[0]['header']['zones_repaired'])
                self.assertEqual(len(lines), 6)
                self.assertTrue(all('zones_repaired' in x and None not in x['zones_repaired']['minimax']
                                    for x in lines[1:]))
                self.assertEqual(mz._load(out, 'results.json')['verdict'], res['verdict'])  # first verdict stands
                with self.assertRaises(SystemExit):
                    mz.repair_stage(root, out, rec_root, model_factory=fake_reader)
                with mock.patch.object(mz, 'CAP', used + 1):  # the cap reached during the repair
                    rep = mz.repair_stage(root, capped, rec_root, model_factory=fake_reader)
                self.assertFalse(rep['completed'])
                self.assertNotIn('verdict_after_repair', rep)
                head = json.loads((capped / 'sequences.jsonl').read_text().splitlines()[0])['header']
                self.assertFalse(head['zones_repaired'])


def _never_called(provider):
    def model(prompt):
        raise AssertionError('a provider call was attempted')
    return model


class RealRecordTest(unittest.TestCase):
    """The confirmed record from the repository, parsed by every stage up to its first file or call (key drift fails
    here, in CI, without private data)."""

    def test_record_spec_parses_the_real_record(self):
        rec = mz.load_record()
        spec = mz.record_spec(rec, '/work/embed-write/output')
        self.assertTrue(set(mz.INPUT_KEYS) <= set(spec['inputs']))
        self.assertEqual(spec['inputs']['converted_sources'], Path(rec['inputs']['converted_sources']['path']))
        self.assertEqual(spec['ep52_files']['probe_epistemic.json'],
                         mz.REPO / 'experiments/preregistration/probe_epistemic.json')
        self.assertEqual(mz.ec.sha256(spec['ep52_files']['probe_epistemic.json']),
                         rec['rules']['rivals']['ep52_scores']['files']['probe_epistemic.json']['sha256'])
        for rel, want in spec['ep52_code'].items():  # tracked code still as at promotion
            self.assertEqual(mz.ec.sha256(mz.REPO / rel), want, rel)
        self.assertEqual(spec['promoted_counts']['eligible_sections'], 479)
        self.assertEqual(spec['mv09_named'], [0.652, 0.612, 0.695])
        self.assertEqual(spec['draw2_expected'], 416)

    def test_key_drift_fails_closed(self):
        base = json.loads(REAL_RECORD.read_text())
        for mutate in (lambda r: r['inputs'].update({'mv09 labels': r['inputs'].pop('mv09_labels')}),
                       lambda r: r['rules']['eligibility'].pop('promoted_counts'),
                       lambda r: r['rules']['rivals']['ep52_scores']['files'].pop('ep45 labels.jsonl'),
                       lambda r: r['inputs']['mv09_results'].update({'use': 'Km'}),
                       lambda r: r['inputs']['converted_sources'].pop('manifest_sha256')):
            rec = copy.deepcopy(base)
            mutate(rec)
            with self.assertRaises(SystemExit):
                mz.record_spec(rec, '/x')

    def test_every_stage_gets_past_the_record_and_stops_before_any_call(self):
        prereg = REAL_RECORD.parent
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            with self.assertRaises(SystemExit) as cm:  # parsed; stops at the first hash check
                mz.freeze(t, t / 'out', prereg)
            self.assertIn('differs from the record', str(cm.exception.code))
            for stage in (mz.dev_stage, mz.main_stage, mz.repair_stage):
                with self.assertRaises(SystemExit) as cm:
                    stage(t, t / 'out', prereg, model_factory=_never_called)
                self.assertEqual(cm.exception.code, 'refused: no freeze.json')
            with self.assertRaises(SystemExit) as cm:
                mz.read_stage(t, t / 'out', prereg)
            self.assertEqual(cm.exception.code, 'refused: no freeze.json')
            with self.assertRaises(SystemExit) as cm:
                mz.main(['freeze-zones', '--root', str(t), '--out', str(t / 'out'), '--zones', 'z.json',
                         '--record-root', str(prereg)])
            self.assertEqual(cm.exception.code, 'refused: no freeze.json')
            self.assertFalse((t / 'out').exists())

    def test_stages_on_the_real_rules_reach_the_fake_reader(self):
        """The real record's rules (only inputs, hashes and promoted counts re-pinned to the synthetic world): the
        first provider call of dev goes to the injected fake factory."""
        calls = []

        def factory(p):
            def model(prompt):
                calls.append(p)
                return fake_reader(p)(prompt)
            return model
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL):
            t = Path(t)
            root, rec_root, record, _ = _world(t)
            self.assertEqual({k: v for k, v in record['rules'].items() if k != 'eligibility'},
                             {k: v for k, v in json.loads(REAL_RECORD.read_text())['rules'].items()
                              if k not in ('eligibility', 'rivals')} | {'rivals': record['rules']['rivals']})
            with mock.patch.object(mz, 'section_views', _fake_views(root)):
                mz.freeze(root, t / 'out', rec_root)
                mz.dev_stage(root, t / 'out', rec_root, model_factory=factory)
            self.assertEqual(set(calls), set(mz.MODELS))


if __name__ == '__main__':
    unittest.main()
