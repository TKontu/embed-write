"""EP-01, EP-09, EP-15, EP-18, EP-17 and EP-21 end to end on a stub embedder and a synthetic corpus (LLM-built); offline.

``python -m tests.test_epistemic_dims write-example`` writes the tracked version 2 example from the
same synthetic run."""
import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_examples as ex
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_results as er
from experiments import epistemic_stats as es
from experiments.annotation_sample import document_sentences
from service.normalize import l2_normalize
from service.vectors import LevelVector


class StubEmbedder:
    """Coordinate j is the version 6 marker score of dimension j plus hashed noise, with a planted overlap.

    inferred_observed has no coordinate of its own: it leans on that of general_particular. The ep17 pairs avoid
    the marker words, so a pair text gets its pole on the same coordinate."""

    model_id, model_version, dims = 'stub', '1', 12
    AT = {'attribution_frame': (0, 1), 'stance_other_own': (1, 1), 'general_particular': (2, 1), 'inferred_observed': (2, .5),
          'prescriptive_descriptive': (3, 1), 'hedged_asserted': (4, 1)}

    def __init__(self):
        self.planted = {r[f'pole_{pole}']: (self.AT[d][0], sign * self.AT[d][1])
                        for d in em.AXES for r in ep.load_pairs(d, 'ep17') for pole, sign in (('high', 1), ('low', -1))}

    def embed(self, texts, level):
        out = []
        for t in texts:
            rng = random.Random(t)
            v = [rng.gauss(0, 0.2) for _ in range(self.dims)]
            m = em.score(t, 6)
            v[0] += 2 * m['attribution_frame']['high']
            v[1] += 2 * m['stance_other_own']['score']
            v[2] += m['general_particular']['score'] + 0.5 * m['inferred_observed']['score']
            v[3] += m['prescriptive_descriptive']['score']
            v[4] += 2 * m['hedged_asserted']['score']
            at, sign = self.planted.get(t, (0, 0))
            v[at] += sign
            v[-1] += 1
            out.append(LevelVector(level, l2_normalize(v)))
        return out


PARTS = ('Perhaps the lamp near the gate is old', 'We believe that the old door is dry',
         'Crews should check the long fence', 'The wall contains six grey stones',
         'The note by Marlow stated that the roof is safe', 'Critics claim that the beam is weak',
         'The crew observed a crack in the beam', 'It follows that the pump is off', 'A gate often rusts in the long run',
         'The gate at the mill was closed', 'Our lamp hangs over the gate', 'The road runs past the wall',
         'This narrow path leads to the river')


def corpus(root, docs=9, sentences=40):
    frame = []
    for d in range(docs):
        rng, doc = random.Random(d), f'area{d % 3}/doc{d}.md'
        body = [f'{rng.choice(PARTS)} {d}-{i}; {rng.choice(PARTS).lower()}.' for i in range(sentences)]
        body[1] = 'The same notice hangs beside every door in the hall.'  # a duplicate across documents
        body[2] = f'4711 8{d} 90 12 77 ... 33'  # conversion debris
        text = '# One\n\n' + ' '.join(body[:20]) + '\n\n# Two\n\n' + ' '.join(body[20:]) + '\n'
        path = root / 'converted' / doc
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        rows = document_sentences(doc, text, {})
        for i, r in enumerate(rows):
            if i == 5:
                continue  # a sentence the frame dropped
            frame.append({'sentence_id': r['sentence_id'], 'doc_id': doc, 'area': f'area{d % 3}',
                          'text': r['text'], 'pos': i / len(rows), 'context': {
                              'previous': rows[i - 1]['text'] if i else '',
                              'next': rows[i + 1]['text'] if i + 1 < len(rows) else ''}})
    path = root / 'frame.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in frame) + '\n')
    return path, len(frame)


def label_all(out, label='high'):
    for name in ('', '-second'):
        rows = [json.loads(x) for x in (out / f'blind-items{name}.jsonl').read_text().splitlines()]
        (out / f'blind-labels{name}.jsonl').write_text(''.join(
            json.dumps({'dimension': r['dimension'], 'item': r['item'], 'label': label}) + '\n' for r in rows))


def synthetic_run(root, draws=60, nulls=20, deletions=25):
    """(paths, sentence count, metrics, results) of a full stub run under ``root``."""
    paths, n, stub = synthetic_freeze(root)
    with contextlib.redirect_stdout(io.StringIO()):
        dims.draw(paths)
        label_all(paths['out'])
        metrics, results = dims.run(paths, stub, draws=draws, nulls=nulls, deletions=deletions)
    return paths, n, metrics, results


def synthetic_freeze(root, stats=None):
    """(paths, sentence count, stub) of a frozen stub run under ``root``; ``stats(root, frame, n)`` gives stats.json."""
    root = Path(root)
    model, stub = root / 'model', StubEmbedder()
    for path in (model, root / 'new', root / 'ep15', root / 'ep15' / 'raw', root / 'r313', root / 'r313' / 'raw'):
        path.mkdir()
    (model / 'model.onnx').write_text('stub')
    for s in ('r313', 'ep15'):
        (root / s / 'raw' / 'stub.jsonl').write_text('')
    frame, n = corpus(root)
    (root / 'bounds.json').write_text('{}')
    (root / 'stats.json').write_text(json.dumps(stats(root, frame, n) if stats else {
        'rules': 'v2', 'kept': n, 'code_sha256': ec.sha256(dims.BUILDER), 'frame_sha256': ec.sha256(frame)}))
    paths = {'out': root / 'new', 'units': root / 'units', 'vectors': root / 'units', 'frame': frame,
             'bounds': root / 'bounds.json', 'published': root / 'ep15',
             'pair_vectors': [root / 'r313', root / 'ep15', root / 'new'], 'raw': [root / 'ep15' / 'raw'], 'model_dir': model}
    (root / 'ep15' / 'metrics.json').write_text('{"sets": {}}')
    with contextlib.redirect_stdout(io.StringIO()):
        ec.build_units(frame, root / 'converted', root / 'units')
        ec.embed_units(root / 'units', stub, dims.KINDS)
        for kind in dims.KINDS:
            mark = root / 'units' / f'vectors-{kind}.json'
            mark.write_text(json.dumps(json.loads(mark.read_text()) | {
                'model_sha256': dims.model_files(model), 'vectors_sha256': ec.sha256(root / 'units' / f'vectors-{kind}.npy')}))
        for s, names in (('r313', ('prescriptive_descriptive', 'hedged_asserted')), ('ep15', ep.SEEDS)):
            dims.store_pairs(root / s, [r for d in names for r in ep.load_pairs(d, s)], stub)
            (root / s / 'freeze.json').write_text(json.dumps({'model_sha256': dims.model_files(model), 'pair_vectors': {
                x: ec.sha256(root / s / x) for x in ('pair-vectors.npy', 'pair-vectors.json')}}))
        dims.store_pairs(paths['out'], [r for d in em.AXES for r in ep.load_pairs(d, 'ep17')], stub, dims.model_files(model))
        dims.write_headline_pairs(paths['out'])
        dims.freeze(paths)
    return paths, n, stub


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.paths, cls.n, cls.metrics, cls.results = synthetic_run(cls.tmp.name)
        cls.out = cls.paths['out']
        cls.new = cls.metrics['sets'][dims.RUN]

    def test_run_and_tracked_example_pass_the_same_checker(self):
        written = json.loads((self.out / 'results.json').read_text())
        self.assertEqual(written, self.results)
        example = json.loads(er.EXAMPLE.read_text())
        er.check(written)
        er.check(example)
        self.assertEqual(set(written), set(example))
        self.assertEqual([d['id'] for d in example['dimensions']], list(em.AXES))

    def test_checker_refuses_broken_files(self):
        def broken(change):
            r = copy.deepcopy(self.results)
            change(r)
            return r
        for name, change in {
                'version': lambda r: r.update(version=1),
                'null without reason': lambda r: r['position'].pop('not_defined'),
                'unknown shape': lambda r: r['dimensions'][0].update(shape='good'),
                'dimension left out': lambda r: r['dimensions'].pop(),
                'unit not in basis': lambda r: r['basis']['units'].update(clause=3),
                'basis unit not compared': lambda r: r['unit_comparison']['rows'].pop(0),
                'missing field': lambda r: r['dimensions'][0]['units']['sentence'].pop('margin'),
                'matrix size': lambda r: r['cross_agreement']['spearman'].pop(),
                'pole_measured on disagree': lambda r: r['dimensions'][0]['example_groups']['disagree']
                    .update(pole_measured=True),
                'group count': lambda r: r['dimensions'][0]['examples'].pop()}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                er.check(broken(change))

    def test_duplicates_are_removed_from_the_figures_and_counted(self):
        self.assertEqual(self.metrics['deduplication']['removed'], 8)  # nine documents hold the same sentence
        self.assertEqual(self.results['basis']['units'], {'sentence': self.n - 8})
        self.assertEqual(self.new['dimensions']['hedged_asserted']['n'], self.n - 8)

    def test_planted_dimension_passes_the_distinct_rule(self):
        got = self.new['dimensions']['hedged_asserted']
        for rule in ('old_judged', 'old_six'):
            self.assertEqual(self.new['answers'][rule]['hedged_asserted']['shape'], 'one_sided_high', rule)
        self.assertLess(got['marked_high'], dims.LEAST_GROUP)  # so the new rule has no group to judge by, and says no
        self.assertEqual(self.new['answers']['new_judged']['hedged_asserted']['failed'], ['column', 'row'])
        self.assertIsNone(got['poles']['free_vs_low']['auc'])  # no markers for the asserted pole
        for m in ('margin', 'row_margin'):
            self.assertGreater(got[m]['ci'][0], 0)
        self.assertGreater(got['poles']['high_vs_free']['within_document_ci'][0], 0.5)

    def test_planted_overlap_is_caught_by_more_than_one_condition(self):
        got = self.new['answers']['old_six']['inferred_observed']
        self.assertEqual(got['shape'], 'not_distinct')
        self.assertIn('score', got['failed'])
        self.assertIn('leakage', got['failed'])
        self.assertIn('general_particular', got['reason'])
        shown = {d['id']: d for d in self.results['dimensions']}['inferred_observed']
        self.assertEqual((shown['shape'], self.results['provisional_splits']), ('not_distinct', []))

    def test_three_sets_the_left_out_variants_and_the_writer_apart(self):
        self.assertEqual(list(self.metrics['sets']), list(dims.NAMES))
        reads = ep.pair_reads()
        writers = {r['writer'] for rows in dims.pair_rows('ep17').values() for r in rows}
        self.assertEqual(len(self.metrics['left_out']), len(writers) + 2)
        for got in self.metrics['left_out'].values():
            self.assertEqual(list(got), list(em.AXES))
            self.assertEqual(set(got[ep.HEDGED]) - set(got[ep.STANCE]), {'old_judged', 'new_judged'})
        gone = {d: w for d, w in reads['left_out'].items() if d not in reads['not_measurable']}
        self.assertEqual({d: [x['writer'] for x in v] for d, v in self.metrics['apart'].items()}, gone)
        for d, left in gone.items():
            for w in left:
                self.assertNotIn(f'writer:{w}', ' '.join(self.new['dimensions'][d]['stability']['between_writers']))

    def test_a_dimension_whose_pairs_failed_their_read_gets_no_shape(self):
        shown, gone = {d['id']: d for d in self.results['dimensions']}, ep.pair_reads()['not_measurable']
        self.assertEqual(self.metrics['not_measurable'], gone)
        with mock.patch.object(ep, 'pair_reads', lambda: {'not_measurable': [ep.STANCE], 'left_out': {ep.STANCE: ['minimax'], ep.FRAME: ['minimax']}}):
            self.assertEqual((dims.noncandidates('ep17'), dims.noncandidates('ep15')), ((ep.STANCE,), (ep.STANCE,)))
            self.assertEqual(dims.left_out_writers('ep17'), {ep.FRAME: ['minimax']})
            rows = dims.pair_rows('ep17')
            self.assertEqual(rows[ep.STANCE], ep.load_pairs(ep.STANCE, 'ep17'))
            self.assertNotIn('minimax', {r['writer'] for r in rows[ep.FRAME]})
        for d in gone:
            self.assertEqual(shown[d]['shape'], 'not_distinct')
            self.assertTrue(shown[d]['shape_reason'].startswith('Not measurable'))
            self.assertFalse(any(g['pole_measured'] for g in shown[d]['example_groups'].values()))
            self.assertFalse((self.paths['out'] / 'headline-pairs' / f'{d}.jsonl').exists())
        for d in set(em.AXES) - set(dims.JUDGED):
            self.assertEqual(shown[d]['shape'], 'not_distinct')
            self.assertTrue(shown[d]['shape_reason'].startswith('Not judged'))
            self.assertFalse((self.paths['out'] / 'headline-pairs' / f'{d}.jsonl').exists())

    def test_lengths_poles_halves_and_cancelled_hits_are_reported(self):
        self.assertEqual(self.metrics['pair_length'][ep.HEDGED], ep.length_account(ep.load_pairs(ep.HEDGED, 'ep17')))
        pairs = {s: v['pairs'] for s, v in self.metrics['sets'].items()}
        self.assertEqual(pairs['ep21_perfect'][ep.PRESCRIPTIVE] + pairs['ep21_necessity'][ep.PRESCRIPTIVE], pairs['ep21'][ep.PRESCRIPTIVE])
        self.assertLess(pairs['ep21_all_writers'][ep.HEDGED], pairs['ep21_all_writers_any_length'][ep.HEDGED])
        self.assertEqual(self.new['poles'][ep.HEDGED]['low']['state'], 'declared absent')
        self.assertIsNone(self.new['dimensions'][ep.HEDGED]['length_matched']['free_vs_low'])
        self.assertGreater(self.new['dimensions'][ep.HEDGED]['length_matched']['high_vs_free']['ci'][0], .5)
        got = self.metrics['marker_families']
        self.assertEqual(got['sentences'], self.n - 8)
        self.assertGreater(got['families']['habitual_adverbs']['cancelled'], 0)  # planted beside "was closed"
        self.assertEqual(set(self.metrics['half_directions']['with_other_scores']), {'ep21_perfect', 'ep21_necessity'})
        self.assertEqual(len(self.metrics['particular_control']), 3)

    def test_modal_table_frame_control_and_both_coverage_tables_are_there(self):
        self.assertEqual(list(self.metrics['modal_table'][ep.PRESCRIPTIVE]['groups']), [*dims.CUES, 'marked high in lexicon 4'])
        self.assertEqual({s for g in self.metrics['modal_table'][ep.HEDGED]['groups'].values() for s in g} - {'n'}, set(dims.NAMES))
        self.assertGreater(self.metrics['frame_control']['pairs'], 100)
        self.assertEqual([self.new[k][ep.FRAME]['least'] for k in ('coverage_free', 'coverage_free_30')], [300, 30])

    def test_every_window_figure_has_its_control(self):
        got = self.metrics['unit_comparison']['measures']
        for m in ('pole_auc', 'stability'):
            self.assertEqual(got[m]['sentence']['effect'], 0)
            self.assertNotEqual(got[m]['window2']['control'], got[m]['window2']['value'])
        self.assertIn('favoured', self.metrics['unit_comparison']['rule_of_ep11'])

    def test_every_pole_has_a_figure_without_length_and_document(self):
        got = self.new['dimensions']['hedged_asserted']['poles']['high_vs_free']['removed']
        self.assertGreater(got['within_document_ci'][0], .5)
        self.assertEqual(np.shape(self.new['matrices']['score_correlation_removed']), (6, 6))

    def test_unit_types_are_compared_on_the_same_sentences(self):
        got = self.metrics['unit_comparison']
        self.assertEqual(list(got['mean']), list(dims.KINDS))
        self.assertLess(got['sentences_compared'], self.n - 8)  # duplicates, and the gap the frame left
        self.assertEqual(got['units_compared']['sentence'], got['sentences_compared'])
        self.assertIsNone(got['mean']['sentence']['mixed_pairs'])
        rows = self.results['unit_comparison']['rows']
        self.assertEqual([r['unit'] for r in rows], list(dims.KINDS))
        self.assertIsNone(rows[0]['coherence'])

    def test_blind_items_show_no_score_and_the_run_needs_every_label(self):
        items = [json.loads(x) for x in (self.out / 'blind-items.jsonl').read_text().splitlines()]
        self.assertEqual({tuple(x) for x in items}, {('dimension', 'item', 'text')})
        got = self.metrics['blind']['hedged_asserted']
        self.assertEqual((got['top']['read'], got['top']['high']), (15, 15))
        self.assertEqual({x['dimension'] for x in items}, set(dims.JUDGED))
        self.assertEqual(self.metrics['blind_agreement']['all']['share'], 1)
        labels = self.out / 'blind-labels-second.jsonl'
        saved = labels.read_text()
        try:
            for bad in (saved.split('\n', 1)[1], saved.replace('"high"', '"good"', 1), saved + saved.split('\n')[0] + '\n'):
                labels.write_text(bad)
                with self.assertRaisesRegex(SystemExit, 'blind-labels'):
                    dims.run(self.paths, StubEmbedder())
        finally:
            labels.write_text(saved)

    def test_deleting_markers_closes_the_gap_and_random_words_do_not(self):
        got = self.metrics['deletion'][dims.RUN]
        self.assertEqual(set(got['hedged_asserted']), {'high'})
        self.assertEqual(set(got['attribution_frame']), {'high'})
        for d in ('hedged_asserted', 'attribution_frame'):
            self.assertGreater(got[d]['high']['closed_by_deletion'], .6)
            self.assertLess(got[d]['high']['closed_by_random_words'], .4)

    def test_topics_are_accounted_one_by_one(self):
        got = self.metrics['topics']
        self.assertEqual(set(got), set(em.AXES))
        for per in got.values():
            for seeds in per.values():
                self.assertEqual(set(seeds), {'1', '2'})
                for v in seeds.values():
                    self.assertEqual(v['asked'], v['kept'] + v['all_dropped'] + v['no_pair'])
                    self.assertEqual(v['asked'], 72)

    def test_example_groups_are_capped_and_marker_free_where_they_say_so(self):
        for d in self.results['dimensions']:
            self.assertEqual(set(d['example_groups']), set(ex.KINDS))
            for e in d['examples']:
                self.assertFalse(ex.is_debris(e['text']) or ex.is_non_sentence(e['text']))
                if e['kind'].startswith('free'):
                    self.assertEqual((e['marker_hits'], e['marker_score']), ([], 0.0))
            for kind in ex.KINDS:
                areas = [e['area'] for e in d['examples'] if e['kind'] == kind]
                self.assertLessEqual(max(map(areas.count, areas), default=0), 2)

    def test_stored_vectors_are_checked_against_the_model(self):
        self.assertEqual(set(self.metrics['stored_vectors_lowest_cosine']), set(dims.KINDS))
        self.assertGreater(min(self.metrics['stored_vectors_lowest_cosine'].values()), 0.9999)

    def test_freeze_is_refused_after_a_change(self):
        for path, refused in ((self.paths['model_dir'] / 'model.onnx', 'sentence vectors come from another model'),
                              (self.paths['bounds'], 'bounds_sha256'), (self.paths['frame'], 'frame_sha256'),
                              (self.paths['raw'][0] / 'stub.jsonl', 'raw_pairs'),
                              (self.paths['published'] / 'metrics.json', 'published_sha256'),
                              (self.paths['pair_vectors'][1] / 'pair-vectors.json', 'pair vectors of ep15'),
                              (self.paths['out'] / 'pair-vectors.npy', 'pair vectors of new'),
                              (self.paths['out'] / 'headline-pairs' / 'hedged_asserted.jsonl', 'headline-pairs differs'),
                              (self.paths['units'] / 'units-window2.jsonl', 'window2 units differ'),
                              (self.paths['vectors'] / 'vectors-window3.npy', 'window3 vectors differ')):
            saved = path.read_bytes()
            try:
                path.write_bytes(saved + b'\n')
                with self.subTest(refused), self.assertRaisesRegex(SystemExit, refused):
                    dims.check_freeze(self.paths)
            finally:
                path.write_bytes(saved)
        builder = self.out / 'builder.py'
        builder.write_bytes(dims.BUILDER.read_bytes() + b'\n')
        with mock.patch.object(dims, 'BUILDER', builder):
            with self.assertRaisesRegex(SystemExit, 'frame_builder_sha256'):
                dims.check_freeze(self.paths)
            with self.assertRaisesRegex(SystemExit, 'frame builder'):
                dims.freeze(self.paths)
        dims.check_freeze(self.paths)

    def test_incomplete_vectors_are_refused(self):
        mark = self.paths['vectors'] / 'vectors-window3.json'
        saved = mark.read_text()
        try:
            mark.write_text(json.dumps(json.loads(saved) | {'done': 1}))
            with self.assertRaisesRegex(SystemExit, 'window3 vectors are not complete'):
                dims.freeze(self.paths)
        finally:
            mark.write_text(saved)

    def test_freeze_names_its_files_and_ignores_other_modules(self):
        names = set(json.loads((self.out / 'freeze.json').read_text())['files'])
        for n in ('epistemic_dims.py', 'epistemic_markers.py', 'epistemic_pairs.py', 'epistemic_units.py',
                  'data/epistemic_lexicons.json', 'data/epistemic_contrast/ep15/stance_other_own.jsonl',
                  'data/epistemic_contrast/r313/hedged_asserted.jsonl',
                  'data/epistemic_contrast/ep17/hedged_asserted.jsonl', 'data/epistemic_contrast/ep17/reads.json'):
            self.assertIn(f'experiments/{n}', names)
        self.assertFalse({n for n in names if 'structure' in n or 'reuse' in n or 'anchor' in n})

    def test_marker_sample_is_seeded_and_bounded(self):
        hits, free = dims.marker_sample(self.paths['units'], 5, 4)
        self.assertEqual((hits, free), dims.marker_sample(self.paths['units'], 5, 4))
        self.assertEqual(len(hits['epistemic_adverbs']['sample']), 4)
        self.assertGreater(hits['epistemic_adverbs']['total'], 4)
        for e in free['hedged_asserted']['sample']:
            self.assertEqual(em.score(e['text'], 6)['hedged_asserted']['hits'], [])
        only, none = dims.marker_sample(self.paths['units'], 5, 4, ['single_occasions'])
        self.assertEqual((list(only), none), (['single_occasions'], {}))


class RuleTests(unittest.TestCase):
    def test_example_rule_caps_and_marker_free_deciles(self):
        rng = np.random.default_rng(0)
        doc, area = np.repeat(np.arange(12), 50), np.repeat(np.arange(4), 150)
        m, d = np.round(rng.normal(size=600)), rng.normal(size=600)
        free, usable = m == 0, rng.random(600) > .1
        got = ex.pick(m, d, free, usable, doc, area, 7)
        self.assertEqual(set(got), set(ex.KINDS))
        for kind, g in got.items():
            rows = g['rows']
            self.assertEqual((len(rows), len(set(doc[rows]))), (5, 5), kind)
            self.assertLessEqual(np.bincount(area[rows]).max(), 2)
            self.assertTrue(usable[rows].all())
        self.assertTrue(free[got['free_high']['rows']].all() and free[got['free_low']['rows']].all())
        self.assertGreaterEqual(d[got['free_high']['rows']].min(), np.quantile(d, .89))
        self.assertLessEqual(d[got['free_low']['rows']].max(), np.quantile(d, .11))
        self.assertEqual(got, ex.pick(m, d, free, usable, doc, area, 7))
        none = ex.pick(m, d, free & False, usable, doc, area, 7)
        self.assertEqual(none['free_high'], {'rows': [], 'candidates': 0})

    def test_debris_rule(self):
        for text in ('Too few words here.', '12 33 (4) 88 ... 7 a few words are left here now 99 1 2 3',
                     'T h e w a l l is old and wide', 'The wall \ufffd is old and wide today.'):
            self.assertTrue(ex.is_debris(text), text)
        self.assertFalse(ex.is_debris('The wall near the gate is 12 m long.'))

    def test_non_sentence_rule(self):
        for text in ('The main reasons for the long delay were as follows:', 'and the gate was closed in the end.',
                     'Lack of any rule on the long gates and the pumps.',
                     'Marlow, J., Bridges and Gates of the North, 1987, was read by all.',
                     'Report of the committee on old gates and doors.'):
            self.assertTrue(ex.is_non_sentence(text), text)
            self.assertFalse(ex.is_debris(text), text)
        for text in ('The gate near the old mill was closed.', 'Inspect the gate near the old mill.',
                     'The valve controls the flow of water in the pipe.', 'We close the gate at night.',
                     'It is "a very old gate in the mill."'):
            self.assertFalse(ex.is_non_sentence(text), text)

    def test_blind_draw_mixes_distinct_rows_of_the_right_ranks(self):
        rng = np.random.default_rng(1)
        d, free, usable = rng.normal(size=2000), rng.random(2000) > .5, rng.random(2000) > .1
        got = ex.draw_blind(d, free, usable, 7)
        self.assertEqual(got, ex.draw_blind(d, free, usable, 7))
        rows, groups = zip(*got)
        self.assertEqual((len(rows), len(set(rows))), (60, 60))
        self.assertEqual({g: groups.count(g) for g in ex.BLIND}, ex.BLIND)
        self.assertNotEqual(list(groups[:15]), ['top'] * 15)
        self.assertTrue(usable[list(rows)].all())
        for i, g in got:
            share = (d < d[i]).mean()
            self.assertTrue({'top': share >= .9, 'bottom': share <= .1, 'middle': .44 < share < .56, 'fiftieth': share >= .98}[g], (g, share))
        tally = ex.tally_blind(got, ['high' if g.endswith('top') else 'low' for g in groups], free)
        self.assertEqual((tally['top']['high'], tally['bottom']['low'], tally['middle']['low']), (15, 15, 15))
        self.assertEqual(tally['marker_free_top']['read'], sum(free[i] for i, g in got if g.endswith('top')))

    def test_only_commonly_covered_sentences_are_compared(self):
        pairs, triples = [[0, 1], [1, 2], [2, 3], [5, 6], [6, 7], [7, 8]], [[0, 1, 2], [1, 2, 3], [6, 7, 8]]
        nums = {'sentence': {'keep': np.ones(9, bool), 'members': np.arange(9)[:, None]},
                'window2': {'keep': np.ones(6, bool), 'members': np.array(pairs)},
                'window3': {'keep': np.ones(3, bool), 'members': np.array(triples)}}
        got = dims.common_units(nums)
        self.assertEqual(np.flatnonzero(got['sentence']).tolist(), [0, 1, 2, 3, 6, 7, 8])
        self.assertEqual(got['window2'].tolist(), [True, True, True, False, True, True])
        nums['sentence']['keep'][0] = False  # a duplicate: its windows fall, and then nothing else does
        got = dims.common_units(nums)
        for k, n in nums.items():
            self.assertEqual(sorted(set(n['members'][got[k]].ravel())), [1, 2, 3, 6, 7, 8], k)
        nums['sentence']['keep'][1] = False  # now sentences 2 and 3 have no window of three
        self.assertEqual(np.flatnonzero(dims.common_units(nums)['sentence']).tolist(), [6, 7, 8])

    def test_coherence_ignores_units_with_one_member(self):
        z = np.array([2., -2., 0., 1.])
        mixed, gap = dims.coherence(np.array([[0], [1]]), np.zeros(2), z)
        self.assertEqual((len(mixed), len(gap)), (0, 0))
        mixed, gap = dims.coherence(np.array([[0, 1], [2, 3]]), np.array([0., 1.5]), z)
        self.assertEqual((mixed.tolist(), gap.tolist()), ([1., 0.], [0., 1.]))
        self.assertAlmostEqual(dims.coherence(np.array([[0, 1, 2]]), np.zeros(1), z)[0][0], 1 / 3)

    def test_a_unit_type_is_better_only_by_the_frozen_margin(self):
        flat = np.linspace(-.005, .005, 50)
        def boot(**means):
            return {t: m + flat * (i + 1) for i, (t, m) in enumerate(means.items())}
        same = boot(sentence=.7, window2=.7, window3=.7)
        got = dims.compare_units({'pole_auc': boot(sentence=.8, window2=.7, window3=.7), 'stability': same})
        self.assertEqual(got['favoured'], 'sentence')
        small = dims.compare_units({'pole_auc': boot(sentence=.715, window2=.7, window3=.7), 'stability': same})
        self.assertIsNone(small['favoured'])
        traded = dims.compare_units({'pole_auc': boot(sentence=.8, window2=.7, window3=.7),
                                     'stability': boot(sentence=.6, window2=.7, window3=.7)})
        self.assertIsNone(traded['favoured'])

    def report(self, **change):
        def pole(low):
            return {'ci': (low, .9), 'within_document_ci': (low, .9)}
        v = {'high': .6, 'low': .6, 'col': .1, 'row': .1, 'score': .4, 'leak': .3, 'writers': .7, 'single': .2,
             'median': .6} | change
        return {'poles': {'high_vs_free': pole(v['high']), 'free_vs_low': pole(v['low'])},
                'margin': {'value': .2, 'ci': (v['col'], .3)}, 'row_margin': {'value': .2, 'ci': (v['row'], .3)},
                'score_correlation': {'largest_other': .3, 'other': 'x', 'ci': (.1, v['score'])},
                'pair_leakage': {'largest': v['leak'], 'other': 'x'},
                'stability': {'between_writers': {'min': v['writers']},
                              'single_generations': {'min': v['single'], 'median': v['median']}}}

    def test_shape_rule_needs_every_condition(self):
        shape = lambda skip=(), **k: dims.shape_of(self.report(**k), skip)
        self.assertEqual(shape()['shape'], 'two_sided')
        self.assertEqual(shape(low=.49)['shape'], 'one_sided_high')
        self.assertEqual(shape(high=.3)['shape'], 'one_sided_low')
        self.assertEqual(shape(high=.4, low=float('nan'))['shape'], 'not_distinct')
        for k, bad in {'column': {'col': -.01}, 'row': {'row': -.01}, 'score': {'score': .51}, 'leakage': {'leak': .5},
                       'writers': {'writers': .49}, 'generations': {'single': -.1}}.items():
            got = shape(**bad)
            self.assertEqual((got['shape'], got['failed']), ('not_distinct', [k]))
            self.assertEqual(shape((k,), **bad)['shape'], 'two_sided')
        self.assertEqual(shape(median=.4)['failed'], ['generations'])
        self.assertEqual(shape(col=float('nan'))['failed'], ['column'])

    def test_a_pole_must_hold_inside_documents(self):
        r = self.report()
        r['poles']['free_vs_low']['within_document_ci'] = (.45, .6)
        self.assertEqual(dims.shape_of(r)['shape'], 'one_sided_high')

    def test_margins_tell_an_overlapping_marker_list_from_an_overlapping_direction(self):
        rng = np.random.default_rng(3)
        a, b, c = rng.normal(size=(3, 3000))
        noise = lambda s=.5: rng.normal(size=3000) * s
        axes = {'a': {'m': a + noise()}, 'b': {'m': b + noise()}, 'c': {'m': c + noise()}}
        full = {'a': a + noise(), 'b': a + .2 * b + noise(), 'c': c + noise()}  # direction b mostly measures a
        diffs = {'a': np.tile([1., 0, 0], (9, 1)), 'b': np.tile([1., .2, 0], (9, 1)), 'c': np.tile([0, 0, 1.], (9, 1))}
        doc = np.repeat(np.arange(30), 100)
        got, matrices = dims.cross_report(axes, full, diffs, doc, es.document_draws(30, 80, 1))
        self.assertEqual(got['b']['margin']['other'], 'a')
        self.assertLess(got['b']['margin']['value'], 0)
        self.assertLess(got['a']['row_margin']['ci'][0], .1)
        self.assertGreater(got['a']['margin']['ci'][0], .5)
        self.assertGreater(got['b']['pair_leakage']['largest'], .5)
        self.assertGreater(got['b']['score_correlation']['ci'][1], .5)
        for m in ('margin', 'row_margin'):
            self.assertGreater(got['c'][m]['ci'][0], .5)
        self.assertLess(got['c']['pair_leakage']['largest'], .1)
        self.assertEqual(np.shape(matrices['marker_by_marker']), (3, 3))

    def test_margins_change_when_a_failing_direction_is_left_out(self):
        rng = np.random.default_rng(5)
        a, b, c = rng.normal(size=(3, 3000))
        noise = lambda s=.5: rng.normal(size=3000) * s
        axes = {'a': {'m': a + noise()}, 'b': {'m': b + noise()}, 'c': {'m': c + noise()}}
        full = {'a': a + noise(), 'b': a + .2 * b + noise(), 'c': c + noise()}  # b fails: it reads a
        diffs = {k: np.tile(v, (9, 1)) for k, v in (('a', [1., 0, 0]), ('b', [1., .2, 0]), ('c', [0, 0, 1.]))}
        doc = np.repeat(np.arange(30), 100)
        got, matrices = dims.cross_report(axes, full, diffs, doc, es.document_draws(30, 80, 1))
        self.assertIn('b', matrices['failing'])
        self.assertNotIn('c', matrices['failing'])
        self.assertEqual(got['a']['row_margin']['other'], 'b')
        self.assertEqual(got['a']['without_failing']['row_margin']['other'], 'c')
        self.assertGreater(got['a']['without_failing']['row_margin']['value'], got['a']['row_margin']['value'] + .3)
        _, named = dims.cross_report(axes, full, diffs, doc, es.document_draws(30, 80, 1), ('c',))
        self.assertIn('c', named['failing'])  # no candidate

    def test_the_coverage_free_table_shows_what_the_margins_miss(self):
        rng = np.random.default_rng(6)
        doc, n = np.repeat(np.arange(30), 200), 6000
        common, rare = rng.random(n) < .4, rng.random(n) < .01
        axes = {k: {'m': g / 2, 'high': g, 'low': g & False, 'free': ~g} for k, g in (('a', common), ('b', rare))}
        full = {'a': common * .8 + rare * 3. + rng.normal(size=n), 'b': rare * 3. + rng.normal(size=n)}
        diffs = {'a': np.tile([1., 0], (9, 1)), 'b': np.tile([0, 1.], (9, 1))}
        draws = es.document_draws(30, 100, 1)
        got, _ = dims.cross_report(axes, full, diffs, doc, draws, ())
        for m in ('margin', 'row_margin'):
            self.assertGreater(got['a'][m]['ci'][0], 0)
        table = dims.coverage_free(axes, full, doc, draws, least=30)
        self.assertEqual((table['a']['reads'], table['a']['other']), ('another', 'b high'))
        self.assertEqual(table['b']['reads'], 'own')
        self.assertGreater(table['a']['groups']['b high']['auc'], table['a']['groups']['a high']['auc'] + .1)

    def test_length_and_document_are_removed_from_a_pole_figure(self):
        rng = np.random.default_rng(7)
        doc, words = np.repeat(np.arange(30), 100), rng.integers(5, 60, 3000)
        high = rng.random(3000) < words / 100  # longer sentences are marked more often, and nothing else
        d = np.log(words) + rng.normal(size=30)[doc] + rng.normal(size=3000) * .3
        nums = {'doc': doc, 'words': words, 'keep': np.ones(3000, bool), 'area': np.zeros(30, int)}
        got = dims.pole_report({'high': high, 'low': high & False, 'free': ~high}, d, nums, es.document_draws(30, 80, 1))
        self.assertGreater(got['high_vs_free']['within_document_ci'][0], .6)
        lo, hi = got['high_vs_free']['removed']['within_document_ci']
        self.assertTrue(lo < .5 < hi or abs(got['high_vs_free']['removed']['within_document'] - .5) < .03)

    def test_within_auc_equals_the_full_report(self):
        rng = np.random.default_rng(8)
        doc, x, pos = np.repeat(np.arange(8), 40), np.round(rng.normal(size=320), 1), rng.random(320) < .3
        draws = es.document_draws(8, 25, 4)
        value, boot = es.within_auc(x, pos, ~pos, doc, draws)
        full = es.auc_report(x, pos, ~pos, doc, np.zeros(8, int), draws)[0]
        self.assertAlmostEqual(value, full['within_document'])
        np.testing.assert_allclose(es.interval(boot), full['within_document_ci'])

    def test_cross_bootstrap_equals_the_pairwise_one(self):
        rng = np.random.default_rng(2)
        doc, draws = np.repeat(np.arange(8), 40), es.document_draws(8, 25, 4)
        x, y = np.round(rng.normal(size=320)), rng.normal(size=320)
        y += x
        got = es.bootstrap_cross(np.column_stack([x, y]), doc, draws)
        np.testing.assert_allclose(got[:, 0, 1], es.bootstrap_spearman(x, y, doc, draws))

    def test_deletion_cuts_the_markers_and_the_control_spares_them(self):
        text = 'Perhaps the old lamp by the gate seems dim.'
        a, b = dims.deleted_and_control(text, 'hedged_asserted', True, np.random.default_rng(0))
        self.assertEqual(a, 'the old lamp by the gate dim.')
        self.assertEqual(len(b.split()), 7)
        self.assertTrue(b.startswith('Perhaps') and 'seems' in b)


if __name__ == '__main__':
    if sys.argv[1:] == ['write-example']:
        with tempfile.TemporaryDirectory() as tmp:
            made = synthetic_run(tmp)[-1]
        made['run'] = 'synthetic-example'
        er.EXAMPLE.write_text(json.dumps(made, indent=1) + '\n', encoding='utf-8')
    else:
        unittest.main()
