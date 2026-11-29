"""CO-13 genre-file scaffold: tests (LLM-built synthetic inputs only)."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from service.genre import load_genre, validate_genre
from service import genre_scaffold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, 'examples', 'demo', 'genre.json')


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = genre_scaffold.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class ScaffoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, 'g.json')

    def tearDown(self):
        self.tmp.cleanup()

    def test_new_validates(self):
        code, _, _ = run('new', self.out, '--name', 'my-genre')
        self.assertEqual(code, 0)
        obj = load_genre(self.out)
        self.assertEqual(obj['genre'], 'my-genre')
        self.assertEqual(len(obj['moves']), 3)
        self.assertTrue(any(k.startswith('_') for k in obj))
        for m in obj['moves']:
            for key in ('id', 'name', 'definition', 'near_miss'):
                self.assertIn('TODO', m[key])

    def test_new_moves_and_section_types(self):
        code, _, _ = run('new', self.out, '--name', 'g', '--moves', '5',
                         '--section-types', 'intro,results')
        self.assertEqual(code, 0)
        obj = validate_genre(json.load(open(self.out, encoding='utf-8')))
        self.assertEqual(len(obj['moves']), 5)
        self.assertEqual([t['id'] for t in obj['section_types']], ['intro', 'results'])

    def test_new_missing_parent_exits_2(self):
        out = os.path.join(self.tmp.name, 'nope', 'g.json')
        code, _, err = run('new', out, '--name', 'g')
        self.assertEqual(code, 2)
        self.assertNotIn('Traceback', err)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertFalse(os.path.exists(out))

    def test_bad_move_count_rejected(self):
        for n in ('0', '11'):
            code, _, err = run('new', self.out, '--name', 'g', '--moves', n)
            self.assertNotEqual(code, 0)
            self.assertFalse(os.path.exists(self.out))

    def test_check_fresh_scaffold_lists_placeholders(self):
        run('new', self.out, '--name', 'g')
        code, out, _ = run('check', self.out)
        self.assertNotEqual(code, 0)
        self.assertIn('moves[0].id', out)
        self.assertIn('moves[2].definition', out)

    def test_check_filled_values_containing_todo_pass(self):
        obj = genre_scaffold.scaffold('g', 2)
        for i, m in enumerate(obj['moves'], 1):
            m['id'] = f'move{i}'
            m['name'] = f'Move {i}'
            m['definition'] = 'Writer checks the TODO list before reporting.'
            m['positive_examples'] = ['MASTODON reports grew.', 'See the TODO list.']
            m['near_miss'] = 'A todo-ish aside.'
        obj['legend']['colors'] = {'move1': '#111111', 'move2': '#222222'}
        with open(self.out, 'w', encoding='utf-8') as fh:
            fh.write(genre_scaffold.dumps(validate_genre(obj)))
        code, out, _ = run('check', self.out)
        self.assertEqual(code, 0, out)
        self.assertEqual(genre_scaffold.placeholders(obj), [])

    def test_check_fresh_scaffold_lists_every_marker(self):
        run('new', self.out, '--name', 'g', '--moves', '2', '--section-types', 'a')
        code, out, _ = run('check', self.out)
        self.assertEqual(code, 1)
        for f in ('moves[0].id', 'moves[0].name', 'moves[0].definition',
                  'moves[0].positive_examples[1]', 'moves[1].near_miss',
                  'legend.colors.TODO-move-1 (key)', 'legend.colors.TODO-move-2 (key)',
                  'section_types[0].name', 'section_types[0].headings[0]'):
            self.assertIn(f'  {f}\n', out)
        self.assertIn('16 placeholder', out)

    def test_check_demo_passes(self):
        code, _, _ = run('check', DEMO)
        self.assertEqual(code, 0)

    def test_check_invalid_file(self):
        with open(self.out, 'w', encoding='utf-8') as fh:
            fh.write('{"genre": "x"}')
        code, _, err = run('check', self.out)
        self.assertNotEqual(code, 0)
        self.assertIn('version', err)

    def test_overwrite_refused_without_force(self):
        with open(self.out, 'w', encoding='utf-8') as fh:
            fh.write('keep')
        code, _, err = run('new', self.out, '--name', 'g')
        self.assertNotEqual(code, 0)
        self.assertIn('--force', err)
        with open(self.out, encoding='utf-8') as fh:
            self.assertEqual(fh.read(), 'keep')

    def test_force_rerun_byte_identical(self):
        run('new', self.out, '--name', 'g', '--section-types', 'a,b')
        with open(self.out, 'rb') as fh:
            first = fh.read()
        code, _, _ = run('new', self.out, '--name', 'g', '--section-types', 'a,b', '--force')
        self.assertEqual(code, 0)
        with open(self.out, 'rb') as fh:
            self.assertEqual(fh.read(), first)

    def test_module_entrypoint(self):
        proc = subprocess.run([sys.executable, '-m', 'service.genre_scaffold', 'check', DEMO],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


def _inv(**rows):
    """LLM-built synthetic inventory: heading -> (documents, n_areas, occurrences)."""
    return {h.replace('_', ' '): {'documents': d, 'areas': {f'area-{i}': 1 for i in range(a)},
                                  'levels': {'2': o}, 'occurrences': o, 'section_type': None}
            for h, (d, a, o) in rows.items()}


class SectionTypeCandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.inp = os.path.join(self.tmp.name, 'headings.json')
        self.out = os.path.join(self.tmp.name, 'cand.json')

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, obj, path=None):
        with open(path or self.inp, 'w', encoding='utf-8') as fh:
            fh.write(obj if isinstance(obj, str) else json.dumps(obj))

    def cands(self, *extra):
        code, out, err = run('section-types', self.inp, self.out, *extra)
        self.assertEqual(code, 0, err)
        with open(self.out, encoding='utf-8') as fh:
            return json.load(fh)['section_types'], out

    def test_default_threshold_and_order(self):
        self.write(_inv(zeta_part=(3, 2, 5), alpha_part=(3, 1, 4), mid_part=(5, 2, 9),
                        lone_part=(1, 1, 1)))
        c, out = self.cands()
        self.assertEqual([x['headings'] for x in c],
                         [['mid part'], ['alpha part'], ['zeta part']])
        self.assertIn('3 candidate', out)
        self.assertIn('1 below threshold', out)

    def test_min_docs(self):
        self.write(_inv(a_part=(3, 1, 3), b_part=(2, 1, 2), c_part=(1, 1, 1)))
        c, _ = self.cands('--min-docs', '3')
        self.assertEqual([x['headings'] for x in c], [['a part']])
        c, _ = self.cands('--min-docs', '1', '--force')
        self.assertEqual(len(c), 3)

    def test_evidence_counts(self):
        self.write(_inv(x_part=(4, 3, 7)))
        c, _ = self.cands()
        self.assertEqual(c[0]['_evidence'], {'documents': 4, 'areas': 3, 'occurrences': 7})
        inv = _inv(x_part=(4, 3, 7))
        inv['x part']['areas'] = ['a', 'b']  # list form also counted
        self.write(inv)
        c, _ = self.cands('--force')
        self.assertEqual(c[0]['_evidence']['areas'], 2)

    def test_genre_leaves_out_mapped(self):
        self.write(_inv(intro_part=(3, 1, 3), other_part=(2, 1, 2)))
        g = os.path.join(self.tmp.name, 'g.json')
        genre = genre_scaffold.scaffold('t', 1)
        genre['section_types'] = [{'id': 'i', 'name': 'I', 'headings': ['1. Intro Part:']}]
        self.write(json.dumps(genre), g)
        c, out = self.cands('--genre', g)
        self.assertEqual([x['headings'] for x in c], [['other part']])
        self.assertIn('1 already mapped', out)

    def test_placeholders_unique_and_detected_and_paste_validates(self):
        self.write(_inv(a_part=(3, 1, 3), b_part=(2, 1, 2)))
        c, _ = self.cands()
        ids = [x['id'] for x in c]
        self.assertEqual(len(set(ids)), len(ids))
        genre = genre_scaffold.scaffold('t', 1)
        genre['section_types'] = c
        validate_genre(genre)
        left = genre_scaffold.placeholders(genre)
        for i in range(len(c)):
            self.assertIn(f'section_types[{i}].id', left)
            self.assertIn(f'section_types[{i}].name', left)

    def test_stdout_has_no_heading_text(self):
        self.write(_inv(secretive_heading=(3, 1, 3), hidden_words=(1, 1, 1)))
        code, out, err = run('section-types', self.inp, self.out)
        self.assertEqual(code, 0)
        for w in ('secretive', 'hidden'):
            self.assertNotIn(w, out + err)

    def test_existing_out_needs_force(self):
        self.write(_inv())
        self.write('{}', self.out)
        self.assertEqual(run('section-types', self.inp, self.out)[0], 2)
        self.assertEqual(run('section-types', self.inp, self.out, '--force')[0], 0)

    def test_malformed_input_exits_2(self):
        for bad in ('not json', '[]', '{"h": 3}', '{"h": {"areas": []}}',
                    '{"h": {"documents": 2, "areas": 3, "occurrences": 2}}'):
            self.write(bad)
            code, out, err = run('section-types', self.inp, self.out)
            self.assertEqual(code, 2, bad)
            self.assertFalse(os.path.exists(self.out))

    def test_empty_inventory(self):
        self.write({})
        c, out = self.cands()
        self.assertEqual(c, [])
        self.assertIn('0 candidate', out)

    # R274 residuals (a)-(d)
    def test_min_docs_below_1_exits_2(self):
        self.write(_inv(a_part=(3, 1, 3)))
        for v in ('0', '-1'):
            code, _, _ = run('section-types', self.inp, self.out, '--min-docs', v)
            self.assertEqual(code, 2)
            self.assertFalse(os.path.exists(self.out))

    def test_boolean_counts_malformed(self):
        for key in ('documents', 'occurrences'):
            inv = _inv(a_part=(3, 1, 3))
            inv['a part'][key] = True
            self.write(inv)
            self.assertEqual(run('section-types', self.inp, self.out)[0], 2, key)
        inv = _inv(a_part=(3, 1, 3))
        inv['a part']['areas'] = {'area-0': True}
        self.write(inv)
        self.assertEqual(run('section-types', self.inp, self.out)[0], 2)
        self.assertFalse(os.path.exists(self.out))

    def test_empty_normalized_key_counted(self):
        inv = _inv(a_part=(3, 1, 3))
        inv['1. :'] = {'documents': 4, 'areas': {}, 'occurrences': 4}
        self.write(inv)
        c, out = self.cands()
        self.assertEqual([x['headings'] for x in c], [['a part']])
        self.assertIn('1 empty heading(s) skipped', out)

    def test_colliding_keys_exit_2_without_text(self):
        inv = _inv(quiet_part=(3, 1, 3), other_part=(1, 1, 1))
        inv['2. Quiet Part:'] = {'documents': 1, 'areas': {}, 'occurrences': 1}
        self.write(inv)
        code, out, err = run('section-types', self.inp, self.out)
        self.assertEqual(code, 2)
        self.assertIn('2 inventory keys', err)
        self.assertNotIn('quiet', (out + err).lower())
        self.assertFalse(os.path.exists(self.out))

    def test_below_threshold_collision_merges(self):
        base = _inv(solid_part=(3, 1, 3))
        self.write(base)
        c0, _ = self.cands()
        inv = dict(base)
        inv.update(_inv(quiet_part=(1, 1, 1)))
        inv['2. Quiet Part:'] = {'documents': 1, 'areas': {}, 'occurrences': 1}
        self.write(inv)
        c, out = self.cands('--force')
        self.assertEqual(c, c0)
        self.assertIn('2 colliding below-threshold key(s) merged', out)
        self.assertNotIn('quiet', out.lower())

    def test_no_merged_text_without_collision(self):
        self.write(_inv(solid_part=(3, 1, 3), other_part=(1, 1, 1)))
        _, out = self.cands()
        self.assertNotIn('colliding', out)

    def test_collision_with_at_threshold_key_exits_2_count_only(self):
        inv = _inv(quiet_part=(1, 1, 1), other_part=(1, 1, 1), solid_part=(3, 1, 3))
        inv['2. Quiet Part:'] = {'documents': 2, 'areas': {}, 'occurrences': 2}
        inv['Other Part:'] = {'documents': 1, 'areas': {}, 'occurrences': 1}
        self.write(inv)
        code, out, err = run('section-types', self.inp, self.out)
        self.assertEqual(code, 2)
        self.assertIn('2 inventory keys', err)
        self.assertNotIn('quiet', (out + err).lower())
        self.assertFalse(os.path.exists(self.out))


class SectionTypeVariantTests(unittest.TestCase):
    """--variants (R274); reuses the candidate tests' fixtures."""
    setUp = SectionTypeCandidateTests.setUp
    tearDown = SectionTypeCandidateTests.tearDown
    write = SectionTypeCandidateTests.write
    cands = SectionTypeCandidateTests.cands

    def var(self, *extra):
        c, out = self.cands('--variants', *extra)
        return {x['headings'][0]: x.get('_variants') for x in c}, c, out

    def test_whole_word_phrase_match(self):
        self.write(_inv(data_method=(3, 1, 3), data_method_notes=(1, 1, 1),
                        the_data_method=(1, 1, 1), data_methodology=(1, 1, 1),
                        bigdata_method=(1, 1, 1)))
        v, c, _ = self.var()
        self.assertEqual(v['data method'], [{'heading': 'data method notes', 'documents': 1},
                                            {'heading': 'the data method', 'documents': 1}])
        self.assertEqual(c[0]['_evidence']['variants'], 2)

    def test_longest_candidate_wins(self):
        self.write(_inv(study_design=(3, 1, 3), design=(4, 1, 4),
                        study_design_overview=(1, 1, 1), design_choices=(1, 1, 1)))
        v, _, _ = self.var()
        self.assertEqual(v['study design'], [{'heading': 'study design overview', 'documents': 1}])
        self.assertEqual(v['design'], [{'heading': 'design choices', 'documents': 1}])

    def test_tie_goes_to_more_documents_then_heading(self):
        self.write(_inv(alpha_x=(2, 1, 2), omega_x=(3, 1, 3), alpha_x_omega_x=(1, 1, 1),
                        beta_y=(2, 1, 2), zeta_y=(2, 1, 2), zeta_y_beta_y=(1, 1, 1)))
        v, _, _ = self.var()
        self.assertEqual(v['omega x'], [{'heading': 'alpha x omega x', 'documents': 1}])
        self.assertEqual(v['alpha x'], [])
        self.assertEqual(v['beta y'], [{'heading': 'zeta y beta y', 'documents': 1}])
        self.assertEqual(v['zeta y'], [])

    def test_mapped_and_threshold_never_variants(self):
        self.write(_inv(field_notes=(3, 1, 3), field_notes_extra=(2, 1, 2),
                        mapped_field_notes=(1, 1, 1), field_notes_tail=(1, 1, 1)))
        g = os.path.join(self.tmp.name, 'g.json')
        genre = genre_scaffold.scaffold('t', 1)
        genre['section_types'] = [{'id': 'm', 'name': 'M', 'headings': ['Mapped Field Notes']}]
        self.write(json.dumps(genre), g)
        v, _, _ = self.var('--genre', g)
        self.assertEqual(v['field notes'], [{'heading': 'field notes tail', 'documents': 1}])
        self.assertEqual(v['field notes extra'], [])

    def test_short_candidate_gets_none(self):
        self.write(_inv(abc=(3, 1, 3), abc_more=(1, 1, 1), abcd=(3, 1, 3), abcd_more=(1, 1, 1)))
        v, _, _ = self.var()
        self.assertEqual(v['abc'], [])
        self.assertEqual(v['abcd'], [{'heading': 'abcd more', 'documents': 1}])

    def test_ordering(self):
        self.write(_inv(core_topic=(5, 1, 5), zed_core_topic=(1, 1, 1),
                        core_topic_b=(1, 1, 1), core_topic_a=(1, 1, 1)))
        v, _, out = self.var('--min-docs', '2')
        self.assertEqual([x['heading'] for x in v['core topic']],
                         ['core topic a', 'core topic b', 'zed core topic'])
        self.write(_inv(core_topic=(5, 1, 5), zed_core_topic=(2, 1, 2), core_topic_a=(1, 1, 1)))
        v, _, out = self.var('--min-docs', '3', '--force')
        self.assertEqual(v['core topic'], [{'heading': 'zed core topic', 'documents': 2},
                                           {'heading': 'core topic a', 'documents': 1}])
        self.assertIn('2 variant(s) listed', out)

    def test_without_variants_byte_identical(self):
        self.write(_inv(core_topic=(3, 2, 4), core_topic_more=(1, 1, 1)))
        self.assertEqual(run('section-types', self.inp, self.out)[0], 0)
        expected = (
            '{\n  "section_types": [\n    {\n      "id": "TODO-section-1",\n'
            '      "name": "TODO-section-1-name",\n      "headings": [\n'
            '        "core topic"\n      ],\n      "_evidence": {\n'
            '        "documents": 3,\n        "areas": 2,\n        "occurrences": 4\n'
            '      }\n    }\n  ]\n}\n')
        with open(self.out, encoding='utf-8') as fh:
            self.assertEqual(fh.read(), expected)

    def test_paste_with_variants_validates_and_check(self):
        self.write(_inv(core_topic=(3, 1, 3), core_topic_more=(1, 1, 1)))
        _, c, _ = self.var()
        self.assertTrue(c[0]['_variants'])
        g = os.path.join(self.tmp.name, 'g.json')
        genre = genre_scaffold.scaffold('t', 1)
        genre['moves'] = [{'id': 'm', 'name': 'M', 'definition': 'd.',
                           'positive_examples': ['a', 'b'], 'near_miss': 'n'}]
        genre['legend']['colors'] = {'m': '#000000'}
        genre['section_types'] = c
        validate_genre(genre)
        self.write(json.dumps(genre), g)
        code, out, _ = run('check', g)
        self.assertEqual(code, 1)
        self.assertEqual(sorted(l.strip() for l in out.splitlines()[1:]),
                         ['section_types[0].id', 'section_types[0].name'])

    def test_variants_output_has_no_heading_text(self):
        self.write(_inv(secretive_heading=(3, 1, 3), secretive_heading_hidden=(1, 1, 1)))
        code, out, err = run('section-types', self.inp, self.out, '--variants')
        self.assertEqual(code, 0)
        for w in ('secretive', 'hidden'):
            self.assertNotIn(w, out + err)
        self.assertIn('1 variant(s) listed', out)
        self.assertIn('1 candidate(s) with variants', out)

    def test_below_threshold_collision_listed_once_with_max_documents(self):
        inv = _inv(solid_part=(3, 1, 3), solid_part_notes=(1, 1, 1))
        inv['2. Solid Part Notes:'] = {'documents': 1, 'areas': {}, 'occurrences': 1}
        self.write(inv)
        v, c, out = self.var()
        listed = [x for x in v['solid part'] if x['heading'] == 'solid part notes']
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]['documents'], 1)
        self.assertEqual(c[0]['_evidence']['variants'], 1)

    def test_max_documents_of_merged_alias(self):
        inv = _inv(solid_part=(5, 1, 5), solid_part_notes=(1, 1, 1))
        inv['2. Solid Part Notes:'] = {'documents': 1, 'areas': {}, 'occurrences': 1}
        self.write(inv)
        v, _, out = self.var('--min-docs', '4')
        self.assertEqual(v['solid part'], [{'heading': 'solid part notes', 'documents': 1}])
        inv['2. Solid Part Notes:']['documents'] = 3
        self.write(inv)
        v, _, _ = self.var('--min-docs', '4', '--force')
        self.assertEqual(v['solid part'], [{'heading': 'solid part notes', 'documents': 3}])
        self.assertIn('2 colliding below-threshold key(s) merged', out)


if __name__ == '__main__':
    unittest.main()
