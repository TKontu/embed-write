"""Tests for MV-59: Gate (5) gold-slice doc-review page builder and D-100 person-touchpoint reader."""
import hashlib
import http.server
import io
import json
from pathlib import Path
import re
import socketserver
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import closed_labelling as cl
from experiments import closed_labelling_gold as gold
from experiments import move_tagger_multi as mtm
from service import review_placement as rp
from tests.test_move_tagger_multi import FakeEngine, invented_config as _mtm_invented_config

TEMPLATE_SHA = gold.TEMPLATE_SHA  # captured at import time before any test patches gold.TEMPLATE_SHA
_SYNTHETIC_TEMPLATE = b'<!doctype html><script type="application/json" id="review-data">\n{}\n</script>'


class _GoldTemplateTestCase(unittest.TestCase):
    """Patch gold.TEMPLATE / gold.TEMPLATE_SHA with a temp doc-review template so tests never need /work/reviewserver."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tpl = Path(tmp.name) / 'index.html'
        tpl.write_bytes(_SYNTHETIC_TEMPLATE)
        tpl_sha = hashlib.sha256(_SYNTHETIC_TEMPLATE).hexdigest()
        for target, name, value in (
            (gold, 'TEMPLATE', tpl),
            (gold, 'TEMPLATE_SHA', tpl_sha),
            (rp, 'TEMPLATE', tpl),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)


def _invented_scheme():
    return {
        'other': 'Fits none of the named roles.',
        'examples_line': True,
        'roles': [
            {
                'name': 'claim',
                'definition': 'States a claim or proposition.',
                'test': 'Does it assert a claim?',
                'examples': [
                    {'text': 'Example claim alpha.', 'doc': 'ex0', 'section': 'ex_s0'},
                    {'text': 'Example claim beta.', 'doc': 'ex1', 'section': 'ex_s0'},
                ],
            },
            {
                'name': 'evidence',
                'definition': 'Provides supporting evidence.',
                'test': 'Does it give evidence?',
                'examples': [
                    {'text': 'Example evidence alpha.', 'doc': 'ex0', 'section': 'ex_s1'},
                    {'text': 'Example evidence beta.', 'doc': 'ex1', 'section': 'ex_s1'},
                ],
            },
        ],
        'marks': [
            {
                'name': 'hedged',
                'definition': 'Expresses epistemic hedging.',
                'test': 'Does it hedge certainty?',
                'no': 'Direct unhedged statement.',
                'yes_line': True,
                'examples': [
                    {'text': 'It may hold.', 'doc': 'ex0', 'section': 'ex_s2'},
                    {'text': 'It could hold.', 'doc': 'ex1', 'section': 'ex_s2'},
                ],
            },
            {
                'name': 'contrast',
                'definition': 'Contrasts two positions.',
                'test': 'Does it contrast positions?',
                'no': 'No contrast is stated.',
                'yes_line': False,
                'examples': [
                    {'text': 'However, the opposite holds.', 'doc': 'ex0', 'section': 'ex_s3'},
                    {'text': 'By contrast, this fails.', 'doc': 'ex1', 'section': 'ex_s3'},
                ],
            },
        ],
    }


def _invented_sections(n_docs=4, sents_per_doc=4):
    sections = []
    for d in range(n_docs):
        frame = [f'Invented sentence {j} of doc {d}.' for j in range(sents_per_doc)]
        sections.append({
            'doc': f'd{d}',
            'section': 's0',
            'area': f'area_{d % 2}',
            'use': 'main',
            'heading': f'Invented Heading {d}',
            'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
        })
    return sections


def _invented_config(**overrides):
    cfg = {
        'page_id': 'mv59-invented-test',
        'title': 'Invented Gold Slice Check',
        'subtitle': 'Blind check on invented sections. No model answers are shown.',
        'meta': {'Scope': 'invented test slice'},
        'tasks': ['role', 'hedged'],
        'none_option': 'none of these',
        'mark_options': {'yes': 'Yes', 'no': 'No', 'unsure': 'Unsure'},
        'min_answered': 4,
        'person_certainty': 0.60,
        'published_kappa_range': [0.55, 0.71],
        'bootstrap_draws': 200,
        'bootstrap_seed': 59001,
        'soft_vote_weight': 0.6,
        'not_shown': ['excluded-doc-99'],
    }
    cfg.update(overrides)
    return cfg


def _write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows):
    path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')


def _invented_report(scheme):
    return {
        'roles': [r['name'] for r in scheme['roles']] + ['other'],
        'marks': [m['name'] for m in scheme['marks']],
    }


def _invented_table(sections, *, role_fn, mark_fn):
    rows = []
    for d_idx, sec in enumerate(sections):
        n_s = sum(len(p['frame']) for p in sec['paragraphs'])
        a, b = sec.get('stretch', (0, n_s))
        for j in range(a, b):
            ra, rb = role_fn(d_idx, j)
            rsoft = None if (ra is None or rb is None) else ({ra: 1.0} if ra == rb else {ra: 0.5, rb: 0.5})
            marks = {}
            for m_name in ('hedged', 'contrast'):
                ma, mb = mark_fn(m_name, d_idx, j)
                msoft = None if not ({ma, mb} <= {'yes', 'no'}) else ((ma == 'yes') + (mb == 'yes')) / 2.0
                marks[m_name] = {'A': ma, 'B': mb, 'soft': msoft}
            rows.append({
                'doc': sec['doc'],
                'section': sec['section'],
                'sentence': j,
                'area': sec['area'],
                'use': sec['use'],
                'counts': sec['use'] == 'main',
                'top_up': [],
                'fold': d_idx % 2,
                'role': {'A': ra, 'B': rb, 'soft': rsoft},
                'marks': marks,
            })
    return rows


def _make_server_answers(page_id, page_sha256, choices_by_id, notes_by_id=None):
    notes_by_id = notes_by_id or {}
    answers = {}
    for idx, (ann_id, choice) in enumerate(choices_by_id.items()):
        entry = {
            'title': f'Item {ann_id}',
            'kind': 'question',
            'status': 'decided' if choice is not None else 'open',
            'choice': choice,
            'at': f'2026-12-15T04:00:{idx:02d}Z',
        }
        if ann_id in notes_by_id:
            entry['note'] = notes_by_id[ann_id]
        answers[ann_id] = entry
    return {
        page_id: {
            'schema': 'doc-review-answers/1',
            'doc_id': f'{page_id}:{page_sha256}',
            'exported_at': '2026-12-15T04:10:00Z',
            'answers': answers,
        }
    }


class GoldBuildTests(_GoldTemplateTestCase):
    def test_pinned_template_sha_constant(self):
        self.assertEqual(TEMPLATE_SHA, '4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6')

    def test_build_is_blind_with_hints_appendix_and_zero_model_answers(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme_p = base / 'scheme.json'
            sections_p = base / 'sections.jsonl'
            cfg_p = base / 'config.json'
            out_dir = base / 'out'
            root_dir = base / 'root'
            _write_json(scheme_p, _invented_scheme())
            _write_jsonl(sections_p, _invented_sections(n_docs=2, sents_per_doc=3))
            _write_json(cfg_p, _invented_config())

            # Neither table.jsonl nor report.json exists anywhere in base.
            res = gold.build(scheme_p, sections_p, cfg_p, out_dir, root_dir)
            self.assertEqual(res['counts']['sentences'], 6)
            self.assertEqual(res['counts']['annotations'], 12)  # 6 sents * 2 tasks
            self.assertTrue((out_dir / 'gold_plan.json').is_file())
            self.assertTrue((out_dir / 'gold_key.json').is_file())

            plan = json.loads((out_dir / 'gold_plan.json').read_text(encoding='utf-8'))
            key = json.loads((out_dir / 'gold_key.json').read_text(encoding='utf-8'))
            for k in ('scheme_sha256', 'sections_sha256', 'config_sha256', 'code_sha256',
                      'template_sha256', 'page_sha256', 'html_sha256', 'key_sha256'):
                self.assertIn(k, plan)
            self.assertEqual(plan['template_sha256'], gold.TEMPLATE_SHA)
            self.assertEqual(len(key['items']), 12)

            html_path = root_dir / 'pages' / 'mv59-invented-test.html'
            self.assertTrue(html_path.is_file())
            html = html_path.read_text(encoding='utf-8')
            m = re.search(r'<script type="application/json" id="review-data">(.*?)</script>', html, re.S)
            self.assertIsNotNone(m)
            view = json.loads(m.group(1))
            self.assertEqual(view['schema'], 'doc-review/1')
            self.assertIn('option_hints', view)
            self.assertIn('claim', view['option_hints'])
            self.assertIn('none of these', view['option_hints'])
            # Definitions appendix at the foot (after all section blocks)
            block_ids = [b['id'] for b in view['blocks']]
            self.assertIn('definitions-heading', block_ids)
            self.assertGreater(block_ids.index('definitions-heading'), block_ids.index('s2-p1'))
            # Zero model answers anywhere in view
            dumped = json.dumps(view)
            self.assertNotIn('A_and_B', dumped)
            self.assertNotIn('"soft"', dumped)
            self.assertTrue(all(a['side'] == 'right' and a['kind'] == 'question' for a in view['annotations']))

    def test_build_refuses_not_shown_template_mismatch_tracked_output_and_bad_config(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme_p = base / 'scheme.json'
            sections_p = base / 'sections.jsonl'
            cfg_p = base / 'config.json'
            _write_json(scheme_p, _invented_scheme())
            _write_jsonl(sections_p, _invented_sections(n_docs=2, sents_per_doc=2))

            # 1. not_shown refusal
            _write_json(cfg_p, _invented_config(not_shown=['d1']))
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sections_p, cfg_p, base / 'out1', base / 'root1')
            self.assertIn('not_shown', str(ctx.exception))

            # 2. TEMPLATE_SHA mismatch refusal
            _write_json(cfg_p, _invented_config())
            fake_tpl = base / 'bad_template.html'
            fake_tpl.write_text('<html><script type="application/json" id="review-data">{}</script></html>',
                                encoding='utf-8')
            with mock.patch.object(gold, 'TEMPLATE', fake_tpl):
                with self.assertRaises(SystemExit) as ctx:
                    gold.build(scheme_p, sections_p, cfg_p, base / 'out2', base / 'root2')
                self.assertIn('template', str(ctx.exception).lower())

            # 2b. Missing template refusal
            missing_tpl = base / 'does_not_exist_template.html'
            with mock.patch.object(gold, 'TEMPLATE', missing_tpl):
                with self.assertRaises(SystemExit) as ctx:
                    gold.build(scheme_p, sections_p, cfg_p, base / 'out2b', base / 'root2b')
                self.assertIn('missing', str(ctx.exception).lower())

            # 3. Tracked-repo output guard
            tracked_out = gold.REPO / 'experiments' / '_mv59_forbidden_out'
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sections_p, cfg_p, tracked_out, base / 'root3')
            self.assertIn('tracked', str(ctx.exception).lower())

            # 4. Duplicate JSON key refusal
            dup_cfg = base / 'dup_config.json'
            raw_cfg = json.dumps(_invented_config())
            dup_cfg.write_text(raw_cfg[:-1] + ', "min_answered": 5}', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sections_p, dup_cfg, base / 'out4', base / 'root4')
            self.assertIn('duplicate', str(ctx.exception).lower())

            # 5. Missing required config key refusal
            bad = _invented_config()
            del bad['soft_vote_weight']
            _write_json(cfg_p, bad)
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sections_p, cfg_p, base / 'out5', base / 'root5')
            self.assertIn('soft_vote_weight', str(ctx.exception))

            # 6. Unknown config key refusal
            bad2 = _invented_config(extra_unknown=123)
            _write_json(cfg_p, bad2)
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sections_p, cfg_p, base / 'out6', base / 'root6')
            self.assertIn('unknown', str(ctx.exception).lower())

    def test_build_handles_multi_stretch_dedup_and_refuses_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme_p = base / 'scheme.json'
            sections_p = base / 'sections.jsonl'
            cfg_p = base / 'config.json'
            _write_json(scheme_p, _invented_scheme())
            _write_json(cfg_p, _invented_config(tasks=['role']))

            sec = _invented_sections(n_docs=1, sents_per_doc=5)[0]
            _write_jsonl(sections_p, [{**sec, 'stretch': [0, 2]}, {**sec, 'stretch': [3, 5]}])
            res = gold.build(scheme_p, sections_p, cfg_p, base / 'out_ok', base / 'root_ok')
            self.assertEqual(res['counts']['sections'], 1)
            self.assertEqual(res['counts']['sentences'], 4)
            key = json.loads((base / 'out_ok' / 'gold_key.json').read_text(encoding='utf-8'))
            asked_indices = [v['sentence'] for v in key['items'].values()]
            self.assertEqual(asked_indices, [0, 1, 3, 4])

            # Overlapping stretches refused
            _write_jsonl(sections_p, [{**sec, 'stretch': [0, 3]}, {**sec, 'stretch': [2, 5]}])
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sections_p, cfg_p, base / 'out_bad', base / 'root_bad')
            self.assertIn('overlap', str(ctx.exception).lower())

    def test_check_config_strips_none_option_before_disjointness_check(self):
        scheme = _invented_scheme()
        for padded in (' claim ', '  CLAIM\t', ' other ', ' OTHER '):
            with self.assertRaises(SystemExit) as ctx:
                gold.check_config(_invented_config(none_option=padded), scheme)
            self.assertIn('disjoint', str(ctx.exception).lower())

    def test_mark_options_validated_without_mark_tasks_and_omitted_from_role_only_hints(self):
        scheme = _invented_scheme()
        # Non-string value in mark_options even when tasks=['role'] -> SystemExit (not AttributeError)
        with self.assertRaises(SystemExit):
            gold.check_config(
                _invented_config(tasks=['role'], mark_options={'yes': 123, 'no': 'No', 'unsure': 'Unsure'}),
                scheme,
            )
        # Duplicate values in mark_options even when tasks=['role'] -> SystemExit
        with self.assertRaises(SystemExit):
            gold.check_config(
                _invented_config(tasks=['role'], mark_options={'yes': 'Yes', 'no': 'Yes', 'unsure': 'Unsure'}),
                scheme,
            )
        # Valid mark_options on role-only build -> mark fallback hints NOT emitted in view['option_hints']
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme_p = base / 'scheme.json'
            sections_p = base / 'sections.jsonl'
            cfg_p = base / 'config.json'
            _write_json(scheme_p, scheme)
            _write_jsonl(sections_p, _invented_sections(n_docs=1, sents_per_doc=2))
            _write_json(
                cfg_p,
                _invented_config(tasks=['role'], mark_options={'yes': 'Yes', 'no': 'No', 'unsure': 'Unsure'}),
            )
            gold.build(scheme_p, sections_p, cfg_p, base / 'out', base / 'root')
            html = (base / 'root' / 'pages' / 'mv59-invented-test.html').read_text(encoding='utf-8')
            m = re.search(r'<script type="application/json" id="review-data">(.*?)</script>', html, re.S)
            self.assertIsNotNone(m)
            view = json.loads(m.group(1))
            for k in ('Yes', 'No', 'Unsure'):
                self.assertNotIn(k, view['option_hints'])

    def test_build_refuses_prompt_example_sections(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme = _invented_scheme()
            scheme_p = base / 'scheme.json'
            cfg_p = base / 'config.json'
            _write_json(scheme_p, scheme)
            _write_json(cfg_p, _invented_config(tasks=['role']))

            # Role prompt-example section ('ex0', 'ex_s0')
            role_ex_sec = _invented_sections(n_docs=1, sents_per_doc=2)[0]
            role_ex_sec['doc'] = 'ex0'
            role_ex_sec['section'] = 'ex_s0'
            sec_p1 = base / 'sec_role_ex.jsonl'
            _write_jsonl(sec_p1, [role_ex_sec])
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sec_p1, cfg_p, base / 'out1', base / 'root1')
            self.assertIn('example', str(ctx.exception).lower())

            # Mark prompt-example section ('ex1', 'ex_s2')
            mark_ex_sec = _invented_sections(n_docs=1, sents_per_doc=2)[0]
            mark_ex_sec['doc'] = 'ex1'
            mark_ex_sec['section'] = 'ex_s2'
            sec_p2 = base / 'sec_mark_ex.jsonl'
            _write_jsonl(sec_p2, [mark_ex_sec])
            with self.assertRaises(SystemExit) as ctx:
                gold.build(scheme_p, sec_p2, cfg_p, base / 'out2', base / 'root2')
            self.assertIn('example', str(ctx.exception).lower())

    def test_build_succeeds_without_host_reviewserver_template(self):
        self.assertFalse(str(gold.TEMPLATE).startswith('/work/reviewserver'))
        real_is_file = Path.is_file
        real_read_bytes = Path.read_bytes

        def _hide_reviewserver_is_file(path_self):
            if str(path_self).startswith('/work/reviewserver'):
                return False
            return real_is_file(path_self)

        def _block_reviewserver_read_bytes(path_self):
            if str(path_self).startswith('/work/reviewserver'):
                raise AssertionError(f'unexpected read of host reviewserver path: {path_self}')
            return real_read_bytes(path_self)

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(Path, 'is_file', _hide_reviewserver_is_file),
            mock.patch.object(Path, 'read_bytes', _block_reviewserver_read_bytes),
        ):
            base = Path(td)
            scheme_p = base / 'scheme.json'
            sections_p = base / 'sections.jsonl'
            cfg_p = base / 'config.json'
            _write_json(scheme_p, _invented_scheme())
            _write_jsonl(sections_p, _invented_sections(n_docs=1, sents_per_doc=2))
            _write_json(cfg_p, _invented_config(tasks=['role']))
            res = gold.build(scheme_p, sections_p, cfg_p, base / 'out', base / 'root')
            self.assertEqual(res['counts']['sentences'], 2)


class GoldSummaryAndReadTests(_GoldTemplateTestCase):
    def _setup_run(self, base: Path, *, cfg_overrides=None, n_docs=4, sents_per_doc=4):
        scheme = _invented_scheme()
        sections = _invented_sections(n_docs=n_docs, sents_per_doc=sents_per_doc)
        cfg = _invented_config(**(cfg_overrides or {}))
        scheme_p = base / 'scheme.json'
        sections_p = base / 'sections.jsonl'
        cfg_p = base / 'config.json'
        out_dir = base / 'out'
        root_dir = base / 'root'
        _write_json(scheme_p, scheme)
        _write_jsonl(sections_p, sections)
        _write_json(cfg_p, cfg)
        gold.build(scheme_p, sections_p, cfg_p, out_dir, root_dir)
        plan = json.loads((out_dir / 'gold_plan.json').read_text(encoding='utf-8'))
        key = json.loads((out_dir / 'gold_key.json').read_text(encoding='utf-8'))
        return scheme, sections, cfg, out_dir, root_dir, plan, key

    def test_summary_is_counts_only_and_leaks_no_notes(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            _, _, cfg, out_dir, root_dir, plan, key = self._setup_run(base, n_docs=2, sents_per_doc=3)
            choices = {}
            notes = {}
            for ann_id, info in key['items'].items():
                if info['task'] == 'role':
                    choices[ann_id] = 'claim' if info['sentence'] % 2 == 0 else 'none of these'
                    notes[ann_id] = 'SECRET_FREE_TEXT_NOTE_SHOULD_NEVER_PRINT'
                else:
                    choices[ann_id] = 'Yes' if info['sentence'] == 0 else 'Unsure'
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(cfg['page_id'], plan['page_sha256'], choices, notes))

            got = gold.summary(out_dir, ans_p)
            dumped = json.dumps(got)
            self.assertNotIn('SECRET_FREE_TEXT_NOTE_SHOULD_NEVER_PRINT', dumped)
            self.assertNotIn('Invented sentence', dumped)
            self.assertEqual(got['tasks']['role']['answered'], 6)
            self.assertTrue(got['tasks']['role']['min_answered_reached'])
            self.assertEqual(got['tasks']['hedged']['unsure'], 4)
            self.assertEqual(got['tasks']['hedged']['valid_for_agreement'], 2)
            self.assertFalse(got['tasks']['hedged']['min_answered_reached'])
            self.assertEqual(got['notes_count'], 6)

    def test_read_hash_mismatch_and_under_min_answered(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme, sections, cfg, out_dir, root_dir, plan, key = self._setup_run(
                base, cfg_overrides={'min_answered': 10}, n_docs=2, sents_per_doc=3
            )
            table_p = base / 'table.jsonl'
            report_p = base / 'report.json'
            _write_json(report_p, _invented_report(scheme))
            _write_jsonl(table_p, _invented_table(
                sections,
                role_fn=lambda d, j: ('claim', 'claim'),
                mark_fn=lambda m, d, j: ('yes', 'yes'),
            ))
            # Only 2 answered -> under min_answered=10
            first_two = list(key['items'].items())[:2]
            choices = {aid: ('claim' if info['task'] == 'role' else 'Yes') for aid, info in first_two}
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(cfg['page_id'], plan['page_sha256'], choices))

            res = gold.read(out_dir, table_p, report_p, ans_p)
            self.assertEqual(res['tasks']['role']['reading'], 'not enough marks')
            self.assertEqual(res['tasks']['hedged']['reading'], 'not enough marks')

            # Tamper scheme.json -> read must refuse
            (base / 'scheme.json').write_text(
                (base / 'scheme.json').read_text(encoding='utf-8') + ' ', encoding='utf-8'
            )
            with self.assertRaises(SystemExit) as ctx:
                gold.read(out_dir, table_p, report_p, ans_p)
            self.assertIn('changed', str(ctx.exception).lower())

    def test_read_d100_classifications_bootstrap_flagging_unsure_and_disagreements(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme, sections, cfg, out_dir, root_dir, plan, key = self._setup_run(
                base,
                cfg_overrides={'min_answered': 4, 'person_certainty': 0.60, 'bootstrap_draws': 300, 'bootstrap_seed': 77},
                n_docs=4,
                sents_per_doc=4,
            )
            # Design readers and person so:
            # - role:
            #   * sentences j=0,1: A=claim, B=claim, person=claim (agree -> 8/8 on claim)
            #   * sentences j=2:   A=evidence, B=evidence, person=none of these -> 'other' (ab_agree disagreement on evidence!)
            #   * sentences j=3:   A=claim, B=evidence, person=none of these -> 'other' (ab_disagree disagreement!)
            #   So overall S(A)=8/16=0.50, S(B)=8/16=0.50, S(AB_agreed)=8/12=0.667 (within noise, ci_lo <= 0.60? Wait:
            #   every doc is identical so bootstrap CI is [0.667, 0.667] -> upper-check note triggered on AB_agreed!
            #   And evidence category has 0/4 agreement -> flagged!)
            # - hedged mark:
            #   * A=yes, B=yes on all 16; person=No on j=0,1,2 (12 sents) and Unsure on j=3 (4 sents)
            #   So valid_answered=12, person_unsure=4, S(A)=S(B)=S(AB)=0.0 -> "further from the person than that noise explains"
            table_p = base / 'table.jsonl'
            report_p = base / 'report.json'
            _write_json(report_p, _invented_report(scheme))

            def role_fn(d, j):
                if j in (0, 1):
                    return ('claim', 'claim')
                if j == 2:
                    return ('evidence', 'evidence')
                return ('claim', 'evidence')

            def mark_fn(m, d, j):
                return ('yes', 'yes')

            _write_jsonl(table_p, _invented_table(sections, role_fn=role_fn, mark_fn=mark_fn))

            choices = {}
            for ann_id, info in key['items'].items():
                j = info['sentence']
                if info['task'] == 'role':
                    choices[ann_id] = 'claim' if j in (0, 1) else 'none of these'
                else:
                    choices[ann_id] = 'Unsure' if j == 3 else 'No'
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(cfg['page_id'], plan['page_sha256'], choices))

            res1 = gold.read(out_dir, table_p, report_p, ans_p)
            res2 = gold.read(out_dir, table_p, report_p, ans_p)
            # Determinism of whole-document bootstrap
            self.assertEqual(res1['tasks'], res2['tasks'])

            # Zero corpus text in gold_results.json
            gold_results_text = (out_dir / 'gold_results.json').read_text(encoding='utf-8')
            self.assertNotIn('Invented sentence', gold_results_text)

            # Role checks
            role_res = res1['tasks']['role']
            self.assertEqual(role_res['published_kappa_range'], [0.55, 0.71])
            self.assertIn('A_vs_B', role_res)
            self.assertIn("within the person's noise", role_res['readers']['A_and_B_agreed']['reading'])
            self.assertIn(
                'and more agreement than a marker right 60% allows: certainty may be too low for these marks, or errors are shared',
                role_res['readers']['A_and_B_agreed']['reading'],
            )
            self.assertIn('evidence', role_res['flagged_categories'])
            self.assertEqual(role_res['disagreements']['ab_agree'], 4)
            self.assertEqual(role_res['disagreements']['ab_disagree'], 4)

            # Hedged mark checks: Unsure excluded, further from person
            hedged_res = res1['tasks']['hedged']
            self.assertEqual(hedged_res['person_unsure'], 4)
            self.assertEqual(hedged_res['valid_answered'], 12)
            self.assertEqual(
                hedged_res['readers']['A_and_B_agreed']['reading'],
                'further from the person than that noise explains',
            )

            # Private disagreements.json split
            dis = json.loads((out_dir / 'disagreements.json').read_text(encoding='utf-8'))
            self.assertEqual(len(dis['tasks']['role']['ab_agree']), 4)
            self.assertEqual(len(dis['tasks']['role']['ab_disagree']), 4)

    def test_read_within_noise_without_upper_check_note(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme, sections, cfg, out_dir, root_dir, plan, key = self._setup_run(
                base,
                cfg_overrides={'tasks': ['role'], 'min_answered': 4, 'person_certainty': 0.60, 'bootstrap_draws': 200},
                n_docs=4,
                sents_per_doc=4,
            )
            table_p = base / 'table.jsonl'
            report_p = base / 'report.json'
            _write_json(report_p, _invented_report(scheme))
            # Docs 0,1 agree 100%; docs 2,3 agree 25% -> mean = 0.625, CI spans below and above 0.60
            _write_jsonl(table_p, _invented_table(
                sections,
                role_fn=lambda d, j: ('claim', 'claim') if j % 2 == 0 else ('evidence', 'evidence'),
                mark_fn=lambda m, d, j: ('yes', 'yes'),
            ))
            choices = {}
            for ann_id, info in key['items'].items():
                d_idx = int(info['doc'][1:])
                j = info['sentence']
                if d_idx in (0, 1) or j == 0:
                    choices[ann_id] = 'claim' if j % 2 == 0 else 'evidence'
                else:
                    choices[ann_id] = 'none of these'
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(cfg['page_id'], plan['page_sha256'], choices))
            res = gold.read(out_dir, table_p, report_p, ans_p)
            reading = res['tasks']['role']['readers']['A_and_B_agreed']['reading']
            self.assertEqual(reading, "within the person's noise")

    def test_load_answers_refuses_wrong_schema_and_falsy_non_dict_server_entry(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            _, _, cfg, out_dir, root_dir, plan, _ = self._setup_run(base, n_docs=1, sents_per_doc=2)
            page_id = cfg['page_id']

            # 1. Wrong/unsupported direct export schema must be refused (not silently return 0 answers)
            bad_schema_p = base / 'bad_schema.json'
            _write_json(bad_schema_p, {
                'schema': 'doc-review-answers/2',
                'doc_id': f"{page_id}:{plan['page_sha256']}",
                'answers': {},
            })
            with self.assertRaises(SystemExit) as ctx:
                gold.summary(out_dir, bad_schema_p)
            self.assertIn('doc-review-answers/1', str(ctx.exception))

            # 2. Falsy non-dict values in server-map branch must be refused
            for idx, bad_val in enumerate(([], '', 0, False, {})):
                bad_srv_p = base / f'bad_srv_{idx}.json'
                _write_json(bad_srv_p, {page_id: bad_val})
                with self.assertRaises(SystemExit):
                    gold.summary(out_dir, bad_srv_p)

            # 3. Missing page_id or None in server-map branch returns 0 answered cleanly
            for idx, ok_obj in enumerate(({}, {page_id: None})):
                ok_srv_p = base / f'ok_srv_{idx}.json'
                _write_json(ok_srv_p, ok_obj)
                got = gold.summary(out_dir, ok_srv_p)
                self.assertEqual(got['total_answered'], 0)

    def test_read_and_blend_refuse_missing_table_with_system_exit(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme, _, cfg, out_dir, root_dir, plan, _ = self._setup_run(base, n_docs=1, sents_per_doc=2)
            report_p = base / 'report.json'
            _write_json(report_p, _invented_report(scheme))
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(cfg['page_id'], plan['page_sha256'], {}))
            missing_table = base / 'does_not_exist_table.jsonl'

            with self.assertRaises(SystemExit) as ctx:
                gold.read(out_dir, missing_table, report_p, ans_p)
            self.assertIn('table.jsonl is missing', str(ctx.exception))

            with self.assertRaises(SystemExit) as ctx:
                gold.blend(out_dir, missing_table, report_p, ans_p, base / 'blended.jsonl')
            self.assertIn('table.jsonl is missing', str(ctx.exception))

    def test_read_per_category_bootstrap_uses_full_ab_paired_doc_universe(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme, sections, cfg, out_dir, root_dir, plan, key = self._setup_run(
                base,
                cfg_overrides={'tasks': ['role'], 'min_answered': 4, 'bootstrap_draws': 300, 'bootstrap_seed': 59001},
                n_docs=6,
                sents_per_doc=2,
            )
            # Category 'evidence' appears ONLY in d0 (agrees) and d1 (disagrees); d2..d5 are all 'claim'.
            table_p = base / 'table.jsonl'
            report_p = base / 'report.json'
            _write_json(report_p, _invented_report(scheme))

            def role_fn(d, j):
                if d in (0, 1):
                    return ('evidence', 'evidence')
                return ('claim', 'claim')

            _write_jsonl(table_p, _invented_table(sections, role_fn=role_fn, mark_fn=lambda m, d, j: ('yes', 'yes')))
            choices = {}
            for ann_id, info in key['items'].items():
                d_idx = int(info['doc'][1:])
                if d_idx == 0:
                    choices[ann_id] = 'evidence'
                elif d_idx == 1:
                    choices[ann_id] = 'none of these'
                else:
                    choices[ann_id] = 'claim'
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(cfg['page_id'], plan['page_sha256'], choices))

            res = gold.read(out_dir, table_p, report_p, ans_p)
            # Verify _doc_bootstrap_weights accepts all_docs and produces zero-weight draws for sparse category
            all_docs = [f'd{d}' for d in range(6) for _ in range(2)]
            weights = gold._doc_bootstrap_weights(['d0', 'd0', 'd1', 'd1'], draws=300, seed=59001 + 20 + 1, all_docs=all_docs)
            self.assertTrue(any(float(w.sum()) == 0.0 for w in weights))
            expected = gold._paired_metrics(
                ['evidence', 'evidence', 'other', 'other'],
                ['evidence', 'evidence', 'evidence', 'evidence'],
                ['d0', 'd0', 'd1', 'd1'],
                draws=300,
                seed=59001 + 20 + 1,
                person_certainty=cfg['person_certainty'],
                all_docs=all_docs,
            )
            self.assertEqual(
                res['tasks']['role']['per_category']['evidence']['agreement_on_ab_ci'],
                expected['raw_agreement_ci'],
            )


class GoldBlendTests(_GoldTemplateTestCase):
    def test_blend_math_counts_false_top_up_dedup_and_unsure_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme = _invented_scheme()
            all_sections = _invented_sections(n_docs=4, sents_per_doc=4)
            # Gold slice is only d0 (4 sentences); d1..d3 are non-gold
            gold_sections = all_sections[:1]
            cfg = _invented_config(soft_vote_weight=0.6)

            scheme_p = base / 'scheme.json'
            gold_sec_p = base / 'gold_sections.jsonl'
            cfg_p = base / 'config.json'
            out_dir = base / 'out'
            root_dir = base / 'root'
            _write_json(scheme_p, scheme)
            _write_jsonl(gold_sec_p, gold_sections)
            _write_json(cfg_p, cfg)
            gold.build(scheme_p, gold_sec_p, cfg_p, out_dir, root_dir)
            plan = json.loads((out_dir / 'gold_plan.json').read_text(encoding='utf-8'))
            key = json.loads((out_dir / 'gold_key.json').read_text(encoding='utf-8'))

            # Construct table for all 4 docs, testing all reader coverage cases on d0:
            # j=0: both readers answered (role: A=claim, B=evidence; mark: A=yes, B=no)
            # j=1: one reader answered (role: A=claim, B=None; mark: A=yes, B=None)
            # j=2: neither reader answered (role: A=None, B=None; mark: A=None, B=None)
            # j=3: both readers answered, person answers Unsure on hedged, existing top_up=['role']
            def role_fn(d, j):
                if d == 0 and j == 0:
                    return ('claim', 'evidence')
                if d == 0 and j == 1:
                    return ('claim', None)
                if d == 0 and j == 2:
                    return (None, None)
                return ('claim', 'claim')

            def mark_fn(m, d, j):
                if d == 0 and j == 0:
                    return ('yes', 'no')
                if d == 0 and j == 1:
                    return ('yes', None)
                if d == 0 and j == 2:
                    return (None, None)
                return ('yes', 'yes')

            rows = _invented_table(all_sections, role_fn=role_fn, mark_fn=mark_fn)
            rows[3]['top_up'] = ['role']  # pre-existing entry to verify no duplicates
            table_p = base / 'table.jsonl'
            report_p = base / 'report.json'
            _write_json(report_p, _invented_report(scheme))
            _write_jsonl(table_p, rows)

            choices = {}
            for ann_id, info in key['items'].items():
                j = info['sentence']
                if info['task'] == 'role':
                    choices[ann_id] = 'claim' if j in (0, 3) else ('evidence' if j == 1 else 'none of these')
                else:
                    choices[ann_id] = 'Yes' if j in (0, 2) else ('No' if j == 1 else 'Unsure')
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(cfg['page_id'], plan['page_sha256'], choices))

            # Refuses writing --out-table inside tracked repo
            with self.assertRaises(SystemExit):
                gold.blend(out_dir, table_p, report_p, ans_p, gold.REPO / 'experiments' / '_bad_blended.jsonl')

            blended_p = base / 'blended_table.jsonl'
            manifest = gold.blend(out_dir, table_p, report_p, ans_p, blended_p)
            self.assertTrue((out_dir / 'blend_manifest.json').is_file())
            self.assertEqual(manifest['counts']['gold_rows'], 4)
            self.assertEqual(manifest['counts']['blended_by_task']['role'], 4)
            self.assertEqual(manifest['counts']['blended_by_task']['hedged'], 3)
            self.assertEqual(manifest['counts']['skipped_unsure_by_task']['hedged'], 1)

            out_rows = [json.loads(line) for line in blended_p.read_text(encoding='utf-8').splitlines() if line.strip()]
            self.assertEqual(len(out_rows), len(rows))

            # Every gold row has counts == False
            for r in out_rows[:4]:
                self.assertFalse(r['counts'])

            # j=0: role both readers (0.5/0.5, weight 2.0) + person claim (0.6) -> claim 1.6/2.6, evidence 1.0/2.6
            r0 = out_rows[0]
            self.assertAlmostEqual(r0['role']['soft']['claim'], 1.6 / 2.6, places=6)
            self.assertAlmostEqual(r0['role']['soft']['evidence'], 1.0 / 2.6, places=6)
            self.assertAlmostEqual(sum(r0['role']['soft'].values()), 1.0, places=6)
            self.assertAlmostEqual(r0['marks']['hedged']['soft'], 1.6 / 2.6, places=6)
            self.assertEqual(r0['top_up'], ['role', 'hedged'])

            # j=1: role one reader A=claim (1.0) + person evidence (0.6) -> claim 1.0/1.6, evidence 0.6/1.6
            r1 = out_rows[1]
            self.assertAlmostEqual(r1['role']['soft']['claim'], 1.0 / 1.6, places=6)
            self.assertAlmostEqual(r1['role']['soft']['evidence'], 0.6 / 1.6, places=6)
            # mark one reader A=yes (1.0) + person No (0.0 at 0.6) -> 1.0 / 1.6
            self.assertAlmostEqual(r1['marks']['hedged']['soft'], 1.0 / 1.6, places=6)
            self.assertEqual(r1['top_up'], ['role', 'hedged'])

            # j=2: neither reader answered -> pure person vote
            r2 = out_rows[2]
            self.assertEqual(r2['role']['soft'], {'other': 1.0})
            self.assertAlmostEqual(r2['marks']['hedged']['soft'], 1.0, places=6)
            self.assertEqual(r2['top_up'], ['role', 'hedged'])

            # j=3: person answered Unsure on hedged -> hedged skipped, existing 'role' not duplicated
            r3 = out_rows[3]
            self.assertAlmostEqual(r3['marks']['hedged']['soft'], 1.0, places=6)
            self.assertEqual(r3['top_up'], ['role'])

            # Non-gold rows completely unchanged
            for orig, out_r in zip(rows[4:], out_rows[4:], strict=True):
                self.assertEqual(orig, out_r)

    def test_blend_rerun_on_existing_file_inside_gitignored_dir_of_git_repo(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'fake_repo'
            repo.mkdir()
            subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
            (repo / '.gitignore').write_text('output/\n', encoding='utf-8')
            work = repo / 'output' / 'mv59'
            work.mkdir(parents=True)

            scheme = _invented_scheme()
            sections = _invented_sections(n_docs=2, sents_per_doc=2)
            cfg = _invented_config(tasks=['role'])
            scheme_p = work / 'scheme.json'
            sec_p = work / 'sections.jsonl'
            cfg_p = work / 'config.json'
            out_dir = work / 'out'
            root_dir = work / 'root'
            _write_json(scheme_p, scheme)
            _write_jsonl(sec_p, sections)
            _write_json(cfg_p, cfg)
            gold.build(scheme_p, sec_p, cfg_p, out_dir, root_dir)

            plan = json.loads((out_dir / 'gold_plan.json').read_text(encoding='utf-8'))
            key = json.loads((out_dir / 'gold_key.json').read_text(encoding='utf-8'))
            table_p = work / 'table.jsonl'
            report_p = work / 'report.json'
            _write_json(report_p, _invented_report(scheme))
            _write_jsonl(table_p, _invented_table(
                sections,
                role_fn=lambda d, j: ('claim', 'claim'),
                mark_fn=lambda m, d, j: ('yes', 'yes'),
            ))
            ans_p = root_dir / 'answers.json'
            _write_json(ans_p, _make_server_answers(
                cfg['page_id'], plan['page_sha256'], {aid: 'claim' for aid in key['items']}
            ))

            blended_p = work / 'blended_table.jsonl'
            m1 = gold.blend(out_dir, table_p, report_p, ans_p, blended_p)
            # Second run overwrites existing file inside gitignored output/
            m2 = gold.blend(out_dir, table_p, report_p, ans_p, blended_p)
            self.assertEqual(m1['counts'], m2['counts'])
            self.assertTrue(blended_p.is_file())


class EndToEndMV57ToMV59ToMV58Tests(_GoldTemplateTestCase):
    def test_mv57_to_mv59_to_mv58_blended_gold_trains_without_entering_eval_mask(self):
        """Full MV-57 -> MV-59 (build/summary/read/blend) -> MV-58 (plan/fit/predict/read) with top_up_in_train=True."""
        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get('Content-Length', 0))
                body = json.loads(self.rfile.read(length))
                prompt = body['messages'][-1]['content']
                said = re.findall(r'SENTENCE: (.*)', prompt)
                is_mark = 'Question:' in prompt
                lines = []
                for i, _ in enumerate(said, 1):
                    if is_mark:
                        ans = 'yes' if i % 2 == 1 else 'no'
                    else:
                        ans = 'claim' if i % 2 == 1 else 'evidence'
                    lines.append(f'{i}: {ans}')
                resp = {
                    'model': body.get('model', 'fake'),
                    'choices': [{'finish_reason': 'stop', 'message': {'content': '\n'.join(lines)}}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 10},
                }
                raw = json.dumps(resp).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scheme = _invented_scheme()
            # Keep only one mark ('hedged') for crisp verification
            scheme['marks'] = scheme['marks'][:1]
            # 6 docs so even after d0 (fold 0 or 1) has counts=False, both folds retain main counting docs!
            sections = _invented_sections(n_docs=6, sents_per_doc=4)

            server = socketserver.TCPServer(('127.0.0.1', 0), _Handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                cl_cfg = {
                    'readers': [
                        {
                            'provider': 'loopback', 'base_url': f'http://127.0.0.1:{port}/v1',
                            'model': 'reader-a', 'timeout': 10, 'max_tokens': 128,
                            'roles_a_request': 4, 'marks_a_request': 4, 'tokens_per_byte': 0.5,
                            'price': None, 'cap_usd': None,
                        },
                        {
                            'provider': 'loopback', 'base_url': f'http://127.0.0.1:{port}/v1',
                            'model': 'reader-b', 'timeout': 10, 'max_tokens': 128,
                            'roles_a_request': 4, 'marks_a_request': 4, 'tokens_per_byte': 0.5,
                            'price': None, 'cap_usd': None,
                        },
                    ],
                    'gates': {
                        'kappa': {'least': 0.5},
                        'soft': {'most_without': 0.2},
                        'relabel': {'share': 0.25, 'least': 0.5, 'seed': 1},
                        'examples': {'least': 2, 'documents': 2, 'areas': 2, 'seed': 2},
                        'folds': {'number': 2, 'seed': 3},
                        'audit': {'number': 2, 'seed': 4},
                    },
                }
                scheme_p = root / 'scheme.json'
                sec_p = root / 'sections.jsonl'
                cl_cfg_p = root / 'cl_config.json'
                cl_out = root / 'cl_out'
                _write_json(scheme_p, scheme)
                _write_jsonl(sec_p, sections)
                _write_json(cl_cfg_p, cl_cfg)

                # Step 1: MV-57 closed_labelling
                cl.plan({'scheme': scheme_p, 'config': cl_cfg_p, 'sections': sec_p}, cl_out)
                cl.label(cl_out, 'A')
                cl.label(cl_out, 'B')
                cl.report(cl_out)
            finally:
                server.shutdown()
                server.server_close()

            # Step 2: MV-59 closed_labelling_gold on doc d0 (4 sentences)
            gold_sec_p = root / 'gold_sections.jsonl'
            _write_jsonl(gold_sec_p, sections[:1])
            gold_cfg = _invented_config(tasks=['role', 'hedged'], min_answered=4)
            gold_cfg_p = root / 'gold_config.json'
            _write_json(gold_cfg_p, gold_cfg)
            gold_out = root / 'gold_out'
            review_root = root / 'review_root'

            gold.build(scheme_p, gold_sec_p, gold_cfg_p, gold_out, review_root)
            gplan = json.loads((gold_out / 'gold_plan.json').read_text(encoding='utf-8'))
            gkey = json.loads((gold_out / 'gold_key.json').read_text(encoding='utf-8'))

            # Person answers all 4 sentences for role and 3 of 4 for hedged (sentence 3 is Unsure)
            choices = {}
            for ann_id, info in gkey['items'].items():
                if info['task'] == 'role':
                    choices[ann_id] = 'claim' if info['sentence'] % 2 == 0 else 'evidence'
                else:
                    choices[ann_id] = 'Unsure' if info['sentence'] == 3 else ('Yes' if info['sentence'] % 2 == 0 else 'No')
            ans_p = review_root / 'answers.json'
            _write_json(ans_p, _make_server_answers(gold_cfg['page_id'], gplan['page_sha256'], choices))

            gsum = gold.summary(gold_out, ans_p)
            self.assertEqual(gsum['tasks']['role']['answered'], 4)
            self.assertEqual(gsum['tasks']['hedged']['unsure'], 1)

            gread = gold.read(gold_out, cl_out / 'table.jsonl', cl_out / 'report.json', ans_p)
            self.assertIn("within the person's noise", gread['tasks']['role']['readers']['A_and_B_agreed']['reading'])
            self.assertEqual(gread['tasks']['hedged']['reading'], 'not enough marks')  # 3 valid < min_answered 4

            blended_table_p = root / 'blended_table.jsonl'
            gold.blend(gold_out, cl_out / 'table.jsonl', cl_out / 'report.json', ans_p, blended_table_p)

            # Step 3: MV-58 move_tagger_multi consuming blended_table.jsonl with top_up_in_train=True
            mtm_cfg = _mtm_invented_config(
                active=['role', 'hedged'],
                skip_marks=[],
                arms=['shared', 'only:role', 'only:hedged'],
                top_up_in_train=True,
                seeds=[101, 102],
                replacement_seeds=[201],
            )
            mtm_cfg_p = root / 'mtm_config.json'
            _write_json(mtm_cfg_p, mtm_cfg)
            mtm_out = root / 'mtm_out'

            files = {
                'table': blended_table_p,
                'sections': sec_p,
                'report': cl_out / 'report.json',
                'config': mtm_cfg_p,
            }
            mtm.plan(files, mtm_out)
            plan = mtm.build_plan(files)

            # Verify d0's 4 blended gold sentences:
            # 1) Strictly out of eval_mask!
            # 2) In targets['shared'] for their blended heads ('role' on all 4, 'hedged' on 0..2, NOT 'hedged' on 3)!
            d0_units = [u for u in plan.units if u['doc'] == 'd0']
            self.assertEqual(len(d0_units), 1)
            u0 = d0_units[0]
            s_start, s_end = u0['span']
            self.assertEqual(s_end - s_start, 4)
            self.assertFalse(any(plan.eval_mask[s_start:s_end]))

            role_targets = u0['targets']['shared']['role']
            hedged_targets = u0['targets']['shared']['hedged']
            self.assertTrue(np.all(role_targets.sum(axis=1) > 0.99))
            self.assertTrue(np.all(hedged_targets[:3].sum(axis=1) > 0.99))
            self.assertAlmostEqual(float(hedged_targets[3].sum()), 0.0, places=6)

            # Non-gold docs stay in eval_mask (20 sentences)
            self.assertEqual(sum(plan.eval_mask), 20)

            # Run MV-58 fit / predict / read with FakeEngine
            engine = FakeEngine(plan)
            mtm.fit(mtm_out, engine=engine)
            mtm.predict(mtm_out, engine=engine)
            mtm_res = mtm.read(mtm_out)
            self.assertTrue(mtm_res['complete'])
            self.assertIsNotNone(mtm_res['heads']['role']['arms']['shared']['figure'])
            self.assertIsNotNone(mtm_res['heads']['hedged']['arms']['shared']['figure'])

            # Step 4: Verify top_up_in_train=False keeps gold rows out of BOTH train and eval
            mtm_cfg_no_topup = _mtm_invented_config(
                active=['role', 'hedged'],
                skip_marks=[],
                arms=['shared', 'only:role', 'only:hedged'],
                top_up_in_train=False,
                seeds=[101, 102],
                replacement_seeds=[201],
            )
            mtm_cfg_no_topup_p = root / 'mtm_config_no_topup.json'
            _write_json(mtm_cfg_no_topup_p, mtm_cfg_no_topup)
            files_no_topup = {**files, 'config': mtm_cfg_no_topup_p}
            plan_no_topup = mtm.build_plan(files_no_topup)
            self.assertEqual([u for u in plan_no_topup.units if u['doc'] == 'd0'], [])
            self.assertNotIn('d0', plan_no_topup.doc_of_sent)
            self.assertEqual(sum(plan_no_topup.eval_mask), 20)


class GoldCliAndEdgeCaseTests(_GoldTemplateTestCase):
    def test_cli_build_summary_read_blend_and_cannot_tell(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scheme = _invented_scheme()
            sections = _invented_sections(n_docs=2, sents_per_doc=3)
            cfg = _invented_config(tasks=['role'], min_answered=4)
            scheme_p = base / 'scheme.json'
            sec_p = base / 'sections.jsonl'
            cfg_p = base / 'config.json'
            out_dir = base / 'out'
            root_dir = base / 'root'
            _write_json(scheme_p, scheme)
            _write_jsonl(sec_p, sections)
            _write_json(cfg_p, cfg)

            buf = io.StringIO()
            with mock.patch('sys.stdout', buf):
                rc = gold.main([
                    'build', '--scheme', str(scheme_p), '--sections', str(sec_p),
                    '--config', str(cfg_p), '--out', str(out_dir), '--root', str(root_dir),
                ])
            self.assertEqual(rc, 0)
            b_out = json.loads(buf.getvalue())
            self.assertEqual(b_out['counts']['sentences'], 6)

            plan = json.loads((out_dir / 'gold_plan.json').read_text(encoding='utf-8'))
            key = json.loads((out_dir / 'gold_key.json').read_text(encoding='utf-8'))

            # Direct doc-review-answers/1 export format (not wrapped in {page_id: ...})
            direct_ans = {
                'schema': 'doc-review-answers/1',
                'doc_id': f"{cfg['page_id']}:{plan['page_sha256']}",
                'exported_at': '2026-12-15T04:20:00Z',
                'answers': {
                    aid: {'title': 't', 'kind': 'question', 'status': 'decided', 'choice': 'claim', 'at': '2026-12-15T04:19:00Z'}
                    for aid in key['items']
                },
            }
            ans_p = base / 'exported_answers.json'
            _write_json(ans_p, direct_ans)

            # Summary via CLI
            buf = io.StringIO()
            with mock.patch('sys.stdout', buf):
                rc = gold.main(['summary', '--out', str(out_dir), '--answers', str(ans_p)])
            self.assertEqual(rc, 0)
            s_out = json.loads(buf.getvalue())
            self.assertEqual(s_out['total_answered'], 6)

            # Table where A and B never agree -> A_and_B_agreed has n=0 -> "cannot tell"
            table_p = base / 'table.jsonl'
            report_p = base / 'report.json'
            _write_json(report_p, _invented_report(scheme))
            _write_jsonl(table_p, _invented_table(
                sections,
                role_fn=lambda d, j: ('claim', 'evidence'),
                mark_fn=lambda m, d, j: ('yes', 'no'),
            ))

            buf = io.StringIO()
            with mock.patch('sys.stdout', buf):
                rc = gold.main([
                    'read', '--out', str(out_dir), '--table', str(table_p),
                    '--report', str(report_p), '--answers', str(ans_p),
                ])
            self.assertEqual(rc, 0)
            r_out = json.loads(buf.getvalue())
            self.assertEqual(r_out['tasks']['role']['readers']['A_and_B_agreed']['reading'], 'cannot tell')

            # Blend via CLI
            blended_p = base / 'blended.jsonl'
            buf = io.StringIO()
            with mock.patch('sys.stdout', buf):
                rc = gold.main([
                    'blend', '--out', str(out_dir), '--table', str(table_p),
                    '--report', str(report_p), '--answers', str(ans_p), '--out-table', str(blended_p),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(blended_p.is_file())


if __name__ == '__main__':
    unittest.main()
