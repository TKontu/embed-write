"""Unit tests for MV-131 Part 1 Step 1 (D-173): paragraph-presence blind freeze and scoring.

Synthetic fixtures ONLY. Zero live LLM calls (LLAMASWAP_URL blocked), zero private/test_half
corpus access, zero skips, no shell ``rm -r``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import d173_mv131_paragraph_presence as mod


def _make_sent_row(doc: str, section: int, sent_idx: int, source: str,
                   role_a: str, role_b: str,
                   marks_a: dict[str, str] | None = None,
                   marks_b: dict[str, str] | None = None) -> dict:
    marks = {}
    for m in mod.MARK_LABELS:
        a = (marks_a or {}).get(m, 'no')
        b = (marks_b or {}).get(m, 'no')
        marks[m] = {'A': a, 'B': b, 'soft': 1.0 if a == b == 'yes' else 0.0 if a == b == 'no' else 0.5}
    return {
        'doc': doc,
        'section': section,
        'sentence': sent_idx,
        'area': 'synthetic',
        'source': source,
        'use': 'main',
        'counts': False,
        'top_up': [],
        'fold': None,
        'training': 'never',
        'role': {'A': role_a, 'B': role_b, 'soft': {role_a: 1.0} if role_a == role_b else {role_a: 0.5, role_b: 0.5}},
        'marks': marks,
    }


def _make_synthetic_store(tmp: Path, *, n_docs: int = 12, paras_per_doc: int = 3,
                          plant_private_doc: str | None = None,
                          include_partial_and_single: bool = True) -> mod.At:
    """Build a synthetic public store + isolated mv40/mv33 freeze stubs with zero real corpus data."""
    output = tmp / 'output'
    moves = output / 'moves'
    (output / 'public-ood-eval').mkdir(parents=True)
    (moves / 'mv134-r313').mkdir(parents=True)
    (moves / 'mv40-r313').mkdir(parents=True)
    (moves / 'mv33-r313').mkdir(parents=True)
    out = moves / 'mv131-r313'

    # Synthetic isolation stubs: 29 test_half docs, 33 discovery docs, 7 mv33 docs
    test_docs = [f'locked-test-{i:02d}' for i in range(29)]
    disc_docs = [f'private-disc-{i:02d}' for i in range(33)]
    mv33_docs = [f'mv33-doc-{i:02d}' for i in range(7)]
    (moves / 'mv40-r313' / 'freeze.json').write_text(json.dumps({
        'discovery': {'order': [{'section': [d, 0]} for d in disc_docs]},
        'test': {'order': [{'section': [d, 0]} for d in test_docs]},
    }), encoding='utf-8')
    (moves / 'mv33-r313' / 'freeze.json').write_text(json.dumps({
        'sections': [{'key': [d, 0]} for d in mv33_docs],
    }), encoding='utf-8')

    sections = []
    table = []
    for d_i in range(n_docs):
        doc_id = plant_private_doc if (plant_private_doc and d_i == 0) else f'syn-pub-{d_i:02d}'
        source = 'arxiv' if d_i < (n_docs * 3) // 4 else 'gutenberg'
        paras = []
        sent_cursor = 0
        for p_i in range(paras_per_doc):
            n_sents = 2 if p_i % 2 == 0 else 4
            frames = [f'Synthetic doc {d_i} para {p_i} sentence {j} states a clear point.' for j in range(n_sents)]
            paras.append({'paragraph': p_i, 'text': ' '.join(frames), 'frame': frames})
            for j in range(n_sents):
                role_a = mod.ROLE_LABELS[(d_i + p_i) % len(mod.ROLE_LABELS)]
                role_b = role_a if j % 2 == 0 else mod.ROLE_LABELS[(d_i + p_i + 1) % len(mod.ROLE_LABELS)]
                m_a = {'hedged': 'yes' if (d_i + p_i) % 3 == 0 else 'no'}
                m_b = {'hedged': 'yes' if (d_i + p_i) % 3 == 0 else 'no'}
                table.append(_make_sent_row(doc_id, 0, sent_cursor + j, source, role_a, role_b, m_a, m_b))
            sent_cursor += n_sents

        if include_partial_and_single and d_i == 0:
            # 1-sentence fully covered paragraph (must be excluded: < 2 sentences)
            paras.append({'paragraph': paras_per_doc, 'text': 'Single sentence paragraph.', 'frame': ['Single sentence paragraph.']})
            table.append(_make_sent_row(doc_id, 0, sent_cursor, source, mod.ROLE_LABELS[0], mod.ROLE_LABELS[0]))
            sent_cursor += 1
            # 3-sentence partially covered paragraph (only 2 of 3 sentences in table -> must be excluded)
            partial_frames = ['Partial one.', 'Partial two.', 'Partial three.']
            paras.append({'paragraph': paras_per_doc + 1, 'text': ' '.join(partial_frames), 'frame': partial_frames})
            table.append(_make_sent_row(doc_id, 0, sent_cursor, source, mod.ROLE_LABELS[0], mod.ROLE_LABELS[0]))
            table.append(_make_sent_row(doc_id, 0, sent_cursor + 1, source, mod.ROLE_LABELS[0], mod.ROLE_LABELS[0]))
            sent_cursor += 3

        sections.append({
            'doc': doc_id,
            'section': 0,
            'heading': f'Section {d_i}',
            'paragraphs': paras,
            'domain': 'syn',
            'super_domain': 'syn',
            'source': source,
        })

    (output / 'public-ood-eval' / 'sections.jsonl').write_text(
        '\n'.join(json.dumps(s) for s in sections) + '\n', encoding='utf-8'
    )
    (moves / 'mv134-r313' / 'table-public.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in table) + '\n', encoding='utf-8'
    )
    return mod.At(output=output, out=out, moves=moves, expected_inputs=None)


def _write_fake_journals(at: mod.At, *, task_answers: dict[str, dict[str, dict[str, dict[str, bool] | None]]],
                         check_answers: dict[str, dict[str, list[dict[str, bool] | None]]],
                         repair_answers: dict[tuple[str, str], dict[str, dict[str, bool] | None]] | None = None,
                         repair_mode: str = 'unanswered') -> None:
    """Write synthetic Step 2 journals directly (zero LLM calls)."""
    run_dir = at.out / 'run'
    run_dir.mkdir(parents=True, exist_ok=True)
    for task in mod.TASKS:
        for reader in mod.MODELS:
            model = mod.MODELS[reader]
            # Check journal
            check_path = run_dir / f'check-{task}-{reader}.jsonl'
            lines = [json.dumps({'type': 'header', 'reader': reader, 'task': task, 'stage': 'check', 'model': model, 'lease_id': 'syn-lease'})]
            for idx, ans in enumerate(check_answers[task][reader]):
                lines.append(json.dumps({
                    'type': 'record', 'job_key': f'check:{idx}', 'stage': 'check', 'idx': idx,
                    'task': task, 'reader': reader, 'model': model,
                    'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
                }))
            check_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

            # Main + repeat journal
            main_path = run_dir / f'main-{task}-{reader}.jsonl'
            lines = [json.dumps({'type': 'header', 'reader': reader, 'task': task, 'stage': 'main', 'model': model, 'lease_id': 'syn-lease'})]
            for job_key, ans in task_answers[task][reader].items():
                stage, idx_s = job_key.split(':')
                lines.append(json.dumps({
                    'type': 'record', 'job_key': job_key, 'stage': stage, 'idx': int(idx_s),
                    'task': task, 'reader': reader, 'model': model,
                    'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
                }))
            main_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

            # Optional repair journal
            if repair_answers and (reader, task) in repair_answers:
                rep_path = run_dir / f'repair-{task}-{reader}.jsonl'
                lines = [json.dumps({'type': 'header', 'reader': reader, 'task': task, 'stage': 'repair',
                                     'repair_mode': repair_mode, 'model': model, 'lease_id': 'syn-lease'})]
                for job_key, ans in repair_answers[(reader, task)].items():
                    stage, idx_s = job_key.split(':')
                    lines.append(json.dumps({
                        'type': 'record', 'job_key': job_key, 'stage': stage, 'idx': int(idx_s),
                        'task': task, 'reader': reader, 'model': model,
                        'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
                    }))
                lines.append(json.dumps({'type': 'footer', 'repair_complete': True, 'repair_mode': repair_mode, 'model': model}))
                rep_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


class TestD173ParagraphPresence(unittest.TestCase):
    def setUp(self) -> None:
        self._old_url = os.environ.get('LLAMASWAP_URL')
        self._old_key = os.environ.get('LLAMASWAP_API_KEY')
        os.environ['LLAMASWAP_URL'] = 'http://127.0.0.1:9'
        os.environ['LLAMASWAP_API_KEY'] = 'none'

    def tearDown(self) -> None:
        if self._old_url is None:
            os.environ.pop('LLAMASWAP_URL', None)
        else:
            os.environ['LLAMASWAP_URL'] = self._old_url
        if self._old_key is None:
            os.environ.pop('LLAMASWAP_API_KEY', None)
        else:
            os.environ['LLAMASWAP_API_KEY'] = self._old_key

    def test_labels_and_card_pinning_exact(self) -> None:
        self.assertEqual(len(mod.ROLE_LABELS), 8)
        self.assertEqual(len(mod.MARK_LABELS), 8)
        self.assertEqual(len(mod.ALL_LABELS), 16)
        self.assertNotIn('other', mod.ROLE_LABELS)
        self.assertIn('states_own_conclusion', mod.MARK_LABELS)
        self.assertEqual(
            mod.MODELS,
            {who: f'{d135.CARD[who]}.{name}' for who, name in d132.READERS.items()},
        )
        # Wrong model or unpinned model refused
        for bad_model in ('gemma-26b', 'c0.gemma-26b', 'c2.qwen3.8-27b-hq', 'c0.qwen3-32b', ''):
            with self.assertRaises(SystemExit):
                mod.check_model('gemma', bad_model)
        with self.assertRaises(SystemExit):
            mod.check_model('qwen', 'qwen3.8-27b-hq')
        # Exact pinned models accepted
        mod.check_model('gemma', mod.MODELS['gemma'])
        mod.check_model('qwen', mod.MODELS['qwen'])

    def test_paragraph_selection_excludes_single_and_partial(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=6, paras_per_doc=3, include_partial_and_single=True)
            paras, table_by_key = mod.select_paragraphs(at)
            # 6 docs * 3 valid multi-sentence paragraphs = 18; single-sentence and partial excluded
            self.assertEqual(len(paras), 18)
            self.assertTrue(all(len(p['sentences']) >= 2 for p in paras))
            self.assertEqual(len(table_by_key), sum(len(p['sentences']) for p in paras) + 3)

    def test_privacy_guard_refuses_planted_discovery_and_test_half(self) -> None:
        for planted in ('private-disc-00', 'locked-test-00', 'mv33-doc-00'):
            with tempfile.TemporaryDirectory() as td:
                at = _make_synthetic_store(Path(td), n_docs=4, paras_per_doc=2, plant_private_doc=planted)
                with self.assertRaises(SystemExit) as ctx:
                    mod.freeze(at)
                self.assertIn('refused', str(ctx.exception).lower())

    def test_prompt_and_parser_strictness(self) -> None:
        # Private source refused in build_prompt
        with self.assertRaises(SystemExit):
            mod.build_prompt('roles', 'Intro', ['One.', 'Two.'], source='private')

        p_roles = mod.build_prompt('roles', 'Methods', ['First sentence.', 'Second sentence.'], source='arxiv')
        self.assertIn('1. First sentence.', p_roles)
        self.assertIn('2. Second sentence.', p_roles)
        for label in mod.ROLE_LABELS:
            self.assertIn(label, p_roles)

        # Valid JSON accepted
        valid_obj = {k: (i % 2 == 0) for i, k in enumerate(mod.ROLE_LABELS)}
        self.assertEqual(mod.parse_reply(json.dumps(valid_obj), 'roles'), valid_obj)
        self.assertEqual(mod.parse_reply(f'```json\n{json.dumps(valid_obj)}\n```', 'roles'), valid_obj)

        # Missing key, extra key, int instead of bool, string instead of bool, malformed JSON all rejected
        missing = dict(valid_obj)
        del missing[mod.ROLE_LABELS[0]]
        self.assertIsNone(mod.parse_reply(json.dumps(missing), 'roles'))
        extra = dict(valid_obj, extra_key=True)
        self.assertIsNone(mod.parse_reply(json.dumps(extra), 'roles'))
        int_val = dict(valid_obj, **{mod.ROLE_LABELS[0]: 1})
        self.assertIsNone(mod.parse_reply(json.dumps(int_val), 'roles'))
        str_val = dict(valid_obj, **{mod.ROLE_LABELS[0]: 'true'})
        self.assertIsNone(mod.parse_reply(json.dumps(str_val), 'roles'))
        self.assertIsNone(mod.parse_reply('not json at all', 'roles'))

    def test_synthetic_check_suite_coverage(self) -> None:
        for task in mod.TASKS:
            cases = mod.CHECK_CASES[task]
            self.assertGreaterEqual(len(cases), 16)
            for c in cases:
                self.assertGreaterEqual(len(c['sentences']), 2)
                self.assertEqual(set(c['expected'].keys()), set(mod.TASK_LABELS[task]))
                self.assertTrue(all(type(v) is bool for v in c['expected'].values()))
            # Every label appears as both True and False across the suite
            for label in mod.TASK_LABELS[task]:
                vals = {c['expected'][label] for c in cases}
                self.assertEqual(vals, {True, False}, f'{task}:{label} missing positive or negative check case')

    def test_freeze_and_verify_freeze_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=10, paras_per_doc=3)
            res = mod.freeze(at)
            self.assertTrue((at.out / 'freeze.json').is_file())
            self.assertEqual(res['files'], ['freeze.json'])

            ver = mod.verify_freeze(at)
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])

            # Extra stray file before Step 2 refused
            stray = at.out / 'stray.txt'
            stray.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at, allow_step2=False)
            # Allowed only for known Step 2 artifacts when allow_step2=True; stray still refused or checked
            stray.unlink()
            self.assertTrue(mod.verify_freeze(at)['ok'])

            # Tampering with freeze.json input hash or paragraph plan refused
            frozen = json.loads((at.out / 'freeze.json').read_text(encoding='utf-8'))
            frozen['inputs_sha256']['sections.jsonl'] = '0' * 64
            (at.out / 'freeze.json').write_text(json.dumps(frozen), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at)

    def test_admission_boundary_conditions_exact(self) -> None:
        # All four conditions pass
        ok = mod.evaluate_label_admission(
            task_valid=True, kappa_para=0.60, ci_low=0.50, kappa_sent=0.59, mean_yes_rate=0.05
        )
        self.assertTrue(ok['passes'])
        self.assertEqual(ok['failed_reasons'], [])

        ok_high = mod.evaluate_label_admission(
            task_valid=True, kappa_para=0.80, ci_low=0.70, kappa_sent=0.60, mean_yes_rate=0.85
        )
        self.assertTrue(ok_high['passes'])

        # Boundary failures:
        # 1. task invalid
        r = mod.evaluate_label_admission(task_valid=False, kappa_para=0.80, ci_low=0.70, kappa_sent=0.50, mean_yes_rate=0.30)
        self.assertFalse(r['passes'])
        self.assertIn('task_invalid', r['failed_reasons'])
        # 2. kappa_para < 0.60
        r = mod.evaluate_label_admission(task_valid=True, kappa_para=0.5999, ci_low=0.50, kappa_sent=0.40, mean_yes_rate=0.30)
        self.assertFalse(r['passes'])
        self.assertIn('kappa_para_below_0.60', r['failed_reasons'])
        # 3. ci_low < 0.50
        r = mod.evaluate_label_admission(task_valid=True, kappa_para=0.65, ci_low=0.4999, kappa_sent=0.40, mean_yes_rate=0.30)
        self.assertFalse(r['passes'])
        self.assertIn('ci_low_below_0.50', r['failed_reasons'])
        # 4. kappa_para == kappa_sent (must be STRICTLY greater)
        r = mod.evaluate_label_admission(task_valid=True, kappa_para=0.70, ci_low=0.60, kappa_sent=0.70, mean_yes_rate=0.30)
        self.assertFalse(r['passes'])
        self.assertIn('kappa_para_not_above_kappa_sent', r['failed_reasons'])
        # 5. mean_yes_rate < 0.05 or > 0.85
        r = mod.evaluate_label_admission(task_valid=True, kappa_para=0.75, ci_low=0.65, kappa_sent=0.50, mean_yes_rate=0.0499)
        self.assertFalse(r['passes'])
        self.assertIn('mean_yes_rate_out_of_range', r['failed_reasons'])
        r = mod.evaluate_label_admission(task_valid=True, kappa_para=0.75, ci_low=0.65, kappa_sent=0.50, mean_yes_rate=0.8501)
        self.assertFalse(r['passes'])
        self.assertIn('mean_yes_rate_out_of_range', r['failed_reasons'])

    def test_validity_gates_d140_d143_and_one_repair_limit(self) -> None:
        # D-143: repeat answered twice < 95 % fails validity even if repeat match on answered ones is 100 %
        v = mod.compute_reader_validity(
            n_main=100, main_answered=100,
            n_repeat=20, repeat_answered_twice=18,  # 90 % < 95 %
            repeat_label_matches=18 * 8, repeat_label_total=18 * 8,
            check_correct=16 * 8, check_total=16 * 8,
        )
        self.assertFalse(v['valid'])
        self.assertIn('repeat_answered_twice_below_0.95', v['failed_bars'])
        self.assertIsNone(v['repeat_match_rate'])

        # D-140: repeat match < 90 % fails validity
        v2 = mod.compute_reader_validity(
            n_main=100, main_answered=98,
            n_repeat=20, repeat_answered_twice=20,
            repeat_label_matches=140, repeat_label_total=160,  # 0.875 < 0.90
            check_correct=16 * 8, check_total=16 * 8,
        )
        self.assertFalse(v2['valid'])
        self.assertIn('repeat_match_below_0.90', v2['failed_bars'])

        # Check accuracy < 85 % fails validity
        v3 = mod.compute_reader_validity(
            n_main=100, main_answered=100,
            n_repeat=20, repeat_answered_twice=20,
            repeat_label_matches=160, repeat_label_total=160,
            check_correct=100, check_total=128,  # 0.78125 < 0.85
        )
        self.assertFalse(v3['valid'])
        self.assertIn('check_accuracy_below_0.85', v3['failed_bars'])

    def test_exhaustive_outcomes_candidates_no_advance_not_measured_and_repair_limit(self) -> None:
        # 1. candidates_for_part2
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=20, paras_per_doc=3)
            frozen = mod.freeze(at)
            n_main = frozen['population']['paragraphs']
            repeat_ids = frozen['repeat_indices']
            # Construct answers where role 0 has perfect agreement (kappa_para=1.0 > kappa_sent) and ~0.50 yes rate
            task_answers: dict = {'roles': {'gemma': {}, 'qwen': {}}, 'marks': {'gemma': {}, 'qwen': {}}}
            for idx in range(n_main):
                r_ans = {L: (idx % 2 == 0 if i == 0 else False) for i, L in enumerate(mod.ROLE_LABELS)}
                m_ans = {L: (idx % 3 == 0 if i == 0 else False) for i, L in enumerate(mod.MARK_LABELS)}
                for who in mod.MODELS:
                    task_answers['roles'][who][f'first:{idx}'] = r_ans
                    task_answers['marks'][who][f'first:{idx}'] = m_ans
                    if idx in repeat_ids:
                        task_answers['roles'][who][f'repeat:{idx}'] = r_ans
                        task_answers['marks'][who][f'repeat:{idx}'] = m_ans
            check_answers = {
                task: {who: [c['expected'] for c in mod.CHECK_CASES[task]] for who in mod.MODELS}
                for task in mod.TASKS
            }
            _write_fake_journals(at, task_answers=task_answers, check_answers=check_answers)
            res = mod.score(at, draws=200)
            self.assertEqual(res['outcome'], 'candidates_for_part2')
            self.assertIn(mod.ROLE_LABELS[0], res['passing_labels'])
            # Diagnostics present
            diag = res['labels'][mod.ROLE_LABELS[0]]['diagnostics']
            for k in ('per_reader_yes_rate', 'agreed_yes_rate', 'implied_kappa', 'by_source', 'by_length_stratum', 'mismatch'):
                self.assertIn(k, diag)

        # 2. no_label_advances (both tasks valid, readers disagree / constant answers -> 0 labels pass)
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=20, paras_per_doc=3)
            frozen = mod.freeze(at)
            n_main = frozen['population']['paragraphs']
            repeat_ids = frozen['repeat_indices']
            task_answers = {'roles': {'gemma': {}, 'qwen': {}}, 'marks': {'gemma': {}, 'qwen': {}}}
            for idx in range(n_main):
                # Opposite answers between gemma and qwen -> kappa <= 0
                for task, labels in (('roles', mod.ROLE_LABELS), ('marks', mod.MARK_LABELS)):
                    g_ans = {L: (idx % 2 == 0) for L in labels}
                    q_ans = {L: (idx % 2 == 1) for L in labels}
                    task_answers[task]['gemma'][f'first:{idx}'] = g_ans
                    task_answers[task]['qwen'][f'first:{idx}'] = q_ans
                    if idx in repeat_ids:
                        task_answers[task]['gemma'][f'repeat:{idx}'] = g_ans
                        task_answers[task]['qwen'][f'repeat:{idx}'] = q_ans
            check_answers = {
                task: {who: [c['expected'] for c in mod.CHECK_CASES[task]] for who in mod.MODELS}
                for task in mod.TASKS
            }
            _write_fake_journals(at, task_answers=task_answers, check_answers=check_answers)
            res = mod.score(at, draws=200)
            self.assertEqual(res['outcome'], 'no_label_advances')
            self.assertEqual(res['passing_labels'], [])

        # 3. not_measured (invalid task + one-repair limit enforced)
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=20, paras_per_doc=3)
            frozen = mod.freeze(at)
            n_main = frozen['population']['paragraphs']
            repeat_ids = frozen['repeat_indices']
            task_answers = {'roles': {'gemma': {}, 'qwen': {}}, 'marks': {'gemma': {}, 'qwen': {}}}
            for idx in range(n_main):
                for task, labels in (('roles', mod.ROLE_LABELS), ('marks', mod.MARK_LABELS)):
                    ans = {L: False for L in labels}
                    # Make gemma fail main_answered (< 95 %) on both tasks
                    task_answers[task]['gemma'][f'first:{idx}'] = None if idx < 10 else ans
                    task_answers[task]['qwen'][f'first:{idx}'] = ans
                    if idx in repeat_ids:
                        task_answers[task]['gemma'][f'repeat:{idx}'] = ans
                        task_answers[task]['qwen'][f'repeat:{idx}'] = ans
            check_answers = {
                task: {who: [c['expected'] for c in mod.CHECK_CASES[task]] for who in mod.MODELS}
                for task in mod.TASKS
            }
            # Simulate one completed repair that still leaves unanswered items -> not_measured
            repair_answers = {
                ('gemma', 'roles'): {f'first:{i}': None for i in range(10)},
                ('gemma', 'marks'): {f'first:{i}': None for i in range(10)},
            }
            _write_fake_journals(at, task_answers=task_answers, check_answers=check_answers, repair_answers=repair_answers)
            res = mod.score(at, draws=200)
            self.assertEqual(res['outcome'], 'not_measured')
            # Second repair must be refused
            with self.assertRaises(SystemExit) as ctx:
                mod.repair(at, 'gemma', 'roles', mod.MODELS['gemma'])
            self.assertIn('one repair', str(ctx.exception).lower())

    def test_cli_model_refusal_and_score_missing_journals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=4, paras_per_doc=2)
            mod.freeze(at)
            # CLI refuses wrong --model for check, read, repair without touching network
            for cmd in ('check', 'read', 'repair'):
                with self.assertRaises(SystemExit) as ctx:
                    mod.main([
                        cmd,
                        '--output', str(at.output),
                        '--out', str(at.out),
                        '--moves', str(at.moves),
                        '--reader', 'gemma',
                        '--task', 'roles',
                        '--model', 'gemma-26b',
                    ])
                self.assertIn('refused', str(ctx.exception).lower())
            # score refuses when Step 2 journals are missing
            with self.assertRaises(SystemExit) as ctx:
                mod.score(at, draws=50)
            self.assertIn('missing required step 2 journal', str(ctx.exception).lower())

    def test_string_section_ids_supported(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=4, paras_per_doc=2, include_partial_and_single=False)
            # Rewrite section IDs as strings like 'sec-1'
            sec_path = at.output / mod.SECTIONS_REL
            tab_path = at.output / mod.TABLE_PUBLIC_REL
            secs = [json.loads(l) for l in sec_path.read_text(encoding='utf-8').splitlines() if l.strip()]
            tabs = [json.loads(l) for l in tab_path.read_text(encoding='utf-8').splitlines() if l.strip()]
            for s in secs:
                s['section'] = 'sec-1'
            for r in tabs:
                r['section'] = 'sec-1'
            sec_path.write_text('\n'.join(json.dumps(s) for s in secs) + '\n', encoding='utf-8')
            tab_path.write_text('\n'.join(json.dumps(r) for r in tabs) + '\n', encoding='utf-8')
            paras, _ = mod.select_paragraphs(at)
            self.assertEqual(len(paras), 8)
            self.assertTrue(all(p['section'] == 'sec-1' for p in paras))


if __name__ == '__main__':
    unittest.main()
