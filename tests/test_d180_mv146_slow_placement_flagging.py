"""Unit tests for MV-146 (D-180): Stage-1 slow-layer local-LLM cross-paragraph misplacement flagging.

Strictly synthetic fixtures only: zero real corpus/private reads, blocked LLAMASWAP_URL,
and mock local-LLM clients for read-qwen / read-gemma.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from experiments import d180_mv146_slow_placement_flagging as mod


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def _make_synthetic_store(
    tmp: Path,
    *,
    n_docs: int = 4,
    overlap_kind: str | None = None,
) -> mod.At:
    """Create a minimal synthetic Public OOD-01 + isolation fixture store."""
    sections_rows: list[dict] = []
    table_pub_rows: list[dict] = []
    role_a = 'describe_method_or_procedure'

    for d_idx in range(n_docs):
        doc_id = f'pub_doc_{d_idx:02d}'
        source = 'arxiv' if d_idx % 2 == 0 else 'gutenberg'
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            paras = [
                {
                    'frame': [
                        f'Doc {d_idx} section {s_idx} alpha first sentence.',
                        f'Doc {d_idx} section {s_idx} alpha second sentence.',
                        f'Doc {d_idx} section {s_idx} alpha third sentence.',
                    ]
                },
                {
                    'frame': [
                        f'Doc {d_idx} section {s_idx} beta first sentence.',
                        f'Doc {d_idx} section {s_idx} beta second sentence.',
                        f'Doc {d_idx} section {s_idx} beta third sentence.',
                    ]
                },
                {
                    'frame': [
                        f'Doc {d_idx} section {s_idx} gamma first sentence.',
                        f'Doc {d_idx} section {s_idx} gamma second sentence.',
                    ]
                },
            ]
            sections_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'heading': f'Heading {d_idx}-{s_idx}',
                'source': source,
                'paragraphs': paras,
            })
            cursor = 0
            for p in paras:
                for _ in p['frame']:
                    table_pub_rows.append({
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': cursor,
                        'source': source,
                        'role': {'A': role_a, 'B': role_a},
                    })
                    cursor += 1

    sec_path = tmp / 'public-ood-eval' / 'sections.jsonl'
    tab_pub_path = tmp / 'moves' / 'mv134-r313' / 'table-public.jsonl'
    tab_disc_path = tmp / 'moves' / 'mv134-r313' / 'table-discovery.jsonl'
    mv40_path = tmp / 'moves' / 'mv40-r313' / 'freeze.json'
    mv33_path = tmp / 'moves' / 'mv33-r313' / 'freeze.json'
    mv145_frz_path = tmp / 'moves' / 'mv145-r313' / 'freeze.json'
    mv145_res_path = tmp / 'moves' / 'mv145-r313' / 'results.json'

    _write_jsonl(sec_path, sections_rows)
    _write_jsonl(tab_pub_path, table_pub_rows)

    disc_doc = 'pub_doc_00' if overlap_kind == 'discovery' else 'priv_disc_00'
    test_doc = 'pub_doc_00' if overlap_kind == 'test_half' else 'priv_test_00'
    mv33_doc = 'pub_doc_00' if overlap_kind == 'mv33' else 'priv_mv33_00'

    _write_jsonl(tab_disc_path, [{'doc': disc_doc, 'section': 's0', 'sentence': 0, 'fold': 0}])
    _write_json(mv40_path, {
        'discovery': {'order': [{'section': [disc_doc, 's0']}]},
        'test': {'order': [{'section': [test_doc, 's0']}]},
    })
    _write_json(mv33_path, {
        'sections': [{'key': [mv33_doc, 's0']}],
    })
    _write_json(mv145_frz_path, {'row': 'MV-145', 'gate': 'd179_mv145_operational_placement_flagging'})
    _write_json(mv145_res_path, {
        'row': 'MV-145',
        'splits': {
            'public_ood': {
                'arms': {
                    'fast_oof_logistic': {
                        'pr_auc': {'figure': 0.3825, 'ci_lo': 0.30, 'ci_hi': 0.45},
                        'precision_at_r50': {'figure': 0.3745, 'ci_lo': 0.28, 'ci_hi': 0.46},
                        'recall_at_r50': {'figure': 0.50, 'ci_lo': 0.40, 'ci_hi': 0.60},
                        'ff_per_doc_at_r50': {'figure': 3.675, 'ci_lo': 2.5, 'ci_hi': 4.8},
                    }
                }
            }
        },
    })

    return mod.At(
        out=tmp / 'moves' / 'mv146-r313',
        ood_sections=sec_path,
        table_public=tab_pub_path,
        table_discovery=tab_disc_path,
        mv145_freeze=mv145_frz_path,
        mv145_results=mv145_res_path,
        mv40_freeze=mv40_path,
        mv33_freeze=mv33_path,
        expected_sha256=None,
        n_repeats_per_kind=2,
    )


class _MockClient:
    """Deterministic in-memory mock for LocalClient."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    def chat(self, model: str, prompt: str, *, max_tokens: int, timeout: float) -> dict:
        self.calls.append((model, prompt))
        text = self.responder(model, prompt, len(self.calls))
        return {'text': text, 'seconds': 0.01}


class TestSyntheticCasesAndPrompt(unittest.TestCase):
    def test_synthetic_suite_structure_and_slots(self) -> None:
        cases = mod.SYNTHETIC_CASES
        self.assertEqual(len(cases), 16)
        clean = [c for c in cases if c['kind'] == 'clean']
        pert = [c for c in cases if c['kind'] == 'perturbed']
        self.assertEqual(len(clean), 8)
        self.assertEqual(len(pert), 8)
        buckets = {c['slot_bucket'] for c in pert}
        self.assertEqual(buckets, {'start', 'middle', 'end'})

        for c in cases:
            rendered = mod.render_section_display(c['paragraphs'])
            if c['kind'] == 'clean':
                self.assertIsNone(c['planted_display_sid'])
                self.assertIsNone(c['planted_current_pid'])
                self.assertIsNone(c['true_home_pid'])
            else:
                sid = c['planted_display_sid']
                cur_pid = c['planted_current_pid']
                home_pid = c['true_home_pid']
                self.assertIn(sid, rendered['valid_sids'])
                self.assertIn(cur_pid, rendered['valid_pids'])
                self.assertIn(home_pid, rendered['valid_pids'])
                self.assertEqual(rendered['sid_to_pid'][sid], cur_pid)
                self.assertNotEqual(cur_pid, home_pid)

    def test_prompt_neutrality_and_source_guard(self) -> None:
        rendered = mod.render_section_display([['First sentence.', 'Second sentence.'], ['Third.', 'Fourth.']])
        prompt = mod.build_prompt('Methods', rendered['display_text'], mod.INVENTED_SOURCE)
        self.assertIn('P1', prompt)
        self.assertIn('P2', prompt)
        self.assertIn('S1:', prompt)
        self.assertIn('S4:', prompt)
        self.assertIn('has_misplaced', prompt)
        self.assertNotIn('perturbed', prompt.lower())
        with self.assertRaises(SystemExit):
            mod.build_prompt('Methods', rendered['display_text'], 'private_discovery')


class TestSlotInsertionAndRenumbering(unittest.TestCase):
    def test_deterministic_slot_insertion_and_buckets(self) -> None:
        paras = [
            ['A0', 'A1', 'A2'],
            ['B0', 'B1', 'B2'],
        ]
        for slot, want_bucket in [(0, 'start'), (1, 'middle'), (2, 'middle'), (3, 'end')]:
            pert_paras, meta = mod.apply_relocation(
                paras,
                p_src=0,
                src_local_idx=1,
                p_dest=1,
                insert_slot=slot,
            )
            self.assertEqual(meta['slot_bucket'], want_bucket)
            self.assertEqual(pert_paras[0], ['A0', 'A2'])
            self.assertEqual(pert_paras[1][slot], 'A1')
            self.assertEqual(len(pert_paras[1]), 4)

            rendered = mod.render_section_display(pert_paras)
            # P1 has 2 sentences (S1, S2), P2 starts at S3 -> inserted slot is S(3 + slot)
            self.assertEqual(meta['planted_display_sid'], f'S{3 + slot}')
            self.assertEqual(meta['planted_current_pid'], 'P2')
            self.assertEqual(meta['true_home_pid'], 'P1')
            self.assertEqual(rendered['sid_to_pid'][meta['planted_display_sid']], 'P2')
            self.assertEqual(rendered['sentences_by_sid'][meta['planted_display_sid']], 'A1')


class TestStrictJsonParser(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_sids = {'S1', 'S2', 'S3', 'S4'}
        self.valid_pids = {'P1', 'P2'}
        self.sid_to_pid = {'S1': 'P1', 'S2': 'P1', 'S3': 'P2', 'S4': 'P2'}

    def _parse(self, text: str | None) -> dict | None:
        return mod.parse_reply(
            text,
            valid_sids=self.valid_sids,
            valid_pids=self.valid_pids,
            sid_to_pid=self.sid_to_pid,
        )

    def test_accepts_valid_pure_fenced_and_single_object(self) -> None:
        clean_json = '{"has_misplaced": false, "sentence_id": null, "suggested_paragraph": null, "confidence": "high"}'
        self.assertEqual(
            self._parse(clean_json),
            {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'},
        )
        fenced = f'```json\n{clean_json}\n```'
        self.assertIsNotNone(self._parse(fenced))

        flagged = 'Result:\n{"has_misplaced": true, "sentence_id": "S3", "suggested_paragraph": "P1", "confidence": "medium"}'
        self.assertEqual(
            self._parse(flagged),
            {'has_misplaced': True, 'sentence_id': 'S3', 'suggested_paragraph': 'P1', 'confidence': 'medium'},
        )

    def test_refuses_invalid_schemas_and_semantics(self) -> None:
        bad_cases = [
            None,
            '',
            'not json',
            # extra key
            '{"has_misplaced": false, "sentence_id": null, "suggested_paragraph": null, "confidence": "low", "extra": 1}',
            # missing key
            '{"has_misplaced": false, "sentence_id": null, "suggested_paragraph": null}',
            # suggested_paragraph == current_paragraph
            '{"has_misplaced": true, "sentence_id": "S3", "suggested_paragraph": "P2", "confidence": "high"}',
            # unknown sentence_id
            '{"has_misplaced": true, "sentence_id": "S9", "suggested_paragraph": "P1", "confidence": "high"}',
            # unknown suggested_paragraph
            '{"has_misplaced": true, "sentence_id": "S3", "suggested_paragraph": "P9", "confidence": "high"}',
            # has_misplaced false with non-null IDs
            '{"has_misplaced": false, "sentence_id": "S3", "suggested_paragraph": null, "confidence": "high"}',
            '{"has_misplaced": false, "sentence_id": null, "suggested_paragraph": "P1", "confidence": "high"}',
            # has_misplaced true with null IDs
            '{"has_misplaced": true, "sentence_id": null, "suggested_paragraph": "P1", "confidence": "high"}',
            '{"has_misplaced": true, "sentence_id": "S3", "suggested_paragraph": null, "confidence": "high"}',
            # invalid confidence
            '{"has_misplaced": false, "sentence_id": null, "suggested_paragraph": null, "confidence": "very_high"}',
            # non-bool has_misplaced
            '{"has_misplaced": 0, "sentence_id": null, "suggested_paragraph": null, "confidence": "low"}',
            # ambiguous multiple objects
            '{"has_misplaced": false, "sentence_id": null, "suggested_paragraph": null, "confidence": "low"} {"a": 1}',
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                self.assertIsNone(self._parse(raw))


class TestValidityBarsAndVerdicts(unittest.TestCase):
    def test_all_five_validity_bars_boundaries(self) -> None:
        ok = mod.compute_reader_validity(
            syn_total=16, syn_parsed=15, syn_correct=14,
            main_total=362, main_parsed=344,
            rep_total=30, rep_parsed_both=29, rep_agree=25,
        )
        self.assertTrue(ok['valid'])
        self.assertEqual(ok['failed_bars'], [])

        # 1. synthetic_parsed < 15/16
        b1 = mod.compute_reader_validity(
            syn_total=16, syn_parsed=14, syn_correct=14,
            main_total=362, main_parsed=344,
            rep_total=30, rep_parsed_both=29, rep_agree=25,
        )
        self.assertFalse(b1['valid'])
        self.assertIn('synthetic_parsed_below_15_of_16', b1['failed_bars'])

        # 2. synthetic_accuracy < 0.85 (13/16 = 0.8125)
        b2 = mod.compute_reader_validity(
            syn_total=16, syn_parsed=16, syn_correct=13,
            main_total=362, main_parsed=344,
            rep_total=30, rep_parsed_both=29, rep_agree=25,
        )
        self.assertFalse(b2['valid'])
        self.assertIn('synthetic_accuracy_below_0.85', b2['failed_bars'])

        # 3. main_parsed < 0.95 (343/362 = 0.9475...)
        b3 = mod.compute_reader_validity(
            syn_total=16, syn_parsed=16, syn_correct=15,
            main_total=362, main_parsed=343,
            rep_total=30, rep_parsed_both=29, rep_agree=25,
        )
        self.assertFalse(b3['valid'])
        self.assertIn('main_parsed_below_0.95', b3['failed_bars'])

        # 4. repeat_parsed < 29/30
        b4 = mod.compute_reader_validity(
            syn_total=16, syn_parsed=16, syn_correct=15,
            main_total=362, main_parsed=350,
            rep_total=30, rep_parsed_both=28, rep_agree=28,
        )
        self.assertFalse(b4['valid'])
        self.assertIn('repeat_parsed_below_29_of_30', b4['failed_bars'])

        # 5. repeat_decision_agreement < 0.85 (24/29 = 0.8275...)
        b5 = mod.compute_reader_validity(
            syn_total=16, syn_parsed=16, syn_correct=15,
            main_total=362, main_parsed=350,
            rep_total=30, rep_parsed_both=29, rep_agree=24,
        )
        self.assertFalse(b5['valid'])
        self.assertIn('repeat_agreement_below_0.85', b5['failed_bars'])

    def test_evaluate_verdicts_exhaustive_order_and_boundaries(self) -> None:
        # 1. neither_reader_valid -> not_measured even if metrics look high
        v = mod.evaluate_verdicts(
            qwen_valid=False,
            gemma_valid=False,
            arms={
                'qwen_slow': {'p_op': 0.95, 'r_exact': 0.95, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.8, 'p_op_ci_lo': 0.8},
                'gemma_slow': {'p_op': 0.95, 'r_exact': 0.95, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.8, 'p_op_ci_lo': 0.8},
                'two_reader_consensus': {'p_op': 0.95, 'r_exact': 0.95, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.8, 'p_op_ci_lo': 0.8},
            },
        )
        self.assertEqual(v['reader_validity_verdict'], 'neither_reader_valid')
        self.assertEqual(v['slow_operational_bar_verdict'], 'not_measured')

        # 2. one_reader_valid -> ignores invalid reader and ignores two_reader_consensus
        v_one = mod.evaluate_verdicts(
            qwen_valid=True,
            gemma_valid=False,
            arms={
                'qwen_slow': {'p_op': 0.70, 'r_exact': 0.50, 'ff_clean_per_doc': 1.0, 'r_exact_ci_lo': 0.20, 'p_op_ci_lo': 0.40},
                'gemma_slow': {'p_op': 0.99, 'r_exact': 0.99, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.90, 'p_op_ci_lo': 0.90},
                'two_reader_consensus': {'p_op': 0.99, 'r_exact': 0.99, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.90, 'p_op_ci_lo': 0.90},
            },
        )
        self.assertEqual(v_one['reader_validity_verdict'], 'one_reader_valid')
        self.assertEqual(v_one['slow_operational_bar_verdict'], 'slow_clears_g05_bar')

        # 3. slow_partial_signal: strict > 0.30 and > 0.50
        v_part = mod.evaluate_verdicts(
            qwen_valid=True,
            gemma_valid=True,
            arms={
                'qwen_slow': {'p_op': 0.69, 'r_exact': 0.55, 'ff_clean_per_doc': 0.5, 'r_exact_ci_lo': 0.3001, 'p_op_ci_lo': 0.5001},
                'gemma_slow': {'p_op': 0.20, 'r_exact': 0.10, 'ff_clean_per_doc': 2.0, 'r_exact_ci_lo': 0.05, 'p_op_ci_lo': 0.10},
                'two_reader_consensus': {'p_op': 0.65, 'r_exact': 0.40, 'ff_clean_per_doc': 0.2, 'r_exact_ci_lo': 0.25, 'p_op_ci_lo': 0.45},
            },
        )
        self.assertEqual(v_part['reader_validity_verdict'], 'both_readers_valid')
        self.assertEqual(v_part['slow_operational_bar_verdict'], 'slow_partial_signal')

        # 4. Exact boundary 0.30 / 0.50 -> slow_insufficient_for_g05
        v_insuff = mod.evaluate_verdicts(
            qwen_valid=True,
            gemma_valid=True,
            arms={
                'qwen_slow': {'p_op': 0.69, 'r_exact': 0.55, 'ff_clean_per_doc': 0.5, 'r_exact_ci_lo': 0.30, 'p_op_ci_lo': 0.5001},
                'gemma_slow': {'p_op': 0.69, 'r_exact': 0.55, 'ff_clean_per_doc': 0.5, 'r_exact_ci_lo': 0.3001, 'p_op_ci_lo': 0.50},
                'two_reader_consensus': {'p_op': math.nan, 'r_exact': None, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': None, 'p_op_ci_lo': None},
            },
        )
        self.assertEqual(v_insuff['slow_operational_bar_verdict'], 'slow_insufficient_for_g05')


class TestFreezeIsolationAndStep2Mock(unittest.TestCase):
    def test_freeze_verify_mutation_extra_files_and_overlaps(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            at = _make_synthetic_store(tmp)
            res = mod.freeze(at)
            self.assertTrue(res['ok'])
            self.assertEqual(res['files'], ['freeze.json'])
            self.assertEqual(res['isolation']['test_half_overlap'], 0)
            self.assertEqual(res['isolation']['discovery_overlap'], 0)
            self.assertEqual(res['isolation']['mv33_overlap'], 0)
            self.assertEqual(res['counts']['main_perturbed'], 8)
            self.assertEqual(res['counts']['main_clean'], 8)
            self.assertEqual(res['counts']['repeat_items'], 4)
            self.assertEqual(res['counts']['synthetic_cases'], 16)
            self.assertEqual(res['counts']['total_calls_per_reader'], 36)

            vf = mod.verify_freeze(at)
            self.assertTrue(vf['ok'])
            self.assertEqual(vf['files'], ['freeze.json'])

            # Extra file refused without allow_step2
            extra = at.out / 'qwen_reads.jsonl'
            extra.write_text('', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at, allow_step2=False)
            self.assertTrue(mod.verify_freeze(at, allow_step2=True)['ok'])

            # Unexpected extra file refused even with allow_step2
            bogus = at.out / 'rogue.txt'
            bogus.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at, allow_step2=True)
            bogus.unlink()
            extra.unlink()

            # Mutating pinned input fails verify_freeze
            orig_bytes = at.mv145_freeze.read_bytes()
            at.mv145_freeze.write_text('{"row": "MUTATED"}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at)
            at.mv145_freeze.write_bytes(orig_bytes)
            self.assertTrue(mod.verify_freeze(at)['ok'])

        # Overlap refusals
        for kind in ('test_half', 'discovery', 'mv33'):
            with self.subTest(overlap_kind=kind):
                with tempfile.TemporaryDirectory() as td2:
                    at_bad = _make_synthetic_store(Path(td2), overlap_kind=kind)
                    with self.assertRaises(SystemExit):
                        mod.freeze(at_bad)

    def test_mock_read_qwen_read_gemma_resume_and_score(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            at = _make_synthetic_store(tmp)
            mod.freeze(at)
            frz = json.loads((at.out / 'freeze.json').read_text(encoding='utf-8'))

            # Build lookup from rendered display text to exact answer for mock reader
            items_by_text: dict[str, dict] = {}
            full_secs = mod._load_public_sections(at.ood_sections)
            for c in mod.SYNTHETIC_CASES:
                disp = mod.render_section_display(c['paragraphs'])['display_text']
                items_by_text[disp] = c
            for item in frz['main_items']:
                disp = mod._render_manifest_item(item, full_secs)['display_text']
                items_by_text[disp] = item

            def _perfect_responder(model: str, prompt: str, call_n: int) -> str:
                for disp, meta in items_by_text.items():
                    if disp in prompt:
                        if meta['kind'] == 'clean':
                            return json.dumps({
                                'has_misplaced': False,
                                'sentence_id': None,
                                'suggested_paragraph': None,
                                'confidence': 'high',
                            })
                        return json.dumps({
                            'has_misplaced': True,
                            'sentence_id': meta['planted_display_sid'],
                            'suggested_paragraph': meta['true_home_pid'],
                            'confidence': 'high',
                        })
                raise AssertionError('unmatched prompt')

            def _gemma_mixed_responder(model: str, prompt: str, call_n: int) -> str:
                # Perfect on synthetic & perturbed, flags 1 clean item (FP_clean) to test P_op / FF_clean
                for disp, meta in items_by_text.items():
                    if disp in prompt:
                        if meta['kind'] == 'clean':
                            if meta.get('item_id') == frz['main_items'][0]['item_id'] and frz['main_items'][0]['kind'] == 'clean':
                                return json.dumps({
                                    'has_misplaced': True,
                                    'sentence_id': 'S1',
                                    'suggested_paragraph': 'P2',
                                    'confidence': 'medium',
                                })
                            return json.dumps({
                                'has_misplaced': False,
                                'sentence_id': None,
                                'suggested_paragraph': None,
                                'confidence': 'high',
                            })
                        return json.dumps({
                            'has_misplaced': True,
                            'sentence_id': meta['planted_display_sid'],
                            'suggested_paragraph': meta['true_home_pid'],
                            'confidence': 'high',
                        })
                raise AssertionError('unmatched prompt')

            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease-01'}, clear=False):
                # Wrong model refused
                with self.assertRaises(SystemExit):
                    mod.read_reader(at, 'qwen', model='c2.gemma-26b', client=_MockClient(_perfect_responder), pause=0.0)

                c_qwen = _MockClient(_perfect_responder)
                r1 = mod.read_reader(at, 'qwen', model=mod.MODELS['qwen'], client=c_qwen, pause=0.0)
                self.assertEqual(r1['new'], 36)
                # Resume is idempotent (0 new calls)
                c_qwen_resume = _MockClient(_perfect_responder)
                r2 = mod.read_reader(at, 'qwen', model=mod.MODELS['qwen'], client=c_qwen_resume, pause=0.0)
                self.assertEqual(r2['new'], 0)
                self.assertEqual(len(c_qwen_resume.calls), 0)

                c_gemma = _MockClient(_gemma_mixed_responder)
                mod.read_reader(at, 'gemma', model=mod.MODELS['gemma'], client=c_gemma, pause=0.0)

            scored = mod.score(at, bootstrap_draws=200)
            self.assertEqual(scored['verdicts']['reader_validity_verdict'], 'both_readers_valid')
            self.assertEqual(scored['verdicts']['slow_operational_bar_verdict'], 'slow_clears_g05_bar')
            self.assertAlmostEqual(scored['arms']['qwen_slow']['r_exact']['figure'], 1.0)
            self.assertAlmostEqual(scored['arms']['qwen_slow']['p_op']['figure'], 1.0)
            self.assertAlmostEqual(scored['arms']['qwen_slow']['ff_clean_per_doc']['figure'], 0.0)
            self.assertAlmostEqual(scored['arms']['two_reader_consensus']['r_exact']['figure'], 1.0)
            self.assertAlmostEqual(scored['arms']['two_reader_consensus']['ff_clean_per_doc']['figure'], 0.0)
            self.assertTrue((at.out / 'results.json').is_file())
            self.assertTrue(mod.verify_freeze(at, allow_step2=True)['ok'])

    def test_scoring_arithmetic_consensus_retry_and_bootstrap_determinism(self) -> None:
        # 2 docs, 4 perturbed items (start, middle, end, start) + 4 clean items
        main_items = [
            {'item_id': 'p0', 'kind': 'perturbed', 'doc': 'd0', 'planted_display_sid': 'S1', 'true_home_pid': 'P2', 'slot_bucket': 'start'},
            {'item_id': 'p1', 'kind': 'perturbed', 'doc': 'd0', 'planted_display_sid': 'S2', 'true_home_pid': 'P1', 'slot_bucket': 'middle'},
            {'item_id': 'p2', 'kind': 'perturbed', 'doc': 'd1', 'planted_display_sid': 'S3', 'true_home_pid': 'P1', 'slot_bucket': 'end'},
            {'item_id': 'p3', 'kind': 'perturbed', 'doc': 'd1', 'planted_display_sid': 'S4', 'true_home_pid': 'P2', 'slot_bucket': 'start'},
            {'item_id': 'c0', 'kind': 'clean', 'doc': 'd0', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
            {'item_id': 'c1', 'kind': 'clean', 'doc': 'd0', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
            {'item_id': 'c2', 'kind': 'clean', 'doc': 'd1', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
            {'item_id': 'c3', 'kind': 'clean', 'doc': 'd1', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
        ]
        # qwen: p0 TP+home (high), p1 wrong_sent (medium), p2 TP wrong_home (low), p3 FN; c0 FP_clean (high)
        q_recs = {
            'p0': {'parsed': {'has_misplaced': True, 'sentence_id': 'S1', 'suggested_paragraph': 'P2', 'confidence': 'high'}},
            'p1': {'parsed': {'has_misplaced': True, 'sentence_id': 'S9', 'suggested_paragraph': 'P1', 'confidence': 'medium'}},
            'p2': {'parsed': {'has_misplaced': True, 'sentence_id': 'S3', 'suggested_paragraph': 'P3', 'confidence': 'low'}},
            'p3': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c0': {'parsed': {'has_misplaced': True, 'sentence_id': 'S1', 'suggested_paragraph': 'P2', 'confidence': 'high'}},
            'c1': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c2': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c3': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
        }
        # gemma: p0 TP+home (high), p1 TP+home (high), p2 FN, p3 FN; c0 clean, c1 clean, c2 clean, c3 clean
        g_recs = {
            'p0': {'parsed': {'has_misplaced': True, 'sentence_id': 'S1', 'suggested_paragraph': 'P2', 'confidence': 'high'}},
            'p1': {'parsed': {'has_misplaced': True, 'sentence_id': 'S2', 'suggested_paragraph': 'P1', 'confidence': 'high'}},
            'p2': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'p3': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c0': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c1': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c2': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c3': {'parsed': {'has_misplaced': False, 'sentence_id': None, 'suggested_paragraph': None, 'confidence': 'high'}},
        }
        all_docs = ['d0', 'd1']
        q_arm = mod._evaluate_arm(main_items, mod._decisions_from_reader(q_recs, main_items), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=146100)
        q_arm_repeat = mod._evaluate_arm(main_items, mod._decisions_from_reader(q_recs, main_items), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=146100)
        self.assertEqual(q_arm, q_arm_repeat)
        # qwen: TP=2, FP_wrong=1, FP_clean=1 -> R_exact=2/4=0.5, P_op=2/4=0.5, FF_clean=1/2=0.5, FF_total=2/2=1.0
        self.assertAlmostEqual(q_arm['r_exact']['figure'], 0.5)
        self.assertAlmostEqual(q_arm['p_op']['figure'], 0.5)
        self.assertAlmostEqual(q_arm['ff_clean_per_doc']['figure'], 0.5)
        self.assertAlmostEqual(q_arm['ff_total_per_doc']['figure'], 1.0)
        self.assertAlmostEqual(q_arm['r_exact_and_home']['figure'], 0.25)
        self.assertAlmostEqual(q_arm['slot_bucket_breakdown']['start']['r_exact'], 0.5)
        self.assertAlmostEqual(q_arm['slot_bucket_breakdown']['end']['r_exact'], 1.0)

        # consensus: only p0 agrees on sentence_id (p1 disagrees S9 vs S2, c0 only qwen flags) -> TP=1, FP=0
        c_arm = mod._evaluate_arm(main_items, mod._consensus_decisions(q_recs, g_recs, main_items), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=146102)
        self.assertAlmostEqual(c_arm['r_exact']['figure'], 0.25)
        self.assertAlmostEqual(c_arm['p_op']['figure'], 1.0)
        self.assertAlmostEqual(c_arm['ff_clean_per_doc']['figure'], 0.0)

        # high_confidence_only for qwen drops p1 (medium) and p2 (low) -> TP=1, FP_clean=1, FP_wrong=0
        qh_arm = mod._evaluate_arm(main_items, mod._decisions_from_reader(q_recs, main_items, high_conf_only=True), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=146103)
        self.assertEqual(qh_arm['counts']['tp'], 1)
        self.assertEqual(qh_arm['counts']['fp_wrong_sent_in_perturbed'], 0)
        self.assertEqual(qh_arm['counts']['fp_clean'], 1)

        # Retry helper: fails attempt 1, succeeds attempt 2
        seq = iter(['not json', '{"has_misplaced": false, "sentence_id": null, "suggested_paragraph": null, "confidence": "high"}'])
        client = _MockClient(lambda m, p, n: next(seq))
        parsed, attempts, _ = mod._ask_one(
            client, mod.MODELS['qwen'], 'prompt',
            valid_sids={'S1', 'S2'}, valid_pids={'P1', 'P2'}, sid_to_pid={'S1': 'P1', 'S2': 'P2'},
            pause=0.0,
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(attempts, 2)


if __name__ == '__main__':
    unittest.main()
