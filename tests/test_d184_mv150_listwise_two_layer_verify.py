"""Unit tests for MV-150 (D-184): Stage-1 two-layer (MV-148 top-4 fast-propose + listwise
comparative local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section
false-flag check on Public OOD-01.

Strictly synthetic fixtures only: zero real corpus/private reads, blocked LLAMASWAP_URL,
and mock local-LLM clients for read-qwen / read-gemma.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d180_mv146_slow_placement_flagging as mv146
from experiments import d183_mv149_graded_two_layer_verify as mv149
from experiments import d184_mv150_listwise_two_layer_verify as mod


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
    n_docs: int = 5,
    n_secs_per_doc: int = 2,
    overlap_kind: str | None = None,
    duplicate_candidate_sid: bool = False,
    missing_candidate_rank: bool = False,
) -> mod.At:
    """Create a minimal synthetic MV-149 freeze/reads/results + isolation fixture store."""
    mv149_dir = tmp / 'moves' / 'mv149-r313'
    tab_disc_path = tmp / 'moves' / 'mv134-r313' / 'table-discovery.jsonl'
    mv40_path = tmp / 'moves' / 'mv40-r313' / 'freeze.json'
    mv33_path = tmp / 'moves' / 'mv33-r313' / 'freeze.json'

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

    mv149_main_items: list[dict] = []
    mv149_q_reads: list[dict] = []
    sec_idx = 0
    mv149_tp_target = 0
    slots = ('start', 'middle', 'end')

    for d_idx in range(n_docs):
        doc_id = f'pub_doc_{d_idx:02d}'
        source = 'arxiv' if d_idx % 2 == 0 else 'gutenberg'
        for s_idx in range(n_secs_per_doc):
            sec_name = f'sec_{s_idx}'
            heading = f'Heading {d_idx}-{s_idx}'
            slot_bucket = slots[sec_idx % len(slots)]
            clean_paras = [
                [
                    f'Doc {d_idx} section {s_idx} alpha first sentence.',
                    f'Doc {d_idx} section {s_idx} alpha second sentence.',
                    f'Doc {d_idx} section {s_idx} alpha third sentence.',
                ],
                [
                    f'Doc {d_idx} section {s_idx} beta first sentence.',
                    f'Doc {d_idx} section {s_idx} beta second sentence.',
                    f'Doc {d_idx} section {s_idx} beta third sentence.',
                ],
                [
                    f'Doc {d_idx} section {s_idx} gamma first sentence.',
                    f'Doc {d_idx} section {s_idx} gamma second sentence.',
                ],
            ]
            # Perturbed: move sentence 1 of P1 into P2
            pert_paras = [
                [clean_paras[0][0], clean_paras[0][2]],
                [clean_paras[1][0], clean_paras[0][1], clean_paras[1][1], clean_paras[1][2]],
                list(clean_paras[2]),
            ]
            clean_rend = mv146.render_section_display(clean_paras)
            pert_rend = mv146.render_section_display(pert_paras)

            # 4 candidates per clean section: S1, S3, S5, S7
            clean_cands = ['S1', 'S3', 'S5', 'S7']
            if duplicate_candidate_sid and sec_idx == 0:
                clean_cands = ['S1', 'S1', 'S5', 'S7']
            if missing_candidate_rank and sec_idx == 0:
                clean_cands = ['S1', 'S3', 'S5']

            for rank, sid in enumerate(clean_cands, 1):
                item_id = f'main-c-{sec_idx:03d}-r{rank}'
                mv149_main_items.append({
                    'item_id': item_id,
                    'section_item_id': f'sec-c-{sec_idx:03d}',
                    'doc_id': doc_id,
                    'section': sec_name,
                    'heading': heading,
                    'source': source,
                    'is_perturbed': False,
                    'fast_rank': rank,
                    'display_text': clean_rend['display_text'],
                    'valid_pids': sorted(clean_rend['valid_pids']),
                    'candidate_display_sid': sid,
                    'candidate_current_pid': clean_rend['sid_to_pid'][sid],
                    'candidate_sentence_text': clean_rend['sentences_by_sid'][sid],
                    'planted_display_sid': None,
                    'true_home_pid': None,
                    'slot_bucket': None,
                })
                mv149_q_reads.append({
                    'type': 'record',
                    'stage': 'main',
                    'item_id': item_id,
                    'reader': 'qwen',
                    'model': mod.MODELS['qwen'],
                    'seconds': 1.0,
                    'status': 'ok',
                    'parsed': {'misplacement_score': 1, 'target_paragraph': None, 'reason': 'Fits.'},
                })

            # 4 candidates per perturbed section: S4 is the planted intruder (moved to P2, home P1)
            pert_cands = ['S4', 'S1', 'S6', 'S8']
            planted_sid = 'S4'
            true_home_pid = 'P1'
            for rank, sid in enumerate(pert_cands, 1):
                item_id = f'main-p-{sec_idx:03d}-r{rank}'
                mv149_main_items.append({
                    'item_id': item_id,
                    'section_item_id': f'sec-p-{sec_idx:03d}',
                    'doc_id': doc_id,
                    'section': sec_name,
                    'heading': heading,
                    'source': source,
                    'is_perturbed': True,
                    'fast_rank': rank,
                    'display_text': pert_rend['display_text'],
                    'valid_pids': sorted(pert_rend['valid_pids']),
                    'candidate_display_sid': sid,
                    'candidate_current_pid': pert_rend['sid_to_pid'][sid],
                    'candidate_sentence_text': pert_rend['sentences_by_sid'][sid],
                    'planted_display_sid': planted_sid,
                    'true_home_pid': true_home_pid,
                    'slot_bucket': slot_bucket,
                })
                # In MV-149 baseline, qwen flags the planted intruder on first 2 perturbed sections
                if sid == planted_sid and mv149_tp_target < 2:
                    mv149_tp_target += 1
                    parsed = {'misplacement_score': 9, 'target_paragraph': true_home_pid, 'reason': 'Misplaced.'}
                else:
                    parsed = {'misplacement_score': 1, 'target_paragraph': None, 'reason': 'Fits.'}
                mv149_q_reads.append({
                    'type': 'record',
                    'stage': 'main',
                    'item_id': item_id,
                    'reader': 'qwen',
                    'model': mod.MODELS['qwen'],
                    'seconds': 1.0,
                    'status': 'ok',
                    'parsed': parsed,
                })
            sec_idx += 1

    n_pert_total = sec_idx
    _write_json(mv149_dir / 'freeze.json', {
        'row': 'MV-149',
        'gate': mv149.GATE,
        'main_items': mv149_main_items,
        'counts': {
            'public_docs_total': n_docs,
            'public_docs_with_eligible_sections': n_docs,
            'eligible_sections': n_pert_total,
            'main_perturbed_sections': n_pert_total,
            'main_clean_sections': n_pert_total,
            'main_total': len(mv149_main_items),
        },
    })
    _write_jsonl(mv149_dir / 'qwen_reads.jsonl', mv149_q_reads)
    _write_json(mv149_dir / 'results.json', {
        'row': 'MV-149',
        'gate': mv149.GATE,
        'arms': {
            'qwen_top4_argmax_fixed_ge6': {
                'counts': {'tp': mv149_tp_target, 'n_perturbed': n_pert_total},
                'r_exact': {'figure': mv149_tp_target / n_pert_total if n_pert_total else 0.0},
            }
        },
    })

    return mod.At(
        out=tmp / 'moves' / 'mv150-r313',
        mv149_freeze=mv149_dir / 'freeze.json',
        mv149_results=mv149_dir / 'results.json',
        mv149_qwen_reads=mv149_dir / 'qwen_reads.jsonl',
        table_discovery=tab_disc_path,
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
    def test_synthetic_cases_structure(self) -> None:
        self.assertEqual(len(mod.SYNTHETIC_CASES), 16)
        clean = [c for c in mod.SYNTHETIC_CASES if not c['is_perturbed']]
        pert = [c for c in mod.SYNTHETIC_CASES if c['is_perturbed']]
        self.assertEqual(len(clean), 8)
        self.assertEqual(len(pert), 8)
        for c in mod.SYNTHETIC_CASES:
            self.assertEqual(c['source'], mod.INVENTED_SOURCE)
            self.assertGreaterEqual(len(c['valid_pids']), 2)
            self.assertEqual(len(c['candidate_sids']), 4)
            self.assertEqual(len(set(c['candidate_sids'])), 4)
            self.assertEqual(set(c['candidate_current_pids'].keys()), set(c['candidate_sids']))
            if c['is_perturbed']:
                self.assertIn(c['planted_display_sid'], c['candidate_sids'])
                self.assertIn(c['true_home_pid'], c['valid_pids'])
                self.assertNotEqual(
                    c['true_home_pid'],
                    c['candidate_current_pids'][c['planted_display_sid']],
                )
            else:
                self.assertIsNone(c['planted_display_sid'])
                self.assertIsNone(c['true_home_pid'])

    def test_build_prompt_lists_four_candidates_and_refuses_private_source(self) -> None:
        c = mod.SYNTHETIC_CASES[0]
        prompt = mod.build_prompt(
            heading=c['heading'],
            display_text=c['display_text'],
            candidate_sids=c['candidate_sids'],
            candidate_current_pids=c['candidate_current_pids'],
            source=c['source'],
        )
        for idx, sid in enumerate(c['candidate_sids'], 1):
            self.assertIn(f'C{idx}: {sid}', prompt)
            self.assertIn(c['candidate_current_pids'][sid], prompt)
        with self.assertRaises(SystemExit):
            mod.build_prompt(
                heading='H',
                display_text='P1:\n[S1] Private.',
                candidate_sids=['S1', 'S2', 'S3', 'S4'],
                candidate_current_pids={'S1': 'P1', 'S2': 'P1', 'S3': 'P2', 'S4': 'P2'},
                source='private_discovery',
            )


class TestListwiseParser(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_pids = {'P1', 'P2', 'P3'}
        self.cand_sids = ['S2', 'S5', 'S7', 'S9']
        self.cand_pids = {'S2': 'P1', 'S5': 'P2', 'S7': 'P2', 'S9': 'P3'}

    def test_parse_valid_clean_and_misplaced(self) -> None:
        p_clean = mod.parse_reply(
            '{"has_misplaced": false, "misplaced_sentence_id": null, "target_paragraph": null, '
            '"confidence": "high", "reason": "All four candidates fit their paragraphs."}',
            valid_pids=self.valid_pids,
            candidate_sids=self.cand_sids,
            candidate_current_pids=self.cand_pids,
        )
        self.assertEqual(p_clean, {
            'has_misplaced': False,
            'misplaced_sentence_id': None,
            'target_paragraph': None,
            'confidence': 'high',
            'reason': 'All four candidates fit their paragraphs.',
        })

        p_mis = mod.parse_reply(
            '```json\n{"has_misplaced": true, "misplaced_sentence_id": "S5", "target_paragraph": "P1", '
            '"confidence": "medium", "reason": "S5 belongs with P1."}\n```',
            valid_pids=self.valid_pids,
            candidate_sids=self.cand_sids,
            candidate_current_pids=self.cand_pids,
        )
        self.assertEqual(p_mis, {
            'has_misplaced': True,
            'misplaced_sentence_id': 'S5',
            'target_paragraph': 'P1',
            'confidence': 'medium',
            'reason': 'S5 belongs with P1.',
        })

    def test_parse_rejects_invalid_schemas_and_constraints(self) -> None:
        bad_replies = [
            '',
            'not json',
            # Missing key
            '{"has_misplaced": false, "misplaced_sentence_id": null, "target_paragraph": null, "confidence": "high"}',
            # Extra key
            '{"has_misplaced": false, "misplaced_sentence_id": null, "target_paragraph": null, "confidence": "high", "reason": "ok", "extra": 1}',
            # Non-bool has_misplaced
            '{"has_misplaced": "false", "misplaced_sentence_id": null, "target_paragraph": null, "confidence": "high", "reason": "ok"}',
            # Unlisted misplaced_sentence_id
            '{"has_misplaced": true, "misplaced_sentence_id": "S1", "target_paragraph": "P2", "confidence": "high", "reason": "ok"}',
            # Same-paragraph target_paragraph
            '{"has_misplaced": true, "misplaced_sentence_id": "S5", "target_paragraph": "P2", "confidence": "high", "reason": "ok"}',
            # Out-of-section target_paragraph
            '{"has_misplaced": true, "misplaced_sentence_id": "S5", "target_paragraph": "P9", "confidence": "high", "reason": "ok"}',
            # has_misplaced=True with null sid or null target
            '{"has_misplaced": true, "misplaced_sentence_id": null, "target_paragraph": "P1", "confidence": "high", "reason": "ok"}',
            '{"has_misplaced": true, "misplaced_sentence_id": "S5", "target_paragraph": null, "confidence": "high", "reason": "ok"}',
            # has_misplaced=False with non-null sid or non-null target
            '{"has_misplaced": false, "misplaced_sentence_id": "S5", "target_paragraph": null, "confidence": "high", "reason": "ok"}',
            '{"has_misplaced": false, "misplaced_sentence_id": null, "target_paragraph": "P1", "confidence": "high", "reason": "ok"}',
            # Invalid confidence
            '{"has_misplaced": false, "misplaced_sentence_id": null, "target_paragraph": null, "confidence": "very_high", "reason": "ok"}',
            # Empty reason
            '{"has_misplaced": false, "misplaced_sentence_id": null, "target_paragraph": null, "confidence": "low", "reason": "   "}',
        ]
        for raw in bad_replies:
            self.assertIsNone(
                mod.parse_reply(
                    raw,
                    valid_pids=self.valid_pids,
                    candidate_sids=self.cand_sids,
                    candidate_current_pids=self.cand_pids,
                ),
                msg=f'should reject: {raw!r}',
            )


class TestValidityAndVerdicts(unittest.TestCase):
    def test_all_five_validity_bars_unrounded(self) -> None:
        ok = mod.compute_verifier_validity(
            syn_total=16, syn_correct=14,
            main_total=362, main_parsed=355,
            rep_total=30, rep_parsed_both=27, rep_agree_dec=23,
            unmapped_ids=0,
        )
        self.assertTrue(ok['valid'])
        self.assertEqual(ok['failed_bars'], [])

        # Fail main_parse_rate: 354/362 = 0.9779 < 0.98
        f_main = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16,
            main_total=362, main_parsed=354,
            rep_total=30, rep_parsed_both=30, rep_agree_dec=30,
            unmapped_ids=0,
        )
        self.assertFalse(f_main['valid'])
        self.assertIn('main_parse_rate_below_0.98', f_main['failed_bars'])

        # Fail synthetic_accuracy: 13/16 = 0.8125 < 0.85
        f_syn = mod.compute_verifier_validity(
            syn_total=16, syn_correct=13,
            main_total=362, main_parsed=362,
            rep_total=30, rep_parsed_both=30, rep_agree_dec=30,
            unmapped_ids=0,
        )
        self.assertFalse(f_syn['valid'])
        self.assertIn('synthetic_accuracy_below_0.85', f_syn['failed_bars'])

        # Fail repeat_answered_twice: 26/30 < 0.90
        f_rt = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16,
            main_total=362, main_parsed=362,
            rep_total=30, rep_parsed_both=26, rep_agree_dec=26,
            unmapped_ids=0,
        )
        self.assertFalse(f_rt['valid'])
        self.assertIn('repeat_answered_twice_below_0.90', f_rt['failed_bars'])

        # Fail repeat_decision_agreement: 22/27 = 0.8148 < 0.85
        f_ra = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16,
            main_total=362, main_parsed=362,
            rep_total=30, rep_parsed_both=27, rep_agree_dec=22,
            unmapped_ids=0,
        )
        self.assertFalse(f_ra['valid'])
        self.assertIn('repeat_decision_agreement_below_0.85', f_ra['failed_bars'])

        # Fail unmapped_ids
        f_un = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16,
            main_total=362, main_parsed=362,
            rep_total=30, rep_parsed_both=30, rep_agree_dec=30,
            unmapped_ids=1,
        )
        self.assertFalse(f_un['valid'])
        self.assertIn('unmapped_ids_nonzero', f_un['failed_bars'])

    def test_verdict_boundaries_in_strict_order(self) -> None:
        # 1. neither_verifier_valid -> not_measured
        v0 = mod.evaluate_verdicts(
            qwen_valid=False,
            gemma_valid=False,
            arms={
                'qwen_listwise_top4': {'p_op': 0.90, 'r_exact': 0.80, 'ff_clean_per_doc': 0.1, 'delta_r_exact_ci_lo': 0.4},
            },
        )
        self.assertEqual(v0, {
            'verifier_validity_verdict': 'neither_verifier_valid',
            'listwise_two_layer_operational_verdict': 'not_measured',
        })

        # 2. clears_g05_bar (exact boundary P_op=0.70, R_exact=0.50, FF_clean/doc=1.0)
        v1 = mod.evaluate_verdicts(
            qwen_valid=True,
            gemma_valid=True,
            arms={
                'qwen_listwise_top4': {'p_op': 0.70, 'r_exact': 0.50, 'ff_clean_per_doc': 1.0, 'delta_r_exact_ci_lo': -0.05},
                'gemma_listwise_top4': {'p_op': 0.50, 'r_exact': 0.20, 'ff_clean_per_doc': 1.5, 'delta_r_exact_ci_lo': -0.1},
                'consensus_listwise_top4': {'p_op': 0.80, 'r_exact': 0.20, 'ff_clean_per_doc': 0.1, 'delta_r_exact_ci_lo': -0.1},
            },
        )
        self.assertEqual(v1, {
            'verifier_validity_verdict': 'both_verifiers_valid',
            'listwise_two_layer_operational_verdict': 'listwise_two_layer_clears_g05_bar',
        })

        # 3. improves_over_mv149 (P_op >= 0.70, FF <= 1.0, R_exact >= 0.35, delta_r_exact_ci_lo > 0.0)
        v2 = mod.evaluate_verdicts(
            qwen_valid=True,
            gemma_valid=False,
            arms={
                'qwen_listwise_top4': {'p_op': 0.72, 'r_exact': 0.35, 'ff_clean_per_doc': 0.5, 'delta_r_exact_ci_lo': 0.001},
                # Invalid gemma arm must be ignored even if it would clear G-05
                'gemma_listwise_top4': {'p_op': 0.95, 'r_exact': 0.90, 'ff_clean_per_doc': 0.0, 'delta_r_exact_ci_lo': 0.5},
                'consensus_listwise_top4': {'p_op': 0.95, 'r_exact': 0.90, 'ff_clean_per_doc': 0.0, 'delta_r_exact_ci_lo': 0.5},
            },
        )
        self.assertEqual(v2, {
            'verifier_validity_verdict': 'one_verifier_valid',
            'listwise_two_layer_operational_verdict': 'listwise_two_layer_improves_over_mv149',
        })

        # 4. ci_lo == 0.0 does NOT satisfy > 0.0 -> insufficient_for_g05
        v3 = mod.evaluate_verdicts(
            qwen_valid=True,
            gemma_valid=True,
            arms={
                'qwen_listwise_top4': {'p_op': 0.72, 'r_exact': 0.40, 'ff_clean_per_doc': 0.5, 'delta_r_exact_ci_lo': 0.0},
                'gemma_listwise_top4': {'p_op': 0.6999, 'r_exact': 0.60, 'ff_clean_per_doc': 0.2, 'delta_r_exact_ci_lo': 0.2},
                'consensus_listwise_top4': {'p_op': 0.85, 'r_exact': 0.3499, 'ff_clean_per_doc': 0.1, 'delta_r_exact_ci_lo': 0.05},
            },
        )
        self.assertEqual(v3, {
            'verifier_validity_verdict': 'both_verifiers_valid',
            'listwise_two_layer_operational_verdict': 'listwise_two_layer_insufficient_for_g05',
        })

        # 5. NaN / None fails closed
        v4 = mod.evaluate_verdicts(
            qwen_valid=True,
            gemma_valid=True,
            arms={
                'qwen_listwise_top4': {'p_op': float('nan'), 'r_exact': 0.80, 'ff_clean_per_doc': 0.1, 'delta_r_exact_ci_lo': 0.2},
                'gemma_listwise_top4': {'p_op': 0.80, 'r_exact': 0.40, 'ff_clean_per_doc': 0.1, 'delta_r_exact_ci_lo': None},
                'consensus_listwise_top4': {'p_op': None, 'r_exact': 0.80, 'ff_clean_per_doc': 0.0, 'delta_r_exact_ci_lo': 0.3},
            },
        )
        self.assertEqual(v4['listwise_two_layer_operational_verdict'], 'listwise_two_layer_insufficient_for_g05')


class TestFreezeVerifyAndEndToEndScore(unittest.TestCase):
    def test_freeze_grouping_shuffling_and_blindness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=5, n_secs_per_doc=2)
            res = mod.freeze(at)
            self.assertTrue(res['ok'])
            self.assertEqual(res['files'], ['freeze.json'])
            self.assertFalse(res['step2_run'])
            self.assertEqual(res['llm_calls_made'], 0)
            self.assertEqual(res['counts']['main_perturbed_sections'], 10)
            self.assertEqual(res['counts']['main_clean_sections'], 10)
            self.assertEqual(res['counts']['main_total'], 20)
            self.assertEqual(res['counts']['repeat_items'], 4)
            self.assertEqual(res['counts']['synthetic_cases'], 16)
            self.assertEqual(res['counts']['total_calls_per_reader'], 40)

            frz = json.loads((at.out / 'freeze.json').read_text(encoding='utf-8'))
            # Blindness: no fast_proposer_ceiling or fast_rank leaked into freeze.json
            self.assertNotIn('fast_proposer_ceiling', frz)
            for item in frz['main_items']:
                self.assertNotIn('fast_rank', item)
                self.assertEqual(len(item['candidate_sids']), 4)
                self.assertEqual(len(set(item['candidate_sids'])), 4)
                self.assertEqual(set(item['candidate_current_pids'].keys()), set(item['candidate_sids']))
            # Candidate order is shuffled (not all starting with S4 on perturbed sections)
            pert_first = {it['candidate_sids'][0] for it in frz['main_items'] if it['is_perturbed']}
            self.assertGreater(len(pert_first), 1)

            vf = mod.verify_freeze(at)
            self.assertTrue(vf['ok'])
            self.assertEqual(vf['freeze_sha256'], res['freeze_sha256'])

    def test_verify_freeze_fails_on_mutation_and_extra_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=5, n_secs_per_doc=2)
            mod.freeze(at)

            # Extra file refused in Step 1 mode
            extra = at.out / 'stray.txt'
            extra.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at, allow_step2=False)
            extra.unlink()

            # Mutated input refused
            orig = at.mv149_results.read_text(encoding='utf-8')
            at.mv149_results.write_text(orig + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at)
            at.mv149_results.write_text(orig, encoding='utf-8')
            self.assertTrue(mod.verify_freeze(at)['ok'])

    def test_freeze_refuses_bad_candidate_counts(self) -> None:
        for kw in ({'duplicate_candidate_sid': True}, {'missing_candidate_rank': True}):
            with tempfile.TemporaryDirectory() as td:
                at = _make_synthetic_store(Path(td), n_docs=5, n_secs_per_doc=2, **kw)
                with self.assertRaises(SystemExit):
                    mod.freeze(at)

    def test_freeze_refuses_isolation_overlap(self) -> None:
        for kind in ('test_half', 'discovery', 'mv33'):
            with tempfile.TemporaryDirectory() as td:
                at = _make_synthetic_store(Path(td), n_docs=5, n_secs_per_doc=2, overlap_kind=kind)
                with self.assertRaises(SystemExit):
                    mod.freeze(at)

    def test_read_and_score_end_to_end_with_mock_clients(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=5, n_secs_per_doc=2)
            mod.freeze(at)
            frz = json.loads((at.out / 'freeze.json').read_text(encoding='utf-8'))

            # Build lookup by heading so mock clients can produce deterministic responses
            by_heading = {c['heading']: c for c in frz['synthetic_cases']}
            for it in frz['main_items']:
                # Disambiguate perturbed vs clean by display_text
                by_heading[(it['heading'], it['display_text'])] = it

            def _make_responder(reader_name: str):
                def _resp(model: str, prompt: str, call_idx: int) -> str:
                    for c in frz['synthetic_cases']:
                        if c['display_text'] in prompt:
                            if c['is_perturbed']:
                                return json.dumps({
                                    'has_misplaced': True,
                                    'misplaced_sentence_id': c['planted_display_sid'],
                                    'target_paragraph': c['true_home_pid'],
                                    'confidence': 'high',
                                    'reason': 'Clearly misplaced.',
                                })
                            return json.dumps({
                                'has_misplaced': False,
                                'misplaced_sentence_id': None,
                                'target_paragraph': None,
                                'confidence': 'high',
                                'reason': 'All fit.',
                            })
                    for it in frz['main_items']:
                        if it['display_text'] in prompt:
                            if it['is_perturbed']:
                                # Qwen gets all 10/10 perturbed right; gemma gets 8/10 right & 2 abstains
                                sec_num = int(it['section_item_id'].split('-')[-1])
                                if reader_name == 'qwen' or sec_num < 8:
                                    return json.dumps({
                                        'has_misplaced': True,
                                        'misplaced_sentence_id': it['planted_display_sid'],
                                        'target_paragraph': it['true_home_pid'],
                                        'confidence': 'high' if sec_num < 6 else 'medium',
                                        'reason': 'Planted intruder.',
                                    })
                            return json.dumps({
                                'has_misplaced': False,
                                'misplaced_sentence_id': None,
                                'target_paragraph': None,
                                'confidence': 'high',
                                'reason': 'Clean section.',
                            })
                    raise AssertionError('prompt did not match any known item')
                return _resp

            q_client = _MockClient(_make_responder('qwen'))
            g_client = _MockClient(_make_responder('gemma'))

            with mock.patch.dict(os.environ, {'GQ_LEASE': 'mock-lease-150'}, clear=False):
                # Wrong model refused
                with self.assertRaises(SystemExit):
                    mod.read_reader(at, 'qwen', model='wrong.model', client=q_client, pause=0.0)

                rq = mod.read_reader(at, 'qwen', model=mod.MODELS['qwen'], client=q_client, pause=0.0)
                rg = mod.read_reader(at, 'gemma', model=mod.MODELS['gemma'], client=g_client, pause=0.0)
                self.assertTrue(rq['ok'])
                self.assertEqual(rq['total_items'], 40)
                self.assertEqual(rq['total_parsed'], 40)
                self.assertTrue(rg['ok'])
                self.assertEqual(rg['total_parsed'], 40)

                # Resumability: second call makes 0 new LLM calls
                rq2 = mod.read_reader(at, 'qwen', model=mod.MODELS['qwen'], client=q_client, pause=0.0)
                self.assertEqual(rq2['new'], 0)
                self.assertEqual(len(q_client.calls), 40)

            res = mod.score(at, bootstrap_draws=100)
            self.assertEqual(res['verdicts']['verifier_validity_verdict'], 'both_verifiers_valid')
            self.assertEqual(
                res['verdicts']['listwise_two_layer_operational_verdict'],
                'listwise_two_layer_clears_g05_bar',
            )
            # Qwen 10/10 TP, 0 FP; Gemma 8/10 TP, 0 FP; Consensus 8/10 TP, 0 FP
            self.assertEqual(res['arms']['qwen_listwise_top4']['counts']['tp'], 10)
            self.assertEqual(res['arms']['gemma_listwise_top4']['counts']['tp'], 8)
            self.assertEqual(res['arms']['consensus_listwise_top4']['counts']['tp'], 8)
            # Paired delta vs MV-149 (2/10 = 0.2) -> qwen delta = +0.8
            self.assertAlmostEqual(
                res['arms']['qwen_listwise_top4']['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6']['figure'],
                0.8,
                places=6,
            )
            self.assertEqual(res['mv149_baseline']['qwen_top4_argmax_fixed_ge6_tp'], 2)
            # Descriptive arms & diagnostics present
            self.assertIn('qwen_listwise_top4_high_conf', res['descriptive_arms'])
            self.assertIn('gemma_listwise_top4_high_conf', res['descriptive_arms'])
            self.assertIn('union_listwise_top4', res['descriptive_arms'])
            self.assertEqual(res['descriptive_arms']['qwen_listwise_top4_high_conf']['counts']['tp'], 6)
            self.assertEqual(res['descriptive_arms']['union_listwise_top4']['counts']['tp'], 10)
            self.assertEqual(res['descriptive_diagnostics']['fast_proposer_ceiling']['top4']['hits'], 10)
            self.assertIn('wall_clock_speedup_vs_mv149', res['descriptive_diagnostics'])
            self.assertTrue(mod.verify_freeze(at, allow_step2=True)['ok'])


if __name__ == '__main__':
    unittest.main()
