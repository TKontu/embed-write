"""Unit tests for MV-147 (D-181): Stage-1 two-layer (MV-145 fast-propose + local-LLM slow-verify)
cross-paragraph misplacement flagging and clean-section false-flag check.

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

from experiments import d179_mv145_operational_placement_flagging as mv145
from experiments import d180_mv146_slow_placement_flagging as mv146
from experiments import d181_mv147_two_layer_placement_verify as mod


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
    bge_dim: int = 8,
) -> mod.At:
    """Create a minimal synthetic Public OOD-01 + MV-145 + MV-146 + isolation fixture store."""
    sections_rows: list[dict] = []
    table_pub_rows: list[dict] = []
    role_a = mv145.ROLE_CLASSES[0]
    rng = np.random.default_rng(147999)

    sent_ids_bge: list[str] = []
    bge_vecs: list[np.ndarray] = []
    role_probs_list: list[np.ndarray] = []
    mark_probs_dict: dict[str, list[np.ndarray]] = {m: [] for m in mv145.MARKS}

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
            for p_idx, p in enumerate(paras):
                base_vec = np.zeros(bge_dim, dtype=np.float64)
                base_vec[p_idx % bge_dim] = 3.0
                for in_p_idx, _ in enumerate(p['frame']):
                    table_pub_rows.append({
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': cursor,
                        'source': source,
                        'role': {'A': role_a, 'B': role_a},
                    })
                    sent_ids_bge.append(f'{doc_id}::{sec_id}::p{p_idx}::s{in_p_idx}')
                    bge_vecs.append(base_vec + rng.normal(0.0, 0.1, size=bge_dim))
                    rp = np.full(len(mv145.ROLE_CLASSES), 0.05, dtype=np.float64)
                    rp[p_idx % len(mv145.ROLE_CLASSES)] = 0.60
                    rp /= rp.sum()
                    role_probs_list.append(rp)
                    for m_i, m in enumerate(mv145.MARKS):
                        p1 = 0.8 if (p_idx + m_i) % 2 == 0 else 0.2
                        mark_probs_dict[m].append(np.array([1.0 - p1, p1], dtype=np.float64))
                    cursor += 1

    sec_path = tmp / 'public-ood-eval' / 'sections.jsonl'
    tab_pub_path = tmp / 'moves' / 'mv134-r313' / 'table-public.jsonl'
    tab_disc_path = tmp / 'moves' / 'mv134-r313' / 'table-discovery.jsonl'
    mv40_path = tmp / 'moves' / 'mv40-r313' / 'freeze.json'
    mv33_path = tmp / 'moves' / 'mv33-r313' / 'freeze.json'
    mv141_preds_path = tmp / 'moves' / 'mv141-r313' / 'predictions.npz'
    mv141_meta_path = tmp / 'moves' / 'mv141-r313' / 'score_meta.json'
    ood_bge_path = tmp / 'public-ood-rd04' / 'ood_bge_vectors.npz'
    mv145_frz_path = tmp / 'moves' / 'mv145-r313' / 'freeze.json'
    mv145_res_path = tmp / 'moves' / 'mv145-r313' / 'results.json'

    _write_jsonl(sec_path, sections_rows)
    _write_jsonl(tab_pub_path, table_pub_rows)

    mv141_preds_path.parent.mkdir(parents=True, exist_ok=True)
    npz_payload = {'role': np.stack(role_probs_list, axis=0)}
    for m in mv145.MARKS:
        npz_payload[m] = np.stack(mark_probs_dict[m], axis=0)
    np.savez(mv141_preds_path, **npz_payload)
    _write_json(mv141_meta_path, {'n_sentences': len(table_pub_rows)})

    ood_bge_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        ood_bge_path,
        sent_ids=np.array(sent_ids_bge, dtype=str),
        vectors=np.stack(bge_vecs, axis=0),
    )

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
                'fast_oof_logistic_frozen_transfer_fit': {
                    'selected_C': 1.0,
                    'mean': [0.0, 0.5, 0.0, 0.0, 0.5],
                    'std': [0.2, 0.2, 1.0, 0.2, 0.2],
                    'b': -1.0,
                    'w': [1.5, -0.5, 0.8, 0.6, -0.2],
                    'tau_r50': 0.0,
                    'tau_1ff': 1.0,
                },
                'arms': {
                    'fast_oof_logistic': {
                        'pr_auc': {'figure': 0.3825, 'ci_lo': 0.30, 'ci_hi': 0.45},
                        'precision_at_r50': {'figure': 0.3745, 'ci_lo': 0.28, 'ci_hi': 0.46},
                        'recall_at_r50': {'figure': 0.50, 'ci_lo': 0.40, 'ci_hi': 0.60},
                        'ff_per_doc_at_r50': {'figure': 3.675, 'ci_lo': 2.5, 'ci_hi': 4.8},
                    }
                },
            }
        },
    })

    # Build a valid synthetic MV-146 freeze.json using mv146.freeze when no overlap, or direct stub if overlap
    mv146_at = mv146.At(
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
    if overlap_kind is None:
        mv146.freeze(mv146_at)
    else:
        _write_json(mv146_at.out / 'freeze.json', {
            'row': 'MV-146',
            'gate': 'd180_mv146_slow_placement_flagging',
            'main_items': [],
            'repeat_items': [],
        })

    return mod.At(
        out=tmp / 'moves' / 'mv147-r313',
        mv146_freeze=mv146_at.out / 'freeze.json',
        mv145_results=mv145_res_path,
        ood_sections=sec_path,
        table_public=tab_pub_path,
        mv141_predictions=mv141_preds_path,
        mv141_score_meta=mv141_meta_path,
        ood_bge_vectors=ood_bge_path,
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


class TestFastCandidateSelection(unittest.TestCase):
    def test_top2_selection_and_deterministic_tie_breaking(self) -> None:
        # 2 paragraphs, 2 sentences each; identical vectors -> identical scores -> tie-break by display_sent_idx (0, 1)
        u = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        paras_by_pid = {
            0: [
                {'display_sent_idx': 0, 'display_sid': 'S1', 'display_pid': 'P1', 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
                {'display_sent_idx': 1, 'display_sid': 'S2', 'display_pid': 'P1', 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
            ],
            1: [
                {'display_sent_idx': 2, 'display_sid': 'S3', 'display_pid': 'P2', 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
                {'display_sent_idx': 3, 'display_sid': 'S4', 'display_pid': 'P2', 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
            ],
        }
        fit = {
            'mean': [0.0, 0.0, 0.0, 0.0, 0.0],
            'std': [1.0, 1.0, 1.0, 1.0, 1.0],
            'b': 0.0,
            'w': [1.0, -1.0, 1.0, 1.0, -1.0],
        }
        top2 = mod.select_top2_fast_candidates(paras_by_pid, fit)
        self.assertEqual(len(top2), 2)
        self.assertEqual([c['display_sid'] for c in top2], ['S1', 'S2'])
        self.assertEqual([c['fast_rank'] for c in top2], [1, 2])

    def test_top2_identifies_obvious_intruder_and_handles_singleton_source(self) -> None:
        # P1 has 1 sentence left after relocation (singleton), P2 has 3 sentences including an obvious intruder from P1
        v_p1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        v_p2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        paras_by_pid = {
            0: [
                {'display_sent_idx': 0, 'display_sid': 'S1', 'display_pid': 'P1', 'vectors': {'bge_centered': v_p1, 'roles_plus_marks': v_p1}},
            ],
            1: [
                {'display_sent_idx': 1, 'display_sid': 'S2', 'display_pid': 'P2', 'vectors': {'bge_centered': v_p2, 'roles_plus_marks': v_p2}},
                {'display_sent_idx': 2, 'display_sid': 'S3', 'display_pid': 'P2', 'vectors': {'bge_centered': v_p1, 'roles_plus_marks': v_p1}},
                {'display_sent_idx': 3, 'display_sid': 'S4', 'display_pid': 'P2', 'vectors': {'bge_centered': v_p2, 'roles_plus_marks': v_p2}},
            ],
        }
        fit = {
            'mean': [0.0, 0.0, 0.0, 0.0, 0.0],
            'std': [1.0, 1.0, 1.0, 1.0, 1.0],
            'b': 0.0,
            'w': [2.0, -1.0, 0.5, 1.0, -0.5],
        }
        top2 = mod.select_top2_fast_candidates(paras_by_pid, fit)
        self.assertEqual(len(top2), 2)
        # S3 sits in P2 with v_p1 -> high margin, low own_sim -> rank 1
        self.assertEqual(top2[0]['display_sid'], 'S3')
        self.assertEqual(top2[0]['display_pid'], 'P2')
        self.assertEqual(top2[0]['fast_rank'], 1)
        # All scores finite (no division by zero on singleton P1)
        for c in top2:
            self.assertTrue(math.isfinite(c['fast_score']))


class TestSyntheticCasesPromptAndParser(unittest.TestCase):
    def test_synthetic_suite_structure(self) -> None:
        cases = mod.SYNTHETIC_CASES
        self.assertEqual(len(cases), 16)
        clean = [c for c in cases if not c['is_perturbed']]
        pert = [c for c in cases if c['is_perturbed']]
        self.assertEqual(len(clean), 8)
        self.assertEqual(len(pert), 8)
        self.assertEqual({c['slot_bucket'] for c in pert}, {'start', 'middle', 'end'})

        for c in cases:
            self.assertIn(c['candidate_current_pid'], c['valid_pids'])
            self.assertIn(c['candidate_display_sid'] + ':', c['display_text'])
            if c['is_perturbed']:
                self.assertEqual(c['candidate_display_sid'], c['planted_display_sid'])
                self.assertIn(c['true_home_pid'], c['valid_pids'])
                self.assertNotEqual(c['true_home_pid'], c['candidate_current_pid'])
            else:
                self.assertIsNone(c['planted_display_sid'])
                self.assertIsNone(c['true_home_pid'])

    def test_prompt_neutrality_and_source_guard(self) -> None:
        c = mod.SYNTHETIC_CASES[0]
        prompt = mod.build_prompt(
            heading=c['heading'],
            display_text=c['display_text'],
            candidate_display_sid=c['candidate_display_sid'],
            candidate_current_pid=c['candidate_current_pid'],
            candidate_sentence_text=c['candidate_sentence_text'],
            source=c['source'],
        )
        self.assertIn(c['candidate_display_sid'], prompt)
        self.assertIn(c['candidate_current_pid'], prompt)
        self.assertIn('is_misplaced', prompt)
        self.assertIn('suggested_paragraph', prompt)
        self.assertNotIn('perturbed', prompt.lower())
        self.assertNotIn('fast_rank', prompt.lower())
        with self.assertRaises(SystemExit):
            mod.build_prompt(
                heading='H',
                display_text=c['display_text'],
                candidate_display_sid=c['candidate_display_sid'],
                candidate_current_pid=c['candidate_current_pid'],
                candidate_sentence_text=c['candidate_sentence_text'],
                source='private_discovery',
            )

    def test_strict_json_parser_accepts_valid_and_refuses_invalid(self) -> None:
        valid_pids = {'P1', 'P2', 'P3'}
        cur_pid = 'P2'

        ok_false = '{"is_misplaced": false, "suggested_paragraph": null, "confidence": "high"}'
        self.assertEqual(
            mod.parse_reply(ok_false, valid_pids=valid_pids, candidate_current_pid=cur_pid),
            {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'},
        )
        ok_fenced = '```json\n{"is_misplaced": true, "suggested_paragraph": "P1", "confidence": "medium"}\n```'
        self.assertEqual(
            mod.parse_reply(ok_fenced, valid_pids=valid_pids, candidate_current_pid=cur_pid),
            {'is_misplaced': True, 'suggested_paragraph': 'P1', 'confidence': 'medium'},
        )
        ok_wrapped = 'Answer:\n{"is_misplaced": true, "suggested_paragraph": "P3", "confidence": "low"}'
        self.assertEqual(
            mod.parse_reply(ok_wrapped, valid_pids=valid_pids, candidate_current_pid=cur_pid),
            {'is_misplaced': True, 'suggested_paragraph': 'P3', 'confidence': 'low'},
        )

        bad_cases = [
            None,
            '',
            'not json',
            # extra key
            '{"is_misplaced": false, "suggested_paragraph": null, "confidence": "high", "extra": 1}',
            # missing key
            '{"is_misplaced": false, "suggested_paragraph": null}',
            # suggested_paragraph == candidate_current_pid
            '{"is_misplaced": true, "suggested_paragraph": "P2", "confidence": "high"}',
            # unknown suggested_paragraph
            '{"is_misplaced": true, "suggested_paragraph": "P9", "confidence": "high"}',
            # is_misplaced false with non-null suggested_paragraph
            '{"is_misplaced": false, "suggested_paragraph": "P1", "confidence": "high"}',
            # is_misplaced true with null suggested_paragraph
            '{"is_misplaced": true, "suggested_paragraph": null, "confidence": "high"}',
            # invalid confidence
            '{"is_misplaced": false, "suggested_paragraph": null, "confidence": "certain"}',
            # non-bool is_misplaced
            '{"is_misplaced": 1, "suggested_paragraph": "P1", "confidence": "high"}',
            # ambiguous multiple objects
            '{"is_misplaced": false, "suggested_paragraph": null, "confidence": "high"} {"x": 1}',
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                self.assertIsNone(mod.parse_reply(raw, valid_pids=valid_pids, candidate_current_pid=cur_pid))


class TestValidityBarsArmsAndVerdicts(unittest.TestCase):
    def test_all_five_validity_bars_exact_boundaries(self) -> None:
        ok = mod.compute_verifier_validity(
            syn_total=16, syn_parsed=15, syn_correct=14,
            main_total=724, main_parsed=688,
            rep_total=30, rep_parsed_both=29, rep_agree=25,
        )
        self.assertTrue(ok['valid'])
        self.assertEqual(ok['failed_bars'], [])

        # 1. syn_parsed 14/16
        self.assertIn(
            'synthetic_parsed_below_15_of_16',
            mod.compute_verifier_validity(
                syn_total=16, syn_parsed=14, syn_correct=14,
                main_total=724, main_parsed=688,
                rep_total=30, rep_parsed_both=29, rep_agree=25,
            )['failed_bars'],
        )
        # 2. syn_accuracy 13/16 = 0.8125 < 0.85
        self.assertIn(
            'synthetic_accuracy_below_0.85',
            mod.compute_verifier_validity(
                syn_total=16, syn_parsed=16, syn_correct=13,
                main_total=724, main_parsed=688,
                rep_total=30, rep_parsed_both=29, rep_agree=25,
            )['failed_bars'],
        )
        # 3. main_parsed 687/724 < 0.95 (687/724 = 0.948895...)
        self.assertIn(
            'main_parsed_below_0.95',
            mod.compute_verifier_validity(
                syn_total=16, syn_parsed=16, syn_correct=15,
                main_total=724, main_parsed=687,
                rep_total=30, rep_parsed_both=29, rep_agree=25,
            )['failed_bars'],
        )
        # 4. rep_parsed_both 28/30
        self.assertIn(
            'repeat_parsed_below_29_of_30',
            mod.compute_verifier_validity(
                syn_total=16, syn_parsed=16, syn_correct=15,
                main_total=724, main_parsed=700,
                rep_total=30, rep_parsed_both=28, rep_agree=28,
            )['failed_bars'],
        )
        # 5. rep_agree 24/29 = 0.8275... < 0.85
        self.assertIn(
            'repeat_agreement_below_0.85',
            mod.compute_verifier_validity(
                syn_total=16, syn_parsed=16, syn_correct=15,
                main_total=724, main_parsed=700,
                rep_total=30, rep_parsed_both=29, rep_agree=24,
            )['failed_bars'],
        )

    def test_six_primary_arms_top2_tie_breaking_and_bootstrap_determinism(self) -> None:
        # 2 docs, 2 perturbed sections + 2 clean sections (each has rank 1 and rank 2 candidates -> 8 main items)
        main_items = [
            # sec-p-0 (d0): planted S2 (rank 2), rank 1 is S1
            {'item_id': 'p0-r1', 'section_item_id': 'sec-p-0', 'doc_id': 'd0', 'is_perturbed': True, 'fast_rank': 1, 'candidate_display_sid': 'S1', 'candidate_current_pid': 'P1', 'planted_display_sid': 'S2', 'true_home_pid': 'P2', 'slot_bucket': 'start'},
            {'item_id': 'p0-r2', 'section_item_id': 'sec-p-0', 'doc_id': 'd0', 'is_perturbed': True, 'fast_rank': 2, 'candidate_display_sid': 'S2', 'candidate_current_pid': 'P1', 'planted_display_sid': 'S2', 'true_home_pid': 'P2', 'slot_bucket': 'start'},
            # sec-p-1 (d1): planted S3 (rank 1), rank 2 is S4
            {'item_id': 'p1-r1', 'section_item_id': 'sec-p-1', 'doc_id': 'd1', 'is_perturbed': True, 'fast_rank': 1, 'candidate_display_sid': 'S3', 'candidate_current_pid': 'P2', 'planted_display_sid': 'S3', 'true_home_pid': 'P1', 'slot_bucket': 'end'},
            {'item_id': 'p1-r2', 'section_item_id': 'sec-p-1', 'doc_id': 'd1', 'is_perturbed': True, 'fast_rank': 2, 'candidate_display_sid': 'S4', 'candidate_current_pid': 'P2', 'planted_display_sid': 'S3', 'true_home_pid': 'P1', 'slot_bucket': 'end'},
            # sec-c-0 (d0)
            {'item_id': 'c0-r1', 'section_item_id': 'sec-c-0', 'doc_id': 'd0', 'is_perturbed': False, 'fast_rank': 1, 'candidate_display_sid': 'S1', 'candidate_current_pid': 'P1', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
            {'item_id': 'c0-r2', 'section_item_id': 'sec-c-0', 'doc_id': 'd0', 'is_perturbed': False, 'fast_rank': 2, 'candidate_display_sid': 'S2', 'candidate_current_pid': 'P1', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
            # sec-c-1 (d1)
            {'item_id': 'c1-r1', 'section_item_id': 'sec-c-1', 'doc_id': 'd1', 'is_perturbed': False, 'fast_rank': 1, 'candidate_display_sid': 'S3', 'candidate_current_pid': 'P2', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
            {'item_id': 'c1-r2', 'section_item_id': 'sec-c-1', 'doc_id': 'd1', 'is_perturbed': False, 'fast_rank': 2, 'candidate_display_sid': 'S4', 'candidate_current_pid': 'P2', 'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None},
        ]
        # qwen flags BOTH p0-r1 (low) and p0-r2 (high) -> top2 MUST pick p0-r2 (high > low -> TP!)
        # qwen flags BOTH p1-r1 (high) and p1-r2 (high) -> top2 tie-breaks to rank=1 -> p1-r1 (TP!)
        # qwen flags c0-r2 (medium) -> top1 has 0 FP_clean, top2 has 1 FP_clean
        q_recs = {
            'p0-r1': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P2', 'confidence': 'low'}},
            'p0-r2': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P2', 'confidence': 'high'}},
            'p1-r1': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P1', 'confidence': 'high'}},
            'p1-r2': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P1', 'confidence': 'high'}},
            'c0-r1': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c0-r2': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P2', 'confidence': 'medium'}},
            'c1-r1': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c1-r2': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
        }
        # gemma flags ONLY p0-r2 (medium) and BOTH p1-r1 (low) & p1-r2 (high)
        # Note: for consensus_top2 on sec-p-1, both readers independently flagged BOTH p1-r1 and p1-r2 -> tie-breaks to rank=1 (S3)!
        g_recs = {
            'p0-r1': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
            'p0-r2': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P2', 'confidence': 'medium'}},
            'p1-r1': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P1', 'confidence': 'low'}},
            'p1-r2': {'parsed': {'is_misplaced': True, 'suggested_paragraph': 'P1', 'confidence': 'high'}},
            'c0-r1': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c0-r2': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c1-r1': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
            'c1-r2': {'parsed': {'is_misplaced': False, 'suggested_paragraph': None, 'confidence': 'high'}},
        }
        sections = mod._group_sections_from_main_items(main_items)
        all_docs = ['d0', 'd1']

        # qwen_top1: p0-r1 wrong_sent (FP_wrong=1), p1-r1 TP (TP=1), 0 FP_clean -> R=0.5, P_op=0.5
        qt1 = mod._evaluate_section_arm(sections, mod._reader_section_decisions(sections, q_recs, top_k=1), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=147100)
        qt1_rep = mod._evaluate_section_arm(sections, mod._reader_section_decisions(sections, q_recs, top_k=1), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=147100)
        self.assertEqual(qt1, qt1_rep)
        self.assertEqual(qt1['counts']['tp'], 1)
        self.assertEqual(qt1['counts']['fp_wrong_sent_in_perturbed'], 1)
        self.assertEqual(qt1['counts']['fp_clean'], 0)

        # qwen_top2: p0 -> p0-r2 (high > low, TP), p1 -> p1-r1 (tie-break rank 1, TP), c0 -> c0-r2 (FP_clean=1)
        qt2 = mod._evaluate_section_arm(sections, mod._reader_section_decisions(sections, q_recs, top_k=2), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=147103)
        self.assertEqual(qt2['counts']['tp'], 2)
        self.assertEqual(qt2['counts']['fp_wrong_sent_in_perturbed'], 0)
        self.assertEqual(qt2['counts']['fp_clean'], 1)
        self.assertAlmostEqual(qt2['r_exact']['figure'], 1.0)
        self.assertAlmostEqual(qt2['p_op']['figure'], 2.0 / 3.0)

        # gemma_top2: p0 -> p0-r2 (TP), p1 -> p1-r2 (high > low, FP_wrong=1!), 0 FP_clean
        gt2 = mod._evaluate_section_arm(sections, mod._reader_section_decisions(sections, g_recs, top_k=2), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=147104)
        self.assertEqual(gt2['counts']['tp'], 1)
        self.assertEqual(gt2['counts']['fp_wrong_sent_in_perturbed'], 1)
        self.assertEqual(gt2['counts']['fp_clean'], 0)

        # consensus_top1: only p1-r1 agreed -> TP=1, FP=0
        ct1 = mod._evaluate_section_arm(sections, mod._consensus_section_decisions(sections, q_recs, g_recs, top_k=1), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=147102)
        self.assertEqual(ct1['counts']['tp'], 1)
        self.assertEqual(ct1['counts']['fp_wrong_sent_in_perturbed'], 0)
        self.assertEqual(ct1['counts']['fp_clean'], 0)

        # consensus_top2: p0 agrees on p0-r2 (TP); p1 agrees on BOTH p1-r1 and p1-r2 -> tie-break to rank=1 (p1-r1, TP!)
        ct2 = mod._evaluate_section_arm(sections, mod._consensus_section_decisions(sections, q_recs, g_recs, top_k=2), all_docs=all_docs, bootstrap_draws=100, bootstrap_seed=147105)
        self.assertEqual(ct2['counts']['tp'], 2)
        self.assertEqual(ct2['counts']['fp_wrong_sent_in_perturbed'], 0)
        self.assertEqual(ct2['counts']['fp_clean'], 0)
        self.assertAlmostEqual(ct2['r_exact']['figure'], 1.0)
        self.assertAlmostEqual(ct2['p_op']['figure'], 1.0)

    def test_evaluate_verdicts_all_branches_and_boundaries(self) -> None:
        all_high = {
            arm: {'p_op': 0.95, 'r_exact': 0.95, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.80, 'p_op_ci_lo': 0.80}
            for arm in mod.PRIMARY_ARMS
        }
        # 1. neither_verifier_valid -> not_measured
        v0 = mod.evaluate_verdicts(qwen_valid=False, gemma_valid=False, arms=all_high)
        self.assertEqual(v0['verifier_validity_verdict'], 'neither_verifier_valid')
        self.assertEqual(v0['two_layer_operational_bar_verdict'], 'not_measured')

        # 2. one_verifier_valid -> ignores invalid verifier AND ignores consensus arms
        arms_one = {
            arm: {'p_op': 0.10, 'r_exact': 0.10, 'ff_clean_per_doc': 5.0, 'r_exact_ci_lo': 0.05, 'p_op_ci_lo': 0.05}
            for arm in mod.PRIMARY_ARMS
        }
        arms_one['gemma_top2'] = {'p_op': 0.95, 'r_exact': 0.95, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.80, 'p_op_ci_lo': 0.80}
        arms_one['consensus_top2'] = {'p_op': 0.95, 'r_exact': 0.95, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': 0.80, 'p_op_ci_lo': 0.80}
        v_one_ign = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=False, arms=arms_one)
        self.assertEqual(v_one_ign['verifier_validity_verdict'], 'one_verifier_valid')
        self.assertEqual(v_one_ign['two_layer_operational_bar_verdict'], 'two_layer_insufficient_for_g05')

        # 3. exact G-05 bar boundary on qwen_top2 clears bar
        arms_one['qwen_top2'] = {'p_op': 0.70, 'r_exact': 0.50, 'ff_clean_per_doc': 1.0, 'r_exact_ci_lo': 0.20, 'p_op_ci_lo': 0.40}
        v_clear = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=False, arms=arms_one)
        self.assertEqual(v_clear['two_layer_operational_bar_verdict'], 'two_layer_clears_g05_bar')

        # 4. partial signal strictly > 0.30 and > 0.50
        arms_part = {
            arm: {'p_op': 0.69, 'r_exact': 0.55, 'ff_clean_per_doc': 0.5, 'r_exact_ci_lo': 0.25, 'p_op_ci_lo': 0.45}
            for arm in mod.PRIMARY_ARMS
        }
        arms_part['consensus_top2'] = {'p_op': 0.6999, 'r_exact': 0.4999, 'ff_clean_per_doc': 0.2, 'r_exact_ci_lo': 0.3001, 'p_op_ci_lo': 0.5001}
        v_part = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=True, arms=arms_part)
        self.assertEqual(v_part['verifier_validity_verdict'], 'both_verifiers_valid')
        self.assertEqual(v_part['two_layer_operational_bar_verdict'], 'two_layer_partial_signal')

        # 5. exact 0.30 / 0.50 or NaN fails closed to two_layer_insufficient_for_g05
        arms_part['consensus_top2'] = {'p_op': 0.69, 'r_exact': 0.49, 'ff_clean_per_doc': 0.2, 'r_exact_ci_lo': 0.30, 'p_op_ci_lo': 0.5001}
        arms_part['qwen_top1'] = {'p_op': math.nan, 'r_exact': None, 'ff_clean_per_doc': 0.0, 'r_exact_ci_lo': None, 'p_op_ci_lo': None}
        v_ins = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=True, arms=arms_part)
        self.assertEqual(v_ins['two_layer_operational_bar_verdict'], 'two_layer_insufficient_for_g05')


class TestFreezeIsolationAndStep2Mock(unittest.TestCase):
    def test_freeze_verify_blindness_mutation_extra_files_and_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            at = _make_synthetic_store(tmp)
            res = mod.freeze(at)
            self.assertTrue(res['ok'])
            self.assertEqual(res['files'], ['freeze.json'])
            self.assertEqual(res['isolation']['test_half_overlap'], 0)
            self.assertEqual(res['isolation']['discovery_overlap'], 0)
            self.assertEqual(res['isolation']['mv33_overlap'], 0)
            # 4 docs * 2 sections = 8 perturbed + 8 clean -> 16 perturbed candidates + 16 clean candidates = 32 main
            self.assertEqual(res['counts']['main_perturbed_candidates'], 16)
            self.assertEqual(res['counts']['main_clean_candidates'], 16)
            self.assertEqual(res['counts']['main_total'], 32)
            self.assertEqual(res['counts']['repeat_items'], 4)
            self.assertEqual(res['counts']['synthetic_cases'], 16)
            self.assertEqual(res['counts']['total_calls_per_reader'], 52)
            # Strict Step 1 blindness: zero ceiling/hit keys in freeze output or freeze.json
            frz_text = (at.out / 'freeze.json').read_text(encoding='utf-8')
            self.assertNotIn('recall_ceiling', frz_text)
            self.assertNotIn('top1_hits', frz_text)
            self.assertNotIn('top2_hits', frz_text)
            self.assertNotIn('recall_ceiling', json.dumps(res))

            vf = mod.verify_freeze(at)
            self.assertTrue(vf['ok'])
            self.assertEqual(vf['files'], ['freeze.json'])

            # Extra file refused without allow_step2
            extra = at.out / 'qwen_reads.jsonl'
            extra.write_text('', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at, allow_step2=False)
            self.assertTrue(mod.verify_freeze(at, allow_step2=True)['ok'])

            # Rogue file refused even with allow_step2
            bogus = at.out / 'rogue.txt'
            bogus.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at, allow_step2=True)
            bogus.unlink()
            extra.unlink()

            # Mutating pinned input fails verify_freeze
            orig_bytes = at.mv145_results.read_bytes()
            at.mv145_results.write_text('{"row": "MUTATED"}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at)
            at.mv145_results.write_bytes(orig_bytes)
            self.assertTrue(mod.verify_freeze(at)['ok'])

        for kind in ('test_half', 'discovery', 'mv33'):
            with self.subTest(overlap_kind=kind):
                with tempfile.TemporaryDirectory() as td2:
                    at_bad = _make_synthetic_store(Path(td2), overlap_kind=kind)
                    with self.assertRaises(SystemExit):
                        mod.freeze(at_bad)

    def test_mock_read_qwen_read_gemma_resume_and_score(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            at = _make_synthetic_store(tmp)
            mod.freeze(at)
            frz = json.loads((at.out / 'freeze.json').read_text(encoding='utf-8'))

            # Lookup by (display_text, candidate_display_sid)
            lookup: dict[tuple[str, str], dict] = {}
            for c in frz['synthetic_cases']:
                lookup[(c['display_text'], c['candidate_display_sid'])] = c
            for item in frz['main_items']:
                lookup[(item['display_text'], item['candidate_display_sid'])] = item

            def _oracle_responder(model: str, prompt: str, call_n: int) -> str:
                for (disp, cand_sid), meta in lookup.items():
                    if disp in prompt and f'Candidate sentence to evaluate: {cand_sid} ' in prompt:
                        if meta['is_perturbed'] and meta['candidate_display_sid'] == meta['planted_display_sid']:
                            return json.dumps({
                                'is_misplaced': True,
                                'suggested_paragraph': meta['true_home_pid'],
                                'confidence': 'high',
                            })
                        return json.dumps({
                            'is_misplaced': False,
                            'suggested_paragraph': None,
                            'confidence': 'high',
                        })
                raise AssertionError('unmatched prompt')

            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease-147'}, clear=False):
                # Wrong model refused
                with self.assertRaises(SystemExit):
                    mod.read_reader(at, 'qwen', model='c2.gemma-26b', client=_MockClient(_oracle_responder), pause=0.0)

                c_qwen = _MockClient(_oracle_responder)
                r1 = mod.read_reader(at, 'qwen', model=mod.MODELS['qwen'], client=c_qwen, pause=0.0)
                self.assertEqual(r1['new'], 52)
                # Idempotent resume
                c_qwen2 = _MockClient(_oracle_responder)
                r2 = mod.read_reader(at, 'qwen', model=mod.MODELS['qwen'], client=c_qwen2, pause=0.0)
                self.assertEqual(r2['new'], 0)
                self.assertEqual(len(c_qwen2.calls), 0)

                c_gemma = _MockClient(_oracle_responder)
                mod.read_reader(at, 'gemma', model=mod.MODELS['gemma'], client=c_gemma, pause=0.0)

            scored = mod.score(at, bootstrap_draws=100)
            self.assertEqual(scored['verdicts']['verifier_validity_verdict'], 'both_verifiers_valid')
            self.assertEqual(set(scored['arms'].keys()), set(mod.PRIMARY_ARMS))
            self.assertIn('fast_proposer_ceiling', scored['descriptive_diagnostics'])
            self.assertIn('conditional_verifier_metrics', scored['descriptive_diagnostics'])
            self.assertTrue((at.out / 'results.json').is_file())
            self.assertTrue(mod.verify_freeze(at, allow_step2=True)['ok'])


if __name__ == '__main__':
    unittest.main()
