"""Unit tests for MV-149 (D-183): Stage-1 two-layer (MV-148 top-4 fast-propose + graded 0-10
local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check.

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
from experiments import d181_mv147_two_layer_placement_verify as mv147
from experiments import d182_mv148_local_coherence_proposer as mv148
from experiments import d183_mv149_graded_two_layer_verify as mod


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
    overlap_kind: str | None = None,
    bge_dim: int = 8,
    short_section: bool = False,
) -> mod.At:
    """Create a minimal synthetic Public OOD-01 + MV-146/147/148 + isolation fixture store."""
    sections_rows: list[dict] = []
    table_pub_rows: list[dict] = []
    role_a = mv145.ROLE_CLASSES[0]
    rng = np.random.default_rng(149999)

    sent_ids_bge: list[str] = []
    bge_vecs: list[np.ndarray] = []
    role_probs_list: list[np.ndarray] = []
    mark_probs_dict: dict[str, list[np.ndarray]] = {m: [] for m in mv145.MARKS}

    for d_idx in range(n_docs):
        doc_id = f'pub_doc_{d_idx:02d}'
        source = 'arxiv' if d_idx % 2 == 0 else 'gutenberg'
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            if short_section and d_idx == 0 and s_idx == 0:
                # 3 eligible sentences total (< 4 -> tests k = min(4, n_eligible))
                paras = [
                    {
                        'frame': [
                            f'Doc {d_idx} section {s_idx} short alpha first sentence.',
                            f'Doc {d_idx} section {s_idx} short alpha second sentence.',
                        ]
                    },
                    {
                        'frame': [
                            f'Doc {d_idx} section {s_idx} short beta first sentence.',
                        ]
                    },
                ]
            else:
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
    mv148_res_path = tmp / 'moves' / 'mv148-r313' / 'results.json'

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
            }
        },
    })
    _write_json(mv148_res_path, {
        'row': 'MV-148',
        'gate': mv148.GATE,
        'splits': {
            'public_ood': {
                'frozen_transfer_fits': {
                    'fast_local_coherence_logistic': {
                        'selected_C': 1.0,
                        'mean': [0.0, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.5],
                        'std': [0.2, 0.2, 1.0, 0.2, 0.2, 0.2, 1.0, 0.2, 0.2, 0.2],
                        'b': -1.0,
                        'w': [1.5, -0.5, 0.8, 0.6, -0.2, -0.9, -0.5, 0.7, 1.1, -0.3],
                        'tau_r50': 0.0,
                        'tau_1ff': 1.0,
                    },
                },
            }
        },
    })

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
    mv147_dir = tmp / 'moves' / 'mv147-r313'
    mv147_dir.mkdir(parents=True, exist_ok=True)
    if overlap_kind is None:
        mv146.freeze(mv146_at)
        mv147_at = mv147.At(
            out=mv147_dir,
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
        mv147.freeze(mv147_at)
        # Create minimal synthetic MV-147 qwen_reads.jsonl & results.json where qwen flags first 2 planted intruders
        m147_frz = json.loads((mv147_dir / 'freeze.json').read_text(encoding='utf-8'))
        q_lines: list[dict] = []
        tp_target = 0
        flagged_secs: set[str] = set()
        for it in m147_frz['main_items']:
            if (
                it['is_perturbed']
                and it['candidate_display_sid'] == it['planted_display_sid']
                and it['section_item_id'] not in flagged_secs
                and tp_target < 2
            ):
                flagged_secs.add(it['section_item_id'])
                tp_target += 1
                parsed = {
                    'is_misplaced': True,
                    'suggested_paragraph': it['true_home_pid'],
                    'confidence': 'high',
                }
            else:
                parsed = {
                    'is_misplaced': False,
                    'suggested_paragraph': None,
                    'confidence': 'high',
                }
            q_lines.append({
                'type': 'record',
                'stage': 'main',
                'item_id': it['item_id'],
                'reader': 'qwen',
                'model': mod.MODELS['qwen'],
                'status': 'ok',
                'parsed': parsed,
            })
        _write_jsonl(mv147_dir / 'qwen_reads.jsonl', q_lines)
        n_pert_m147 = m147_frz['counts']['main_perturbed_sections']
        _write_json(mv147_dir / 'results.json', {
            'row': 'MV-147',
            'gate': mv147.GATE,
            'arms': {
                'qwen_top2': {
                    'counts': {'tp': tp_target, 'n_perturbed': n_pert_m147},
                    'r_exact': {'figure': tp_target / n_pert_m147 if n_pert_m147 else 0.0},
                }
            },
        })
    else:
        _write_json(mv146_at.out / 'freeze.json', {
            'row': 'MV-146',
            'gate': 'd180_mv146_slow_placement_flagging',
            'main_items': [],
            'repeat_items': [],
        })
        _write_json(mv147_dir / 'freeze.json', {'row': 'MV-147', 'main_items': []})
        _write_jsonl(mv147_dir / 'qwen_reads.jsonl', [])
        _write_json(mv147_dir / 'results.json', {'row': 'MV-147', 'arms': {'qwen_top2': {'counts': {'tp': 0}}}})

    return mod.At(
        out=tmp / 'moves' / 'mv149-r313',
        mv146_freeze=mv146_at.out / 'freeze.json',
        mv148_results=mv148_res_path,
        mv147_freeze=mv147_dir / 'freeze.json',
        mv147_qwen_reads=mv147_dir / 'qwen_reads.jsonl',
        mv147_results=mv147_dir / 'results.json',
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


class TestFastTop4Selection(unittest.TestCase):
    def test_top4_selection_and_deterministic_tie_breaking(self) -> None:
        # 2 paragraphs, 3 sentences each (6 eligible total); identical vectors -> tie-break by display_sent_idx (0, 1, 2, 3)
        u = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        paras_by_pid = {
            0: [
                {'doc': 'd0', 'display_sent_idx': 0, 'display_sid': 'S1', 'display_pid': 'P1', 'is_intruder': 0,
                 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
                {'doc': 'd0', 'display_sent_idx': 1, 'display_sid': 'S2', 'display_pid': 'P1', 'is_intruder': 0,
                 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
                {'doc': 'd0', 'display_sent_idx': 2, 'display_sid': 'S3', 'display_pid': 'P1', 'is_intruder': 0,
                 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
            ],
            1: [
                {'doc': 'd0', 'display_sent_idx': 3, 'display_sid': 'S4', 'display_pid': 'P2', 'is_intruder': 0,
                 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
                {'doc': 'd0', 'display_sent_idx': 4, 'display_sid': 'S5', 'display_pid': 'P2', 'is_intruder': 0,
                 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
                {'doc': 'd0', 'display_sent_idx': 5, 'display_sid': 'S6', 'display_pid': 'P2', 'is_intruder': 0,
                 'vectors': {'bge_centered': u, 'roles_plus_marks': u}},
            ],
        }
        fit = {
            'mean': [0.0] * 10,
            'std': [1.0] * 10,
            'b': 0.0,
            'w': [1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0],
        }
        top4 = mod.select_top4_fast_candidates(paras_by_pid, fit)
        self.assertEqual(len(top4), 4)
        self.assertEqual([c['fast_rank'] for c in top4], [1, 2, 3, 4])
        self.assertEqual([c['display_sid'] for c in top4], ['S1', 'S2', 'S3', 'S4'])

    def test_top4_caps_at_n_eligible_when_fewer_than_4(self) -> None:
        # 2 paragraphs with 2 + 1 = 3 eligible sentences -> k = min(4, 3) = 3
        u1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        u2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        paras_by_pid = {
            0: [
                {'doc': 'd0', 'display_sent_idx': 0, 'display_sid': 'S1', 'display_pid': 'P1', 'is_intruder': 0,
                 'vectors': {'bge_centered': u1, 'roles_plus_marks': u1}},
                {'doc': 'd0', 'display_sent_idx': 1, 'display_sid': 'S2', 'display_pid': 'P1', 'is_intruder': 0,
                 'vectors': {'bge_centered': u2, 'roles_plus_marks': u2}},
            ],
            1: [
                {'doc': 'd0', 'display_sent_idx': 2, 'display_sid': 'S3', 'display_pid': 'P2', 'is_intruder': 0,
                 'vectors': {'bge_centered': u2, 'roles_plus_marks': u2}},
            ],
        }
        fit = {
            'mean': [0.0] * 10,
            'std': [1.0] * 10,
            'b': 0.0,
            'w': [2.0, -1.0, 1.0, 1.0, -0.5, -1.0, -0.5, 0.5, 1.0, -0.5],
        }
        top_k = mod.select_top4_fast_candidates(paras_by_pid, fit)
        self.assertEqual(len(top_k), 3)
        self.assertEqual([c['fast_rank'] for c in top_k], [1, 2, 3])
        # S2 is clearly mismatched with P1 (matches P2), so it should be rank 1
        self.assertEqual(top_k[0]['display_sid'], 'S2')


class TestGradedParserAndPrompt(unittest.TestCase):
    def test_parse_valid_clean_and_misplaced(self) -> None:
        p_clean = mod.parse_reply(
            '{"misplacement_score": 2, "target_paragraph": null, "reason": "Fits current paragraph."}',
            valid_pids={'P1', 'P2', 'P3'},
            candidate_current_pid='P1',
        )
        self.assertEqual(p_clean, {
            'misplacement_score': 2,
            'target_paragraph': None,
            'reason': 'Fits current paragraph.',
        })

        p_boundary_clean = mod.parse_reply(
            '```json\n{"misplacement_score": 5, "target_paragraph": null, "reason": "Ambiguous but acceptable."}\n```',
            valid_pids={'P1', 'P2'},
            candidate_current_pid='P1',
        )
        self.assertIsNotNone(p_boundary_clean)
        self.assertEqual(p_boundary_clean['misplacement_score'], 5)

        p_mis = mod.parse_reply(
            'Result: {"misplacement_score": 6, "target_paragraph": "P2", "reason": "Matches P2 topic."}',
            valid_pids={'P1', 'P2', 'P3'},
            candidate_current_pid='P1',
        )
        self.assertEqual(p_mis, {
            'misplacement_score': 6,
            'target_paragraph': 'P2',
            'reason': 'Matches P2 topic.',
        })

        p_max = mod.parse_reply(
            '{"misplacement_score": 10, "target_paragraph": "P3", "reason": "Clear intruder."}',
            valid_pids={'P1', 'P2', 'P3'},
            candidate_current_pid='P2',
        )
        self.assertIsNotNone(p_max)
        self.assertEqual(p_max['misplacement_score'], 10)

    def test_parse_rejects_bools_floats_range_and_inconsistent_target(self) -> None:
        bad_cases = [
            # bool instead of int
            '{"misplacement_score": true, "target_paragraph": null, "reason": "x"}',
            '{"misplacement_score": false, "target_paragraph": null, "reason": "x"}',
            # float instead of int
            '{"misplacement_score": 6.0, "target_paragraph": "P2", "reason": "x"}',
            '{"misplacement_score": 5.5, "target_paragraph": null, "reason": "x"}',
            # string instead of int
            '{"misplacement_score": "7", "target_paragraph": "P2", "reason": "x"}',
            # out of range
            '{"misplacement_score": -1, "target_paragraph": null, "reason": "x"}',
            '{"misplacement_score": 11, "target_paragraph": "P2", "reason": "x"}',
            # score >= 6 with null target
            '{"misplacement_score": 6, "target_paragraph": null, "reason": "x"}',
            # score <= 5 with non-null target
            '{"misplacement_score": 5, "target_paragraph": "P2", "reason": "x"}',
            # target == current paragraph
            '{"misplacement_score": 8, "target_paragraph": "P1", "reason": "x"}',
            # unknown target paragraph
            '{"misplacement_score": 8, "target_paragraph": "P9", "reason": "x"}',
            # empty reason
            '{"misplacement_score": 2, "target_paragraph": null, "reason": "   "}',
            # extra key
            '{"misplacement_score": 2, "target_paragraph": null, "reason": "ok", "extra": 1}',
            # missing key
            '{"misplacement_score": 2, "target_paragraph": null}',
            # multiple JSON objects
            '{"misplacement_score": 2, "target_paragraph": null, "reason": "a"} {"misplacement_score": 3, "target_paragraph": null, "reason": "b"}',
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                self.assertIsNone(
                    mod.parse_reply(raw, valid_pids={'P1', 'P2'}, candidate_current_pid='P1')
                )

    def test_prompt_refuses_non_public_source(self) -> None:
        with self.assertRaises(SystemExit):
            mod.build_prompt(
                heading='H',
                display_text='P1\nS1: Hello.',
                candidate_display_sid='S1',
                candidate_current_pid='P1',
                candidate_sentence_text='Hello.',
                source='private_discovery',
            )


class TestValidityAndVerdicts(unittest.TestCase):
    def test_all_5_validity_bars(self) -> None:
        # Exact passing edge
        v_ok = mod.compute_verifier_validity(
            syn_total=16, syn_correct=14,           # 14/16 = 0.875 >= 0.85
            main_total=100, main_parsed=98,         # 0.98 >= 0.98
            rep_total=30, rep_parsed_both=27,       # 27/30 = 0.90 >= 0.90
            rep_agree_bin=23, rep_within_2=23,      # 23/27 = 0.8518... >= 0.85
            unmapped_ids=0,
        )
        self.assertTrue(v_ok['valid'])
        self.assertEqual(v_ok['failed_bars'], [])

        # Fail parse_rate (< 0.98)
        v1 = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16, main_total=100, main_parsed=97,
            rep_total=30, rep_parsed_both=30, rep_agree_bin=30, rep_within_2=30, unmapped_ids=0,
        )
        self.assertFalse(v1['valid'])
        self.assertIn('main_parse_rate_below_0.98', v1['failed_bars'])

        # Fail synthetic_accuracy (< 0.85: 13/16 = 0.8125)
        v2 = mod.compute_verifier_validity(
            syn_total=16, syn_correct=13, main_total=100, main_parsed=100,
            rep_total=30, rep_parsed_both=30, rep_agree_bin=30, rep_within_2=30, unmapped_ids=0,
        )
        self.assertFalse(v2['valid'])
        self.assertIn('synthetic_accuracy_below_0.85', v2['failed_bars'])

        # Fail repeat_answered_twice (< 0.90: 26/30)
        v3 = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16, main_total=100, main_parsed=100,
            rep_total=30, rep_parsed_both=26, rep_agree_bin=26, rep_within_2=26, unmapped_ids=0,
        )
        self.assertFalse(v3['valid'])
        self.assertIn('repeat_answered_twice_below_0.90', v3['failed_bars'])

        # Fail repeat binary agreement (< 0.85: 25/30 = 0.8333)
        v4 = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16, main_total=100, main_parsed=100,
            rep_total=30, rep_parsed_both=30, rep_agree_bin=25, rep_within_2=30, unmapped_ids=0,
        )
        self.assertFalse(v4['valid'])
        self.assertIn('repeat_binary_agreement_below_0.85', v4['failed_bars'])

        # Fail repeat |Δ_score| <= 2 (< 0.85: 25/30)
        v5 = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16, main_total=100, main_parsed=100,
            rep_total=30, rep_parsed_both=30, rep_agree_bin=30, rep_within_2=25, unmapped_ids=0,
        )
        self.assertFalse(v5['valid'])
        self.assertIn('repeat_score_within_2_below_0.85', v5['failed_bars'])

        # Fail zero_unmapped_ids
        v6 = mod.compute_verifier_validity(
            syn_total=16, syn_correct=16, main_total=100, main_parsed=100,
            rep_total=30, rep_parsed_both=30, rep_agree_bin=30, rep_within_2=30, unmapped_ids=1,
        )
        self.assertFalse(v6['valid'])
        self.assertIn('unmapped_ids_nonzero', v6['failed_bars'])

    def test_verdict_boundaries_in_order(self) -> None:
        base_arm = {
            'p_op': 0.50, 'r_exact': 0.20, 'ff_clean_per_doc': 0.50, 'delta_r_exact_ci_lo': -0.05,
        }
        all_base = {name: dict(base_arm) for name in mod.PRIMARY_ARMS}

        # 1. neither_verifier_valid -> not_measured
        v = mod.evaluate_verdicts(qwen_valid=False, gemma_valid=False, arms=all_base)
        self.assertEqual(v, {
            'verifier_validity_verdict': 'neither_verifier_valid',
            'two_layer_graded_operational_verdict': 'not_measured',
        })

        # 2. Invalid verifier's arm clearing G-05 must NOT count when only qwen is valid
        arms_gemma_clears = dict(all_base)
        arms_gemma_clears['gemma_top4_argmax_fixed_ge6'] = {
            'p_op': 0.80, 'r_exact': 0.60, 'ff_clean_per_doc': 0.20, 'delta_r_exact_ci_lo': 0.20,
        }
        v = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=False, arms=arms_gemma_clears)
        self.assertEqual(v['verifier_validity_verdict'], 'one_verifier_valid')
        self.assertEqual(v['two_layer_graded_operational_verdict'], 'graded_two_layer_insufficient_for_g05')

        # 3. Valid primary arm clears G-05 bar exactly at boundary
        arms_clear = dict(all_base)
        arms_clear['mean_top4_argmax_tau_oof'] = {
            'p_op': 0.70, 'r_exact': 0.50, 'ff_clean_per_doc': 1.0, 'delta_r_exact_ci_lo': 0.0,
        }
        v = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=True, arms=arms_clear)
        self.assertEqual(v['verifier_validity_verdict'], 'both_verifiers_valid')
        self.assertEqual(v['two_layer_graded_operational_verdict'], 'graded_two_layer_clears_g05_bar')

        # 4. Improves over MV-147 (not clears, P_op >= 0.70, FF <= 1.0, R_exact >= 0.35, delta CI lo > 0.0)
        arms_imp = dict(all_base)
        arms_imp['qwen_top4_argmax_fixed_ge6'] = {
            'p_op': 0.70, 'r_exact': 0.35, 'ff_clean_per_doc': 1.0, 'delta_r_exact_ci_lo': 0.001,
        }
        v = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=False, arms=arms_imp)
        self.assertEqual(v['two_layer_graded_operational_verdict'], 'graded_two_layer_improves_over_mv147')

        # 5. delta_r_exact_ci_lo == 0.0 does NOT satisfy > 0.0 -> insufficient
        arms_edge = dict(all_base)
        arms_edge['qwen_top4_argmax_fixed_ge6'] = {
            'p_op': 0.75, 'r_exact': 0.45, 'ff_clean_per_doc': 0.5, 'delta_r_exact_ci_lo': 0.0,
        }
        v = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=True, arms=arms_edge)
        self.assertEqual(v['two_layer_graded_operational_verdict'], 'graded_two_layer_insufficient_for_g05')

        # 6. NaN / None fails closed
        arms_nan = dict(all_base)
        arms_nan['qwen_top4_argmax_fixed_ge6'] = {
            'p_op': math.nan, 'r_exact': 0.60, 'ff_clean_per_doc': 0.1, 'delta_r_exact_ci_lo': 0.1,
        }
        v = mod.evaluate_verdicts(qwen_valid=True, gemma_valid=True, arms=arms_nan)
        self.assertEqual(v['two_layer_graded_operational_verdict'], 'graded_two_layer_insufficient_for_g05')


class TestSectionArgmaxOOFAndPairedDelta(unittest.TestCase):
    def test_section_argmax_tie_break_and_mean(self) -> None:
        sections = [
            {
                'section_item_id': 'sec-p-000',
                'doc_id': 'd0',
                'is_perturbed': True,
                'planted_display_sid': 'S2',
                'true_home_pid': 'P1',
                'slot_bucket': 'middle',
                'candidates': [
                    {'item_id': 'i1', 'fast_rank': 1, 'candidate_display_sid': 'S1'},
                    {'item_id': 'i2', 'fast_rank': 2, 'candidate_display_sid': 'S2'},
                    {'item_id': 'i3', 'fast_rank': 3, 'candidate_display_sid': 'S3'},
                ],
            },
        ]
        # Tie at score 8 between rank 1 and rank 2 -> rank 1 wins
        q_recs = {
            'i1': {'parsed': {'misplacement_score': 8, 'target_paragraph': 'P2', 'reason': 'r'}},
            'i2': {'parsed': {'misplacement_score': 8, 'target_paragraph': 'P1', 'reason': 'r'}},
            'i3': {'parsed': {'misplacement_score': 3, 'target_paragraph': None, 'reason': 'r'}},
        }
        # Gemma scores i2 higher -> mean scores: i1=6.0, i2=8.5, i3=2.0 -> i2 wins for mean!
        g_recs = {
            'i1': {'parsed': {'misplacement_score': 4, 'target_paragraph': None, 'reason': 'r'}},
            'i2': {'parsed': {'misplacement_score': 9, 'target_paragraph': 'P1', 'reason': 'r'}},
            'i3': {'parsed': {'misplacement_score': 1, 'target_paragraph': None, 'reason': 'r'}},
        }
        q_argmax = mod._section_argmax_candidates(sections, q_recs)
        self.assertEqual(q_argmax['sec-p-000']['candidate_display_sid'], 'S1')
        self.assertEqual(q_argmax['sec-p-000']['score'], 8.0)

        m_argmax = mod._section_mean_argmax_candidates(sections, q_recs, g_recs)
        self.assertEqual(m_argmax['sec-p-000']['candidate_display_sid'], 'S2')
        self.assertEqual(m_argmax['sec-p-000']['score'], 8.5)
        self.assertEqual(m_argmax['sec-p-000']['target_paragraph'], 'P1')

    def test_nested_oof_tau_calibration_and_paired_delta(self) -> None:
        # 5 docs, each has 1 perturbed section (true intruder scores 7.0) and 1 clean section (max score 4.0)
        docs = [f'd{i}' for i in range(5)]
        sections: list[dict] = []
        argmax_map: dict[str, dict | None] = {}
        for i, d in enumerate(docs):
            p_sid = f'sec-p-{i:03d}'
            c_sid = f'sec-c-{i:03d}'
            sections.append({
                'section_item_id': p_sid, 'doc_id': d, 'is_perturbed': True,
                'planted_display_sid': 'S2', 'true_home_pid': 'P1', 'slot_bucket': 'middle',
                'candidates': [{'item_id': f'ip-{i}', 'fast_rank': 1, 'candidate_display_sid': 'S2'}],
            })
            sections.append({
                'section_item_id': c_sid, 'doc_id': d, 'is_perturbed': False,
                'planted_display_sid': None, 'true_home_pid': None, 'slot_bucket': None,
                'candidates': [{'item_id': f'ic-{i}', 'fast_rank': 1, 'candidate_display_sid': 'S1'}],
            })
            argmax_map[p_sid] = {'score': 7.0, 'candidate_display_sid': 'S2', 'target_paragraph': 'P1', 'fast_rank': 1}
            argmax_map[c_sid] = {'score': 4.0, 'candidate_display_sid': 'S1', 'target_paragraph': None, 'fast_rank': 1}

        fold_map = mod._assign_doc_folds(docs, n_folds=5, seed=mod.FOLD_SEED)
        self.assertEqual(set(fold_map.values()), {0, 1, 2, 3, 4})

        decisions_oof, tau_by_fold = mod._calibrate_oof_decisions(sections, argmax_map, docs, fold_map)
        self.assertEqual(len(tau_by_fold), 5)
        for t in tau_by_fold.values():
            self.assertGreater(t, 4.0)
            self.assertLessEqual(t, 7.0)

        # All 5 perturbed flagged, 0 clean flagged -> R_exact = 1.0, P_op = 1.0, FF_clean = 0.0
        # Against MV-147 baseline with TP = 1/5 = 0.2 -> delta_R_exact = +0.8, CI lo > 0
        mv147_tp_doc = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        arm = mod._evaluate_section_arm(
            sections,
            decisions_oof,
            argmax_map=argmax_map,
            all_docs=docs,
            bootstrap_draws=200,
            bootstrap_seed=mod.BOOT_SEED_QWEN_OOF,
            mv147_tp_doc=mv147_tp_doc,
        )
        self.assertEqual(arm['counts']['tp'], 5)
        self.assertEqual(arm['counts']['fp_clean'], 0)
        self.assertAlmostEqual(arm['r_exact']['figure'], 1.0)
        self.assertAlmostEqual(arm['p_op']['figure'], 1.0)
        self.assertAlmostEqual(arm['delta_r_exact_vs_mv147_qwen_top2']['figure'], 0.8)
        self.assertGreater(arm['delta_r_exact_vs_mv147_qwen_top2']['ci_lo'], 0.0)


class TestFreezeVerifyReadScoreEndToEnd(unittest.TestCase):
    def test_freeze_verify_mutation_and_extra_file_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=5, short_section=False)
            frz_res = mod.freeze(at)
            self.assertTrue(frz_res['ok'])
            self.assertEqual(frz_res['files'], ['freeze.json'])
            self.assertEqual(frz_res['llm_calls_made'], 0)
            self.assertFalse(frz_res['step2_run'])
            # 10 eligible sections x 4 candidates = 40 per kind, 80 main total
            self.assertEqual(frz_res['counts']['main_perturbed_candidates'], 40)
            self.assertEqual(frz_res['counts']['main_clean_candidates'], 40)
            self.assertEqual(frz_res['counts']['main_total'], 80)
            self.assertEqual(frz_res['counts']['sections_with_fewer_than_4_candidates'], 0)
            self.assertEqual(frz_res['counts']['synthetic_cases'], 16)
            self.assertEqual(frz_res['counts']['repeat_items'], 4)

            # Verify no proposer ceiling/hit numbers leaked into freeze.json
            frz_text = (at.out / 'freeze.json').read_text(encoding='utf-8')
            self.assertNotIn('recall_ceiling', frz_text)
            self.assertNotIn('top4_hits', frz_text)

            vf = mod.verify_freeze(at)
            self.assertTrue(vf['ok'])

            # Extra unexpected file must be refused
            extra = at.out / 'rogue.txt'
            extra.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at)
            extra.unlink()

            # Mutated input file must be refused
            orig = at.mv148_results.read_text(encoding='utf-8')
            at.mv148_results.write_text(orig + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(at)
            at.mv148_results.write_text(orig, encoding='utf-8')
            self.assertTrue(mod.verify_freeze(at)['ok'])

    def test_overlap_refusals(self) -> None:
        for kind in ('test_half', 'discovery', 'mv33'):
            with self.subTest(overlap=kind), tempfile.TemporaryDirectory() as td:
                at = _make_synthetic_store(Path(td), n_docs=5, overlap_kind=kind)
                with self.assertRaises(SystemExit):
                    mod.freeze(at)

    def test_mock_step2_read_and_score_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_store(Path(td), n_docs=5)
            mod.freeze(at)
            frz = json.loads((at.out / 'freeze.json').read_text(encoding='utf-8'))

            # Build a deterministic mock responder that gives accurate graded scores
            syn_by_prompt_snip = {
                c['candidate_sentence_text']: c for c in frz['synthetic_cases']
            }
            main_by_key = {
                (it['heading'], it['candidate_display_sid'], it['candidate_sentence_text']): it
                for it in frz['main_items']
            }

            def _responder(model: str, prompt: str, call_idx: int) -> str:
                for txt, c in syn_by_prompt_snip.items():
                    if f'"{txt}"' in prompt:
                        if c['is_perturbed']:
                            return json.dumps({
                                'misplacement_score': 9,
                                'target_paragraph': c['true_home_pid'],
                                'reason': 'Synthetic intruder.',
                            })
                        return json.dumps({
                            'misplacement_score': 1,
                            'target_paragraph': None,
                            'reason': 'Synthetic clean.',
                        })
                for (heading, csid, ctxt), it in main_by_key.items():
                    if (
                        f'Section heading: {heading}' in prompt
                        and f'Candidate sentence to evaluate: {csid} ' in prompt
                        and f'"{ctxt}"' in prompt
                    ):
                        if it['is_perturbed'] and it['candidate_display_sid'] == it['planted_display_sid']:
                            sc = 8 if 'qwen' in model else 9
                            return json.dumps({
                                'misplacement_score': sc,
                                'target_paragraph': it['true_home_pid'],
                                'reason': 'Belongs in home paragraph.',
                            })
                        return json.dumps({
                            'misplacement_score': 2,
                            'target_paragraph': None,
                            'reason': 'Fits paragraph.',
                        })
                return json.dumps({'misplacement_score': 1, 'target_paragraph': None, 'reason': 'Fallback.'})

            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease-149', 'LLAMASWAP_URL': 'http://127.0.0.1:9'}):
                rq = mod.read_reader(at, 'qwen', model=mod.MODELS['qwen'], client=_MockClient(_responder), pause=0.0)
                rg = mod.read_reader(at, 'gemma', model=mod.MODELS['gemma'], client=_MockClient(_responder), pause=0.0)
            self.assertTrue(rq['ok'])
            self.assertTrue(rg['ok'])
            self.assertEqual(rq['total_parsed'], frz['counts']['total_calls_per_reader'])
            self.assertEqual(rg['total_parsed'], frz['counts']['total_calls_per_reader'])

            res = mod.score(at, bootstrap_draws=100)
            self.assertEqual(res['verdicts']['verifier_validity_verdict'], 'both_verifiers_valid')
            self.assertTrue(res['validity']['qwen']['valid'])
            self.assertTrue(res['validity']['gemma']['valid'])
            self.assertEqual(res['mv147_baseline']['qwen_top2_tp'], 2)
            for arm_name in mod.PRIMARY_ARMS:
                self.assertIn(arm_name, res['arms'])
                self.assertIn('delta_r_exact_vs_mv147_qwen_top2', res['arms'][arm_name])
                self.assertIn('pr_auc', res['arms'][arm_name])
                self.assertIn('roc_auc', res['arms'][arm_name])
            self.assertIn('score_histograms', res['descriptive_diagnostics'])
            self.assertIn('fast_proposer_ceiling', res['descriptive_diagnostics'])
            self.assertTrue(mod.verify_freeze(at, allow_step2=True)['ok'])


if __name__ == '__main__':
    unittest.main()
