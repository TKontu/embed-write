"""Tests for MV-118 Step 1: D-112 G-07.3 Section-Context & Length-Debiased Fine-Tuned MV-84-Init
ModernBERT-large Unsupported-Claim & Evidence-Ablation Rescue (100% synthetic offline).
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

from experiments import d112_g07_sec_context_unsupported_rescue as mod
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import move_tagger_multi as mtm


ROLES_9 = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
    'other',
]

MARKS_9 = [
    'cites_source',
    'quantified',
    'hedged',
    'normative',
    'causal',
    'novelty_claim',
    'first_person',
    'contrastive',
    'example',
]


def _write_dummy_upstream(root: Path, *, with_symlink: bool = True) -> dict[str, Path]:
    """Create unparseable raw-byte upstream files to verify strict Step-1 blindness."""
    mv84 = root / 'mv84'
    mv94 = root / 'mv94'
    mv103_dir = root / 'mv103'
    mv104_dir = root / 'mv104'
    mv114_dir = root / 'mv114'
    units_dir = root / 'v3_units'
    model_dir = root / 'modernbert_large'
    real_blob_dir = root / 'blobs'
    for d in (mv84, mv94, mv103_dir, mv104_dir, mv114_dir, units_dir, model_dir, real_blob_dir):
        d.mkdir(parents=True, exist_ok=True)

    for fname in mod.MV84_PINNED_FILES:
        p = mv84 / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'UNPARSEABLE_RAW_MV84_{fname}'.encode('utf-8'))
    for fname in mod.MV94_PINNED_FILES:
        (mv94 / fname).write_bytes(f'UNPARSEABLE_RAW_MV94_{fname}'.encode('utf-8'))
    for fname in mod.MV103_PINNED_FILES:
        (mv103_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV103_{fname}'.encode('utf-8'))
    for fname in mod.MV104_PINNED_FILES:
        (mv104_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV104_{fname}'.encode('utf-8'))
    for fname in mod.MV114_PINNED_FILES:
        (mv114_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV114_{fname}'.encode('utf-8'))
    units_path = units_dir / mod.V3_UNITS_FILENAME
    units_path.write_bytes(b'UNPARSEABLE_RAW_V3_UNITS')
    for idx, fname in enumerate(mod.MODERNBERT_LARGE_PINNED_FILES):
        target = model_dir / fname
        if with_symlink and idx == 0:
            blob = real_blob_dir / f'blob_{idx}'
            blob.write_bytes(f'UNPARSEABLE_RAW_MB_{fname}'.encode('utf-8'))
            os.symlink(blob, target)
        else:
            target.write_bytes(f'UNPARSEABLE_RAW_MB_{fname}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv94_dir': mv94,
        'mv103_dir': mv103_dir,
        'mv104_dir': mv104_dir,
        'mv114_dir': mv114_dir,
        'units_path': units_path,
        'model_dir': model_dir,
    }


def _build_synthetic_fixture(
    root: Path,
    *,
    n_docs: int = 10,
    pairs_per_doc: int = 3,
    b2_pairs_per_doc: int = 2,
    b1_per_doc: int = 2,
) -> dict:
    """Build a 100% synthetic MV-84 + MV-94 + MV-103 + MV-104 + MV-114 fixture for Step-2 tests."""
    rng = np.random.default_rng(118999)
    mv84 = root / 'mv84'
    mv94 = root / 'mv94'
    mv103_dir = root / 'mv103'
    mv104_dir = root / 'mv104'
    mv114_dir = root / 'mv114'
    units_dir = root / 'v3_units'
    model_dir = root / 'modernbert_large'
    for d in (mv84, mv94, mv103_dir, mv104_dir, mv114_dir, units_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Use top-level roles/marks (matching real mv84/plan.json)
    plan = {
        'roles': ROLES_9,
        'marks': MARKS_9,
        'active_heads': ['role', *MARKS_9],
    }
    (mv84 / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    for f in range(5):
        fdir = mv84 / f'fold-{f}'
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / f'shared-s{mod.MV84_INIT_SEED}.safetensors').write_bytes(f'SYNTH_CKPT_{f}'.encode('utf-8'))
        (fdir / f'shared-s{mod.MV84_INIT_SEED}.json').write_text(
            json.dumps({'fold': f, 'arm': 'shared', 'seed': mod.MV84_INIT_SEED}),
            encoding='utf-8',
        )

    for fname in mod.MODERNBERT_LARGE_PINNED_FILES:
        (model_dir / fname).write_bytes(f'SYNTH_MB_{fname}'.encode('utf-8'))
    units_path = units_dir / mod.V3_UNITS_FILENAME
    units_path.write_text('{"id": "synth_u0"}\n', encoding='utf-8')

    all_docs = [f'synth_doc_{d:02d}' for d in range(n_docs)]
    fold_of_doc = {d: idx % 5 for idx, d in enumerate(all_docs)}

    table_lines: list[str] = []
    sec_lines: list[str] = []
    queries: list[dict] = []
    b2_items: list[dict] = []
    b1_items: list[dict] = []

    eval_idx = 0
    q_counter = 0
    b2_counter = 0
    b1_counter = 0
    sent_is_evidence: list[bool] = []

    for d_idx, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        sec = f'sec_{d_idx:02d}_0'
        paragraphs: list[dict] = []
        local_sent = 0

        # Eligible claim+evidence paragraphs:
        # p_idx == 0 has 3 sentences (1 non-eval frame + 1 claim + 1 support -> ablated has 2 sents => len_ge2_both)
        # p_idx >= 1 has 2 sentences (1 claim + 1 support -> ablated has 1 sent => NOT len_ge2_both)
        for p_idx in range(pairs_per_doc):
            claim_sent = f'Synthetic finding {d_idx}-{p_idx}: alloy conductivity rises under load.'
            supp_sent = f'Measurements across 24 specimens showed 18.4% gain (Smith 2022, p < 0.01).'
            if p_idx == 0:
                frame_lead = f'Synthetic lead {d_idx}-{p_idx}: framing context sentence.'
                paragraphs.append({'frame': [frame_lead, claim_sent, supp_sent]})
                # frame_lead is non-eval (not in table_compat.jsonl)
                local_sent += 1
                sent_is_evidence.append(False)

                rem_ei = eval_idx
                table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
                eval_idx += 1
                local_sent += 1
                sent_is_evidence.append(False)

                pos_ei = eval_idx
                table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
                eval_idx += 1
                local_sent += 1
                sent_is_evidence.append(True)
            else:
                paragraphs.append({'frame': [claim_sent, supp_sent]})
                rem_ei = eval_idx
                table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
                eval_idx += 1
                local_sent += 1
                sent_is_evidence.append(False)

                pos_ei = eval_idx
                table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
                eval_idx += 1
                local_sent += 1
                sent_is_evidence.append(True)

            in_b2 = p_idx < b2_pairs_per_doc
            queries.append({
                'query_id': f'Q_{q_counter:04d}',
                'query_idx': q_counter,
                'doc': doc,
                'section': sec,
                'para_idx': p_idx,
                'fold': fold,
                'in_mv94_b2_slice': in_b2,
                'query_text': claim_sent,
                'remaining_eval_idxs': [rem_ei],
                'pos_eval_idxs': [pos_ei],
            })
            q_counter += 1

            if in_b2:
                pid = f'B2_{b2_counter:04d}'
                b2_counter += 1
                b2_items.append({
                    'item_id': f'{pid}__intact',
                    'pair_id': pid,
                    'subtask': 'B2',
                    'condition': 'intact',
                    'doc': doc,
                    'section': sec,
                    'target_para_idx': p_idx,
                    'orig_para_idx': p_idx,
                    'paragraphs': [],
                })
                b2_items.append({
                    'item_id': f'{pid}__ablated',
                    'pair_id': pid,
                    'subtask': 'B2',
                    'condition': 'ablated',
                    'doc': doc,
                    'section': sec,
                    'target_para_idx': p_idx,
                    'orig_para_idx': p_idx,
                    'paragraphs': [],
                })

        # Unperturbed B1 paragraphs: b_idx == 0 is 1-sentence (b1_len1), b_idx >= 1 is 2-sentence (b1_len_ge2)
        for b_idx in range(b1_per_doc):
            p_idx = len(paragraphs)
            if b_idx == 0:
                b1_frame = [f'Synthetic unperturbed 1-sent B1 {d_idx}-{b_idx}: mechanism drives convergence.']
            else:
                b1_frame = [
                    f'Synthetic unperturbed multi-sent B1 {d_idx}-{b_idx} s1: mechanism drives convergence.',
                    f'Synthetic unperturbed multi-sent B1 {d_idx}-{b_idx} s2: this aligns with prior work.',
                ]
            paragraphs.append({'frame': b1_frame})
            for _ in b1_frame:
                table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
                eval_idx += 1
                local_sent += 1
                sent_is_evidence.append(False)

            b1_items.append({
                'item_id': f'B1_{b1_counter:04d}',
                'subtask': 'B1',
                'condition': 'unperturbed_c5_high_conf',
                'doc': doc,
                'section': sec,
                'target_para_idx': p_idx,
                'orig_para_idx': p_idx,
                'paragraphs': [],
            })
            b1_counter += 1

        # Two extra non-B1 non-all_eligible paragraphs in this section (which HAS evidence in p_idx=0..2):
        # one 1-sentence intact paragraph and one 2-sentence intact paragraph
        extra_1 = [f'Synthetic extra 1-sent intact {d_idx}: summarizes the verified alloy trend.']
        extra_2 = [
            f'Synthetic extra 2-sent intact {d_idx} s1: discusses the broader design implications.',
            f'Synthetic extra 2-sent intact {d_idx} s2: references the section measurements above.',
        ]
        for extra_frame in (extra_1, extra_2):
            paragraphs.append({'frame': extra_frame})
            for _ in extra_frame:
                table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
                eval_idx += 1
                local_sent += 1
                sent_is_evidence.append(False)

        sec_lines.append(json.dumps({'doc': doc, 'section': sec, 'paragraphs': paragraphs}))

    # Populate full section paragraphs on b2_items and b1_items
    sec_paras_by_doc = {
        json.loads(line)['doc']: [p['frame'] for p in json.loads(line)['paragraphs']]
        for line in sec_lines
    }
    for it in b2_items:
        p_idx = int(it.pop('orig_para_idx'))
        full_paras = [list(p) for p in sec_paras_by_doc[it['doc']]]
        if it['condition'] == 'ablated':
            # Remove the last sentence (supp_sent) from target paragraph
            full_paras[p_idx] = full_paras[p_idx][:-1]
        it['target_para_idx'] = p_idx
        it['paragraphs'] = full_paras
    for it in b1_items:
        p_idx = int(it.pop('orig_para_idx'))
        it['target_para_idx'] = p_idx
        it['paragraphs'] = [list(p) for p in sec_paras_by_doc[it['doc']]]

    (mv84 / 'table_compat.jsonl').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    (mv84 / 'sections_compat.jsonl').write_text('\n'.join(sec_lines) + '\n', encoding='utf-8')

    # Save synthetic mv84/predictions.npz with shared__role and shared__<mark>
    n_total_sents = len(sent_is_evidence)
    role_arr = np.full((1, n_total_sents, len(ROLES_9)), 1.0 / len(ROLES_9), dtype=np.float32)
    npz_payload: dict[str, np.ndarray] = {'shared__role': role_arr}
    for m_name in MARKS_9:
        m_arr = np.zeros((1, n_total_sents, 2), dtype=np.float32)
        for g_idx, is_ev in enumerate(sent_is_evidence):
            if m_name == 'cites_source' and is_ev:
                m_arr[0, g_idx, 0] = 0.1
                m_arr[0, g_idx, 1] = 0.9
            else:
                m_arr[0, g_idx, 0] = 0.95
                m_arr[0, g_idx, 1] = 0.05
        npz_payload[f'shared__{m_name}'] = m_arr
    np.savez(mv84 / 'predictions.npz', **npz_payload)

    funnel_manifest = {
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_b': {
            'b1_items': b1_items,
            'b2_items': b2_items,
        },
    }
    (mv94 / 'funnel_manifest.json').write_text(json.dumps(funnel_manifest), encoding='utf-8')
    (mv94 / 'results.json').write_text(json.dumps({'row': 'MV-94', 'ok': True}), encoding='utf-8')
    (mv103_dir / 'funnel_manifest.json').write_text(json.dumps(funnel_manifest), encoding='utf-8')

    # Synthetic MV-103 Part B journals
    q4_journal: list[dict] = []
    q38_journal: list[dict] = []
    for it in b1_items:
        s4 = int(rng.integers(1, 7))
        s38 = int(rng.integers(2, 8))
        q4_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s4,
                'unsupported': s4 <= 3,
                'reason': 'synthetic',
            },
        })
        q38_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s38,
                'unsupported': s38 <= 3,
                'reason': 'synthetic',
            },
        })
    for it in b2_items:
        is_abl = it['condition'] == 'ablated'
        s4 = int(rng.integers(1, 4)) if is_abl else int(rng.integers(6, 10))
        s38 = int(rng.integers(1, 4)) if is_abl else int(rng.integers(6, 10))
        q4_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s4,
                'unsupported': s4 <= 4,
                'reason': 'synthetic',
            },
        })
        q38_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s38,
                'unsupported': s38 <= 4,
                'reason': 'synthetic',
            },
        })

    (mv103_dir / 'part_b_qwen4_35b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in q4_journal) + '\n', encoding='utf-8',
    )
    (mv103_dir / 'part_b_qwen38_27b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in q38_journal) + '\n', encoding='utf-8',
    )

    # Compute exact MV-103 reference results for parity lock
    j4_map = {r['item_id']: r['parsed'] for r in q4_journal}
    j38_map = {r['item_id']: r['parsed'] for r in q38_journal}
    b1_docs = [it['doc'] for it in b1_items]
    by_pid: dict[str, dict[str, dict]] = {}
    for it in b2_items:
        by_pid.setdefault(it['pair_id'], {})[it['condition']] = it
    pids = sorted(by_pid)
    b2_pair_docs = [by_pid[p]['intact']['doc'] for p in pids]
    b2_y = np.asarray([0] * len(pids) + [1] * len(pids), dtype=np.int8)

    mv103_arms: dict[str, dict] = {}
    dec_raw: dict[str, dict[str, np.ndarray]] = {}
    for short_tag, jm in (('qwen4', j4_map), ('qwen38', j38_map)):
        b1_u = np.asarray([1 if jm[it['item_id']]['unsupported'] else 0 for it in b1_items], dtype=np.int8)
        b1_ea = np.asarray([(10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0 for it in b1_items], dtype=np.float64)
        b1_cg = np.asarray([
            ((10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0)
            if jm[it['item_id']]['makes_substantive_claim'] else 0.0
            for it in b1_items
        ], dtype=np.float64)
        b2_iu = np.asarray([1.0 if jm[by_pid[p]['intact']['item_id']]['unsupported'] else 0.0 for p in pids], dtype=np.float64)
        b2_au = np.asarray([1.0 if jm[by_pid[p]['ablated']['item_id']]['unsupported'] else 0.0 for p in pids], dtype=np.float64)
        b2_iea = np.asarray([(10.0 - float(jm[by_pid[p]['intact']['item_id']]['evidence_support_score'])) / 10.0 for p in pids], dtype=np.float64)
        b2_aea = np.asarray([(10.0 - float(jm[by_pid[p]['ablated']['item_id']]['evidence_support_score'])) / 10.0 for p in pids], dtype=np.float64)
        b2_icg = np.asarray([
            ((10.0 - float(jm[by_pid[p]['intact']['item_id']]['evidence_support_score'])) / 10.0)
            if jm[by_pid[p]['intact']['item_id']]['makes_substantive_claim'] else 0.0
            for p in pids
        ], dtype=np.float64)
        b2_acg = np.asarray([
            ((10.0 - float(jm[by_pid[p]['ablated']['item_id']]['evidence_support_score'])) / 10.0)
            if jm[by_pid[p]['ablated']['item_id']]['makes_substantive_claim'] else 0.0
            for p in pids
        ], dtype=np.float64)
        dec_raw[short_tag] = {
            'b1_u': b1_u, 'b1_ea': b1_ea, 'b1_cg': b1_cg,
            'b2_iu': b2_iu, 'b2_au': b2_au,
            'b2_iea': b2_iea, 'b2_aea': b2_aea,
            'b2_icg': b2_icg, 'b2_acg': b2_acg,
        }
        for fam, b1_sc, b2_isc, b2_asc in (
            (f'decoupled_claim_gated_{short_tag}', b1_cg, b2_icg, b2_acg),
            (f'decoupled_evidence_absence_{short_tag}', b1_ea, b2_iea, b2_aea),
        ):
            mv103_arms[fam] = mv103._eval_decoupled_part_b_arm(
                b1_bin=b1_u,
                b1_score_ge_07=(b1_sc >= 0.7 - 1e-12).astype(np.int8),
                b1_score_ge_08=(b1_sc >= 0.8 - 1e-12).astype(np.int8),
                b1_docs=b1_docs,
                b1_reasons=None,
                intact_flag=b2_iu,
                ablated_flag=b2_au,
                b2_scores=np.concatenate([b2_isc, b2_asc]),
                b2_y=b2_y,
                pair_docs=b2_pair_docs,
                all_docs=all_docs,
                draws=20,
                seed=mv103.BOOT_SEED_B,
            )

    b1_both = (dec_raw['qwen4']['b1_u'] == 1) & (dec_raw['qwen38']['b1_u'] == 1)
    b2_ib = (dec_raw['qwen4']['b2_iu'] + dec_raw['qwen38']['b2_iu']) >= 2.0
    b2_ab = (dec_raw['qwen4']['b2_au'] + dec_raw['qwen38']['b2_au']) >= 2.0
    for fam, k1, ki, ka in (
        ('decoupled_claim_gated_2m_qwen', 'b1_cg', 'b2_icg', 'b2_acg'),
        ('decoupled_evidence_absence_2m_qwen', 'b1_ea', 'b2_iea', 'b2_aea'),
    ):
        b1_sc = 0.5 * (dec_raw['qwen4'][k1] + dec_raw['qwen38'][k1])
        b1_bin = (b1_both | (b1_sc >= 0.7 - 1e-12)).astype(np.int8)
        b2_isc = 0.5 * (dec_raw['qwen4'][ki] + dec_raw['qwen38'][ki])
        b2_asc = 0.5 * (dec_raw['qwen4'][ka] + dec_raw['qwen38'][ka])
        b2_i = (b2_ib | (b2_isc >= 0.7 - 1e-12)).astype(np.float64)
        b2_a = (b2_ab | (b2_asc >= 0.7 - 1e-12)).astype(np.float64)
        mv103_arms[fam] = mv103._eval_decoupled_part_b_arm(
            b1_bin=b1_bin,
            b1_score_ge_07=(b1_sc >= 0.7 - 1e-12).astype(np.int8),
            b1_score_ge_08=(b1_sc >= 0.8 - 1e-12).astype(np.int8),
            b1_docs=b1_docs,
            b1_reasons=None,
            intact_flag=b2_i,
            ablated_flag=b2_a,
            b2_scores=np.concatenate([b2_isc, b2_asc]),
            b2_y=b2_y,
            pair_docs=b2_pair_docs,
            all_docs=all_docs,
            draws=20,
            seed=mv103.BOOT_SEED_B,
        )

    (mv103_dir / 'results.json').write_text(
        json.dumps({'row': 'MV-103', 'part_b_unsupported': {'arms': mv103_arms}}),
        encoding='utf-8',
    )

    mv104_manifest = {
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_a': {'queries': queries},
    }
    (mv104_dir / 'candidates_manifest.json').write_text(json.dumps(mv104_manifest), encoding='utf-8')
    (mv104_dir / 'results.json').write_text(
        json.dumps({
            'row': 'MV-104',
            'part_a': {
                'all_eligible': {'n_queries': len(queries)},
                'mv94_b2_74_slice': {'n_queries': len(pids)},
            },
            'part_b': {
                'n_b1_items': len(b1_items),
                'n_b2_ablated_items': len(pids),
            },
        }),
        encoding='utf-8',
    )

    q38_b2_auc = float(mv103_arms['decoupled_evidence_absence_qwen38']['b2_ablation']['ablation_roc_auc']['figure'])
    q38_b1_mean = float(mv103_arms['decoupled_evidence_absence_qwen38']['b1_unperturbed']['unsupported_binary']['flags_per_doc']['mean'])
    mv114_results = {
        'row': 'MV-114',
        'n_docs': len(all_docs),
        'n_all_eligible_pairs': len(queries),
        'n_mv94_b2_pairs': len(pids),
        'n_b1_paragraphs': len(b1_items),
        'all_eligible_250': {
            'arms': {
                'mv114_modernbert_large_oof': {
                    'ablation_roc_auc': {'figure': 0.93, 'ci_lo': 0.90, 'ci_hi': 0.96},
                },
            },
        },
        'mv94_b2_74_slice': {
            'arms': {
                'mv114_modernbert_large_oof': {
                    'ablation_roc_auc': {'figure': 0.92, 'ci_lo': 0.88, 'ci_hi': 0.96},
                },
                'mv103_decoupled_qwen38_27b': {
                    'ablation_roc_auc': {'figure': q38_b2_auc, 'ci_lo': 0.60, 'ci_hi': 0.95},
                },
            },
        },
        'b1_unperturbed': {
            'arms': {
                'mv114_modernbert_large_oof': {
                    'b1_flags_per_doc': 1.8,
                    'b1_flags_per_doc_at_07': 1.7,
                },
                'mv103_decoupled_qwen38_27b': {
                    'b1_flags_per_doc': q38_b1_mean,
                    'b1_flags_per_doc_at_07': q38_b1_mean,
                },
            },
        },
    }
    (mv114_dir / 'results.json').write_text(json.dumps(mv114_results), encoding='utf-8')

    return {
        'mv84_dir': mv84,
        'mv94_dir': mv94,
        'mv103_dir': mv103_dir,
        'mv104_dir': mv104_dir,
        'mv114_dir': mv114_dir,
        'units_path': units_path,
        'model_dir': model_dir,
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'queries': queries,
        'b1_items': b1_items,
        'pids': pids,
    }


class TestMV118Step1BlindFreezeAndEvaluation(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = _write_dummy_upstream(root, with_symlink=True)
            out = root / 'out_mv118'
            rec = root / 'record.json'

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    **paths,
                    out=out,
                    record_path=rec,
                    expected_sha256=None,
                )

            self.assertEqual(frz['row'], 'MV-118')
            self.assertEqual(frz['gate'], 'd112_g07_sec_context_unsupported_rescue')
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['model_weights_loaded'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertEqual(
                set(frz['upstream_sha256'].keys()),
                {'mv84', 'mv94', 'mv103', 'mv104', 'mv114', 'v3_units', 'modernbert_large'},
            )

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in verify-freeze')):
                ver = mod.verify_freeze(
                    out=out,
                    **paths,
                    record_path=rec,
                    expected_sha256=None,
                )
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])

            # Extra file refusal
            extra = out / 'extra_artifact.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            extra.unlink()

            # Upstream tamper refusal (including mv114/results.json)
            orig_bytes = (paths['mv114_dir'] / 'results.json').read_bytes()
            (paths['mv114_dir'] / 'results.json').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            (paths['mv114_dir'] / 'results.json').write_bytes(orig_bytes)

            # Preregistration record tamper refusal
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['bootstrap_draws'] = 999
            rec.write_text(json.dumps(rec_obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

    def test_format_section_with_target_para_preserves_frame_and_replaces_only_target(self) -> None:
        sec_paras = [
            ['Intro framing sentence.', 'Intro second sentence.'],
            ['Non-eval lead.', 'Main claim sentence.', 'Evidence citation (Doe 2023).'],
            ['Closing paragraph sentence.'],
        ]
        intact = mod.format_section_with_target_para(sec_paras, 1)
        self.assertIn('Intro framing sentence. Intro second sentence.', intact)
        self.assertIn('[TARGET_PARA] Non-eval lead. Main claim sentence. Evidence citation (Doe 2023). [/TARGET_PARA]', intact)
        self.assertIn('Closing paragraph sentence.', intact)

        ablated = mod.format_section_with_target_para(
            sec_paras,
            1,
            target_override_sentences=['Non-eval lead.', 'Main claim sentence.'],
        )
        self.assertIn('Intro framing sentence. Intro second sentence.', ablated)
        self.assertIn('[TARGET_PARA] Non-eval lead. Main claim sentence. [/TARGET_PARA]', ablated)
        self.assertNotIn('Evidence citation (Doe 2023).', ablated)
        self.assertIn('Closing paragraph sentence.', ablated)

        with self.assertRaises(SystemExit):
            mod.format_section_with_target_para(sec_paras, 3)
        with self.assertRaises(SystemExit):
            mod.format_section_with_target_para(sec_paras, -1)

    def test_extract_mv84_role_classes_and_mark_yes_idx_schemas(self) -> None:
        top_plan = {'roles': ROLES_9, 'marks': MARKS_9}
        self.assertEqual(mod._extract_mv84_role_classes(top_plan), ROLES_9)
        yes_idx = mod._extract_mv84_mark_yes_idx(top_plan, ('cites_source', 'quantified'))
        self.assertEqual(yes_idx, {'cites_source': 1, 'quantified': 1})

        legacy_plan = {
            'heads': {
                'role': {'classes': ROLES_9},
                'marks': {
                    'cites_source': {'classes': ['yes', 'no']},
                    'quantified': {'classes': ['no', 'yes']},
                },
            },
        }
        self.assertEqual(mod._extract_mv84_role_classes(legacy_plan), ROLES_9)
        yes_idx_leg = mod._extract_mv84_mark_yes_idx(legacy_plan, ('cites_source', 'quantified'))
        self.assertEqual(yes_idx_leg, {'cites_source': 0, 'quantified': 1})

        # Disagreement fails closed
        bad_plan = {
            'roles': ROLES_9,
            'heads': {'role': {'classes': list(reversed(ROLES_9))}},
        }
        with self.assertRaises(SystemExit):
            mod._extract_mv84_role_classes(bad_plan)

        # Missing required mark fails closed
        with self.assertRaises(SystemExit):
            mod._extract_mv84_mark_yes_idx({'marks': ['hedged']}, ('cites_source', 'quantified'))

    def test_select_length_debiased_intact_negatives_zero_leakage_and_evidence_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, n_docs=10, pairs_per_doc=3, b2_pairs_per_doc=2, b1_per_doc=2)
            ds = mod._load_mv118_dataset(
                mv84_dir=fx['mv84_dir'],
                mv94_dir=fx['mv94_dir'],
                mv103_dir=fx['mv103_dir'],
                mv104_dir=fx['mv104_dir'],
            )
            b1_keys = {(it['doc'], it['section'], int(it['para_idx'])) for it in ds['b1_items']}
            ae_keys = {(p['doc'], p['section'], int(p['para_idx'])) for p in ds['pairs']}

            for fold in range(mod.N_FOLDS):
                train_docs = {d for d, f in ds['fold_of_doc'].items() if f != fold}
                val_docs = {d for d, f in ds['fold_of_doc'].items() if f == fold}
                negs_a = mod.select_length_debiased_intact_negatives(
                    ds,
                    fold=fold,
                    train_docs=train_docs,
                    val_docs=val_docs,
                    max_negatives=16,
                )
                negs_b = mod.select_length_debiased_intact_negatives(
                    ds,
                    fold=fold,
                    train_docs=train_docs,
                    val_docs=val_docs,
                    max_negatives=16,
                )
                self.assertEqual(negs_a, negs_b)
                self.assertGreater(len(negs_a), 0)
                self.assertTrue(any(n['n_sents'] == 1 for n in negs_a))
                for n in negs_a:
                    self.assertIn(n['doc'], train_docs)
                    self.assertNotIn(n['doc'], val_docs)
                    key = (n['doc'], n['section'], int(n['para_idx']))
                    self.assertNotIn(key, b1_keys)
                    self.assertNotIn(key, ae_keys)
                    self.assertIn('[TARGET_PARA]', n['text'])
                    self.assertIn('[/TARGET_PARA]', n['text'])

            # Verify a section with NO evidence in any other paragraph yields 0 negatives
            ds_no_ev = dict(ds)
            ds_no_ev['section_para_has_evidence'] = {
                k: [False] * len(v) for k, v in ds['section_para_has_evidence'].items()
            }
            negs_empty = mod.select_length_debiased_intact_negatives(
                ds_no_ev,
                fold=0,
                train_docs={d for d, f in ds['fold_of_doc'].items() if f != 0},
                val_docs={d for d, f in ds['fold_of_doc'].items() if f == 0},
                max_negatives=16,
            )
            self.assertEqual(negs_empty, [])

            # Verify max_negatives=0 explicitly returns [] instead of all negatives
            negs_zero = mod.select_length_debiased_intact_negatives(
                ds,
                fold=0,
                train_docs={d for d, f in ds['fold_of_doc'].items() if f != 0},
                val_docs={d for d, f in ds['fold_of_doc'].items() if f == 0},
                max_negatives=0,
            )
            self.assertEqual(negs_zero, [])

    def test_grad_accum_denom_uniform_window_sizes(self) -> None:
        self.assertEqual(
            [mod._grad_accum_denom(b, 5, 2) for b in range(5)],
            [2, 2, 2, 2, 1],
        )
        self.assertEqual(
            [mod._grad_accum_denom(b, 5, 3) for b in range(5)],
            [3, 3, 3, 2, 2],
        )
        self.assertEqual(
            [mod._grad_accum_denom(b, 4, 2) for b in range(4)],
            [2, 2, 2, 2],
        )
        self.assertEqual(
            [mod._grad_accum_denom(b, 3, 1) for b in range(3)],
            [1, 1, 1],
        )

    def test_synthetic_end_to_end_evaluate_parity_b1_strata_and_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, n_docs=10, pairs_per_doc=3, b2_pairs_per_doc=2, b1_per_doc=2)
            out = root / 'out_mv118'
            rec = root / 'record.json'
            upstream_paths = {
                k: fx[k]
                for k in ('mv84_dir', 'mv94_dir', 'mv103_dir', 'mv104_dir', 'mv114_dir', 'units_path', 'model_dir')
            }

            mod.freeze(**upstream_paths, out=out, record_path=rec, expected_sha256=None)
            frz_sha = mtm._sha256_file(out / 'freeze.json')

            ds = mod._load_mv118_dataset(
                mv84_dir=fx['mv84_dir'],
                mv94_dir=fx['mv94_dir'],
                mv103_dir=fx['mv103_dir'],
                mv104_dir=fx['mv104_dir'],
            )
            pairs = ds['pairs']
            b1_items = ds['b1_items']
            self.assertEqual(len(pairs), 30)
            self.assertEqual(sum(1 for p in pairs if p['intact_n_sents'] >= 2 and p['ablated_n_sents'] >= 2), 10)
            self.assertEqual(sum(1 for it in b1_items if it['n_sents'] == 1), 10)
            self.assertEqual(sum(1 for it in b1_items if it['n_sents'] >= 2), 10)

            rng = np.random.default_rng(118777)
            n_pairs = len(pairs)
            n_b1 = len(b1_items)
            # Strong synthetic separation & low B1 volume for debiased arm
            so_int = rng.normal(-2.0, 0.4, size=n_pairs)
            so_abl = rng.normal(2.2, 0.4, size=n_pairs)
            so_b1 = rng.normal(0.5, 0.4, size=n_b1)
            sd_int = rng.normal(-2.5, 0.4, size=n_pairs)
            sd_abl = rng.normal(2.5, 0.4, size=n_pairs)
            sd_b1 = rng.normal(-1.5, 0.4, size=n_b1)

            def _sig(x: np.ndarray) -> np.ndarray:
                return 1.0 / (1.0 + np.exp(-x))

            npz_path = out / 'oof_predictions.npz'
            np.savez(
                npz_path,
                pair_ids=np.asarray([p['query_id'] for p in pairs]),
                pair_docs=np.asarray([p['doc'] for p in pairs]),
                pair_folds=np.asarray([p['fold'] for p in pairs], dtype=np.int64),
                in_mv94_b2_slice=np.asarray([p['in_mv94_b2_slice'] for p in pairs], dtype=bool),
                mv94_pair_ids=np.asarray([p['mv94_pair_id'] or '' for p in pairs]),
                intact_n_sents=np.asarray([p['intact_n_sents'] for p in pairs], dtype=np.int64),
                ablated_n_sents=np.asarray([p['ablated_n_sents'] for p in pairs], dtype=np.int64),
                sec_only_intact_logits=so_int,
                sec_only_ablated_logits=so_abl,
                sec_only_intact_probs=_sig(so_int),
                sec_only_ablated_probs=_sig(so_abl),
                sec_only_b1_logits=so_b1,
                sec_only_b1_probs=_sig(so_b1),
                sec_debiased_intact_logits=sd_int,
                sec_debiased_ablated_logits=sd_abl,
                sec_debiased_intact_probs=_sig(sd_int),
                sec_debiased_ablated_probs=_sig(sd_abl),
                sec_debiased_b1_logits=sd_b1,
                sec_debiased_b1_probs=_sig(sd_b1),
                b1_item_ids=np.asarray([it['item_id'] for it in b1_items]),
                b1_docs=np.asarray([it['doc'] for it in b1_items]),
                b1_folds=np.asarray([it['fold'] for it in b1_items], dtype=np.int64),
                b1_n_sents=np.asarray([it['n_sents'] for it in b1_items], dtype=np.int64),
            )
            (out / 'fit_summary.json').write_text(
                json.dumps({
                    'row': 'MV-118',
                    'gate': mod.GATE,
                    'freeze_sha256': frz_sha,
                    'oof_predictions_sha256': mtm._sha256_file(npz_path),
                }),
                encoding='utf-8',
            )
            (out / 'latency.json').write_text(
                json.dumps({
                    'row': 'MV-118',
                    'gate': mod.GATE,
                    'freeze_sha256': frz_sha,
                    'median_ms': 42.5,
                    'median_ms_per_section': 42.5,
                    'p95_ms': 61.0,
                    'pct_under_100ms': 100.0,
                    'peak_vram_mb': 3120.0,
                }),
                encoding='utf-8',
            )

            res = mod.evaluate(
                out=out,
                **upstream_paths,
                record_path=rec,
                expected_sha256=None,
                bootstrap_draws=20,
            )
            self.assertTrue(res['parity_checks']['ok'])
            self.assertLessEqual(res['parity_checks']['max_abs_diff'], 1e-12)
            self.assertEqual(res['len_ge2_both']['n_pairs'], 10)
            self.assertEqual(res['b1_unperturbed']['b1_len1']['n_paragraphs'], 10)
            self.assertEqual(res['b1_unperturbed']['b1_len_ge2']['n_paragraphs'], 10)
            for arm in mod.PRIMARY_ARMS:
                self.assertIn(arm, res['mv94_b2_74_slice']['arms'])
                self.assertIn(arm, res['b1_unperturbed']['arms'])
                self.assertIn(arm, res['b1_unperturbed']['b1_len1']['arms'])
                self.assertIn(arm, res['b1_unperturbed']['b1_len_ge2']['arms'])
            self.assertEqual(
                res['verdicts']['g07_3_sec_ablation_verdict'],
                'fast_sec_clears_ablation_and_len_ctrl_bar',
            )
            self.assertEqual(
                res['verdicts']['g07_3_sec_b1_volume_verdict'],
                'fast_sec_rescues_b1_to_actionable_bar',
            )
            self.assertEqual(
                res['verdicts']['g07_3_sec_vs_mv103_and_mv114_verdict'],
                'beats_mv103_and_cuts_mv114_b1',
            )
            self.assertEqual(
                res['verdicts']['trained_latency_viability_verdict'],
                'under_100ms_per_section',
            )

            # Verify evaluate() rejects tampered NPZ metadata fields
            with np.load(npz_path, allow_pickle=False) as orig_npz:
                base_arrays = {k: orig_npz[k].copy() for k in orig_npz.files}
            for tamper_key in ('intact_n_sents', 'ablated_n_sents', 'b1_n_sents', 'pair_folds', 'b1_folds'):
                tampered = {k: v.copy() for k, v in base_arrays.items()}
                tampered[tamper_key][0] = int(tampered[tamper_key][0]) + 1
                np.savez(npz_path, **tampered)
                (out / 'fit_summary.json').write_text(
                    json.dumps({
                        'row': 'MV-118',
                        'gate': mod.GATE,
                        'freeze_sha256': frz_sha,
                        'oof_predictions_sha256': mtm._sha256_file(npz_path),
                    }),
                    encoding='utf-8',
                )
                with self.assertRaises(SystemExit, msg=f'expected refusal on tampered {tamper_key}'):
                    mod.evaluate(
                        out=out,
                        **upstream_paths,
                        record_path=rec,
                        expected_sha256=None,
                        bootstrap_draws=20,
                    )

    def test_evaluate_verdicts_all_branches_and_fail_closed(self) -> None:
        def _mk_auc(fig: float, lo: float) -> dict:
            return {'ablation_roc_auc': {'figure': fig, 'ci_lo': lo}}

        def _mk_b1(m05: float, m07: float) -> dict:
            return {'b1_flags_per_doc': m05, 'b1_flags_per_doc_at_07': m07}

        mv114_base = {'b1_flags_per_doc': 14.4583}

        # 1. Full clear + rescues B1 at 0.50 + beats MV-103 and cuts MV-114 B1 + under 100ms
        v1 = mod.evaluate_verdicts(
            {'arms': {'mv118_sec_debiased_oof': _mk_auc(0.85, 0.78)}},
            {'arms': {'mv118_sec_debiased_oof': _mk_auc(0.82, 0.74)}},
            {
                'arms': {
                    'mv118_sec_debiased_oof': _mk_auc(0.83, 0.75),
                    'mv103_decoupled_qwen38_27b': _mk_auc(0.775, 0.72),
                },
                'paired_diffs': {
                    'mv118_sec_debiased_oof_minus_mv103_decoupled_qwen38_27b': {
                        'delta_ablation_roc_auc': {'ci_lo': 0.01},
                    },
                },
            },
            {'arms': {'mv118_sec_debiased_oof': _mk_b1(7.5, 6.0)}},
            mv114_base,
            {'median_ms_per_section': 55.0},
        )
        self.assertEqual(v1['g07_3_sec_ablation_verdict'], 'fast_sec_clears_ablation_and_len_ctrl_bar')
        self.assertEqual(v1['g07_3_sec_b1_volume_verdict'], 'fast_sec_rescues_b1_to_actionable_bar')
        self.assertEqual(v1['g07_3_sec_vs_mv103_and_mv114_verdict'], 'beats_mv103_and_cuts_mv114_b1')
        self.assertEqual(v1['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 2. High-conf B1 rescue (0.50 > 10, 0.70 <= 10) + cuts MV-114 B1 below MV-103 AUC + above 100ms
        v2 = mod.evaluate_verdicts(
            {'arms': {'mv118_sec_debiased_oof': _mk_auc(0.75, 0.68)}},
            {'arms': {'mv118_sec_debiased_oof': _mk_auc(0.72, 0.64)}},
            {
                'arms': {
                    'mv118_sec_debiased_oof': _mk_auc(0.68, 0.60),
                    'mv103_decoupled_qwen38_27b': _mk_auc(0.775, 0.72),
                },
                'paired_diffs': {
                    'mv118_sec_debiased_oof_minus_mv103_decoupled_qwen38_27b': {
                        'delta_ablation_roc_auc': {'ci_lo': -0.15},
                    },
                },
            },
            {'arms': {'mv118_sec_debiased_oof': _mk_b1(11.0, 8.5)}},
            mv114_base,
            {'median_ms_per_section': 125.0},
        )
        self.assertEqual(v2['g07_3_sec_ablation_verdict'], 'fast_sec_clears_ablation_and_len_ctrl_bar')
        self.assertEqual(v2['g07_3_sec_b1_volume_verdict'], 'fast_sec_high_conf_rescues_b1')
        self.assertEqual(v2['g07_3_sec_vs_mv103_and_mv114_verdict'], 'cuts_mv114_b1_below_mv103_auc')
        self.assertEqual(v2['trained_latency_viability_verdict'], 'above_100ms_per_section')

        # 3. Clears all_eligible_250 only -> B1 cannot be rescued (requires len_ge2_both + b2 too)
        v3 = mod.evaluate_verdicts(
            {'arms': {'mv118_sec_debiased_oof': _mk_auc(0.80, 0.70)}},
            {'arms': {'mv118_sec_debiased_oof': _mk_auc(0.55, 0.45)}},
            {'arms': {'mv118_sec_debiased_oof': _mk_auc(0.80, 0.70), 'mv103_decoupled_qwen38_27b': _mk_auc(0.775, 0.72)}},
            {'arms': {'mv118_sec_debiased_oof': _mk_b1(5.0, 4.0)}},
            mv114_base,
            {'median_ms_per_section': 50.0},
        )
        self.assertEqual(v3['g07_3_sec_ablation_verdict'], 'fast_sec_clears_all_eligible_only')
        self.assertEqual(v3['g07_3_sec_b1_volume_verdict'], 'fast_sec_b1_still_unrescued')
        self.assertEqual(v3['g07_3_sec_vs_mv103_and_mv114_verdict'], 'no_b1_reduction_over_mv114')

        # 4. Fail-closed on None / NaN / inf / bool / 0.0 latency
        for bad_val in (None, float('nan'), float('inf'), float('-inf'), True, False, 0.0, -5.0):
            v_bad = mod.evaluate_verdicts(
                {'arms': {'mv118_sec_debiased_oof': _mk_auc(bad_val, bad_val)}},  # type: ignore[arg-type]
                {'arms': {'mv118_sec_debiased_oof': _mk_auc(bad_val, bad_val)}},  # type: ignore[arg-type]
                {'arms': {'mv118_sec_debiased_oof': _mk_auc(bad_val, bad_val)}},  # type: ignore[arg-type]
                {'arms': {'mv118_sec_debiased_oof': _mk_b1(bad_val, bad_val)}},  # type: ignore[arg-type]
                {'b1_flags_per_doc': bad_val},
                {'median_ms_per_section': bad_val},
            )
            self.assertEqual(v_bad['g07_3_sec_ablation_verdict'], 'fast_sec_ablation_weak_or_null')
            self.assertEqual(v_bad['g07_3_sec_b1_volume_verdict'], 'fast_sec_b1_still_unrescued')
            self.assertEqual(v_bad['g07_3_sec_vs_mv103_and_mv114_verdict'], 'no_b1_reduction_over_mv114')
            self.assertEqual(v_bad['trained_latency_viability_verdict'], 'above_100ms_per_section')


if __name__ == '__main__':
    unittest.main()
